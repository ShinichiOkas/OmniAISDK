"""Gemini の画像生成（imagen の ``:predict``・gemini の画像モデルの ``:generateContent``）の契約テスト。

応答は公開資料に沿って手で作った**合成データ**
（2026-11-23 時点で実応答を記録できていない。手元のキーが無効）。
"""

import base64
import json
from pathlib import Path

import httpx
import pytest
import respx

from omni_ai import AuthenticationError, InvalidRequestError, OmniError, RateLimitError
from omni_ai._http import RetryPolicy
from omni_ai.providers.gemini.image import DEFAULT_IMAGE_MODEL, GeminiImageAdapter, aspect_ratio_of

BASE = "https://generativelanguage.googleapis.com/v1beta"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 12
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 12
NO_RETRY = RetryPolicy(max_attempts=1, base_delay=0.0, jitter=0.0)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNI_CONFIG_DIR", str(tmp_path))
    for var in ("OMNI_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OMNI_GEMINI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)


def make() -> GeminiImageAdapter:
    return GeminiImageAdapter(api_key="gk", retry=NO_RETRY)


@pytest.mark.parametrize(
    ("size", "aspect"),
    [
        ("1024x1024", "1:1"),
        ("1536x1024", "4:3"),
        ("1792x1024", "16:9"),
        ("768x1024", "3:4"),
        ("576x1024", "9:16"),
    ],
)
def test_size_becomes_the_nearest_aspect_ratio(size: str, aspect: str) -> None:
    assert aspect_ratio_of(size) == aspect


@pytest.mark.parametrize("size", ["", "big", "0x10", "10x", "axb"])
def test_unreadable_size_has_no_aspect(size: str) -> None:
    assert aspect_ratio_of(size) is None


@respx.mock
def test_gemini_image_model_uses_generate_content_with_image_modality() -> None:
    route = respx.post(f"{BASE}/models/{DEFAULT_IMAGE_MODEL}:generateContent").mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Here is a fox."},
                                {"inlineData": {"mimeType": "image/png", "data": b64(PNG)}},
                            ]
                        }
                    }
                ]
            },
        )
    )
    res = make().generate_image("a fox", size="1536x1024")
    req = route.calls.last.request
    assert req.headers["x-goog-api-key"] == "gk"
    assert "key=" not in str(req.url)  # キーは URL に入れない
    assert json.loads(req.content) == {
        "contents": [{"role": "user", "parts": [{"text": "a fox"}]}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"], "imageConfig": {"aspectRatio": "4:3"}},
    }
    assert [i.data for i in res.images] == [PNG]
    assert res.images[0].revised_prompt == "Here is a fox."
    assert res.meta.provider == "gemini"
    assert res.meta.model == DEFAULT_IMAGE_MODEL


@respx.mock
def test_imagen_uses_predict_with_sample_count_and_aspect() -> None:
    route = respx.post(f"{BASE}/models/imagen-4.0-generate-001:predict").mock(
        return_value=httpx.Response(
            200,
            json={
                "predictions": [
                    {"bytesBase64Encoded": b64(PNG), "mimeType": "image/png"},
                    {"raiFilteredReason": "blocked"},
                    {"bytesBase64Encoded": b64(JPEG), "mimeType": "image/jpeg"},
                ]
            },
        )
    )
    res = make().generate_image(
        "a fox", model="imagen-4.0-generate-001", size="", n=3, gemini={"personGeneration": "dont_allow"}
    )
    assert json.loads(route.calls.last.request.content) == {
        "instances": [{"prompt": "a fox"}],
        "parameters": {"sampleCount": 3, "personGeneration": "dont_allow"},
    }
    assert [i.mime_type for i in res.images] == ["image/png", "image/jpeg"]


@respx.mock
async def test_async_generate() -> None:
    respx.post(f"{BASE}/models/imagen-4.0-fast-generate-001:predict").mock(
        return_value=httpx.Response(200, json={"predictions": [{"bytesBase64Encoded": b64(PNG)}]})
    )
    adapter = make()
    res = await adapter.agenerate_image("x", model="imagen-4.0-fast-generate-001")
    assert res.images[0].data == PNG
    assert res.images[0].mime_type == "image/png"
    await adapter.aclose()


def test_gemini_image_model_refuses_n_above_one() -> None:
    with pytest.raises(InvalidRequestError, match="one image per request"):
        make().generate_image("x", n=2)


@pytest.mark.parametrize(
    ("prompt", "n", "size"), [("", 1, ""), ("  ", 1, ""), ("x", 0, ""), ("x", 1, "huge")]
)
def test_bad_requests_are_refused_before_sending(prompt: str, n: int, size: str) -> None:
    with pytest.raises(InvalidRequestError):
        make().generate_image(prompt, n=n, size=size)


@respx.mock
def test_text_only_answer_is_an_omni_error() -> None:
    respx.post(f"{BASE}/models/{DEFAULT_IMAGE_MODEL}:generateContent").mock(
        return_value=httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "I can't."}]}}]}
        )
    )
    with pytest.raises(OmniError, match="no image"):
        make().generate_image("x")


@respx.mock
def test_bad_base64_is_an_omni_error() -> None:
    respx.post(f"{BASE}/models/imagen-4.0-generate-001:predict").mock(
        return_value=httpx.Response(200, json={"predictions": [{"bytesBase64Encoded": "abc"}]})
    )
    with pytest.raises(OmniError, match="base64"):
        make().generate_image("x", model="imagen-4.0-generate-001")


@respx.mock
def test_errors_use_the_gemini_error_map() -> None:
    respx.post(f"{BASE}/models/{DEFAULT_IMAGE_MODEL}:generateContent").mock(
        return_value=httpx.Response(
            429, json={"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}
        )
    )
    with pytest.raises(RateLimitError):
        make().generate_image("x")


def test_without_key_is_an_authentication_error() -> None:
    with pytest.raises(AuthenticationError, match="GOOGLE_API_KEY"):
        GeminiImageAdapter()


def test_key_from_google_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "gg")
    assert GeminiImageAdapter()._sync.headers["x-goog-api-key"] == "gg"


@respx.mock
def test_list_models_follows_pages_and_keeps_image_models() -> None:
    route = respx.get(f"{BASE}/models").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-3.1-flash-lite",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-2.5-flash-image",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-embedding-image-1",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                    ],
                    "nextPageToken": "p2",
                },
            ),
            httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "models/imagen-4.0-generate-001", "supportedGenerationMethods": ["predict"]},
                        {"name": "models/imagen-3.0-old", "supportedGenerationMethods": []},
                    ]
                },
            ),
        ]
    )
    assert make().list_models() == ["gemini-2.5-flash-image", "imagen-4.0-generate-001"]
    assert route.calls[1].request.url.params["pageToken"] == "p2"


@respx.mock
async def test_async_list_models() -> None:
    respx.get(f"{BASE}/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "models": [
                    {"name": "models/imagen-4.0-fast-generate-001", "supportedGenerationMethods": ["predict"]}
                ]
            },
        )
    )
    assert await make().alist_models() == ["imagen-4.0-fast-generate-001"]
