"""クラウドの OpenAI 互換の画像の口（Agnes AI・xAI）と、画像を作れるプロバイダーの表の契約テスト。

応答は手で作った**合成データ**（respx）。``/models`` の形は 2026-11-23 に実 API で確かめた物
（Agnes は ``{"data": [{"id"}]}``、xAI の ``/image-generation-models`` は ``{"models": [{"id"}]}``）。
"""

import base64
import json
from pathlib import Path

import httpx
import pytest
import respx

from omni_ai import AuthenticationError, OmniError
from omni_ai._http import RetryPolicy
from omni_ai.providers.gemini.image import GeminiImageAdapter
from omni_ai.providers.openai_compatible.image import (
    AgnesImageAdapter,
    OpenAICompatibleImageAdapter,
    XAIImageAdapter,
)
from omni_ai.settings import IMAGE_PROVIDERS, create_image_adapter, supports_image

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 12
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 12
AGNES = "https://apihub.agnes-ai.com/v1"
XAI = "https://api.x.ai/v1"
NO_RETRY = RetryPolicy(max_attempts=1, base_delay=0.0, jitter=0.0)


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNI_CONFIG_DIR", str(tmp_path))
    for var in (
        "OMNI_AGNES_API_KEY",
        "AGNES_API_KEY",
        "OMNI_AGNES_BASE_URL",
        "OMNI_XAI_API_KEY",
        "XAI_API_KEY",
        "OMNI_XAI_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)


def ok(data: bytes) -> httpx.Response:
    return httpx.Response(200, json={"created": 1, "data": [{"b64_json": base64.b64encode(data).decode()}]})


# ---------------------------------------------------------------- Agnes


@respx.mock
def test_agnes_defaults_destination_model_and_key() -> None:
    route = respx.post(f"{AGNES}/images/generations").mock(return_value=ok(PNG))
    res = AgnesImageAdapter(api_key="ak", retry=NO_RETRY).generate_image("a fox", size="")
    req = route.calls.last.request
    assert req.headers["Authorization"] == "Bearer ak"
    assert json.loads(req.content) == {
        "prompt": "a fox",
        "n": 1,
        "model": "agnes-image-2.5-flash",
        "response_format": "b64_json",
    }  # 空の size は送らない
    assert res.images[0].data == PNG
    assert res.meta.provider == "agnes"
    assert res.meta.model == "agnes-image-2.5-flash"


@respx.mock
def test_agnes_sends_a_given_size_and_model() -> None:
    route = respx.post(f"{AGNES}/images/generations").mock(return_value=ok(JPEG))
    res = AgnesImageAdapter(api_key="ak").generate_image("x", model="agnes-image-2.1-flash", size="1024x1024")
    sent = json.loads(route.calls.last.request.content)
    assert sent["size"] == "1024x1024"
    assert sent["model"] == "agnes-image-2.1-flash"
    assert res.images[0].mime_type == "image/jpeg"


def test_agnes_key_from_the_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGNES_API_KEY", "envkey")
    adapter = AgnesImageAdapter()
    assert adapter._sync.headers["Authorization"] == "Bearer envkey"


def test_agnes_without_key_is_an_authentication_error() -> None:
    with pytest.raises(AuthenticationError, match="AGNES_API_KEY"):
        AgnesImageAdapter()


def test_agnes_base_url_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNI_AGNES_BASE_URL", "http://127.0.0.1:9200")
    assert AgnesImageAdapter(api_key="k").base_url == "http://127.0.0.1:9200/v1"


@respx.mock
def test_agnes_list_models_keeps_only_image_models() -> None:
    respx.get(f"{AGNES}/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"id": "agnes-2.5-flash"},
                    {"id": "agnes-image-2.1-flash"},
                    {"id": "agnes-video-2.5"},
                    {"id": "agnes-image-2.5-flash"},
                    {"id": "agnes-image-2.5-flash"},
                    "junk",
                ]
            },
        )
    )
    assert AgnesImageAdapter(api_key="k").list_models() == ["agnes-image-2.1-flash", "agnes-image-2.5-flash"]


@respx.mock
async def test_agnes_async_generate_and_list() -> None:
    respx.post(f"{AGNES}/images/generations").mock(return_value=ok(PNG))
    respx.get(f"{AGNES}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "agnes-image-x"}]})
    )
    adapter = AgnesImageAdapter(api_key="k")
    res = await adapter.agenerate_image("x")
    assert res.images[0].data == PNG
    assert await adapter.alist_models() == ["agnes-image-x"]
    await adapter.aclose()


@respx.mock
def test_agnes_401_is_an_authentication_error() -> None:
    respx.post(f"{AGNES}/images/generations").mock(
        return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
    )
    with pytest.raises(AuthenticationError):
        AgnesImageAdapter(api_key="k", retry=NO_RETRY).generate_image("x")


# ---------------------------------------------------------------- xAI


@respx.mock
def test_xai_never_sends_size_and_passes_its_options() -> None:
    route = respx.post(f"{XAI}/images/generations").mock(return_value=ok(JPEG))
    res = XAIImageAdapter(api_key="xk").generate_image(
        "a fox", size="1536x1024", other={"x": 1}, xai={"aspect_ratio": "16:9"}
    )
    sent = json.loads(route.calls.last.request.content)
    assert sent == {
        "prompt": "a fox",
        "n": 1,
        "model": "grok-imagine-image",
        "response_format": "b64_json",
        "aspect_ratio": "16:9",
    }
    assert route.calls.last.request.headers["Authorization"] == "Bearer xk"
    assert res.images[0].mime_type == "image/jpeg"
    assert res.meta.provider == "xai"


@respx.mock
def test_xai_list_models_reads_the_image_generation_models_endpoint() -> None:
    respx.get(f"{XAI}/image-generation-models").mock(
        return_value=httpx.Response(
            200, json={"models": [{"id": "grok-imagine-image"}, {"id": "grok-imagine-image-2.0"}]}
        )
    )
    assert XAIImageAdapter(api_key="k").list_models() == ["grok-imagine-image", "grok-imagine-image-2.0"]


@respx.mock
def test_list_models_with_a_non_json_body_is_an_omni_error() -> None:
    respx.get(f"{XAI}/image-generation-models").mock(return_value=httpx.Response(200, text="<html>"))
    with pytest.raises(OmniError, match="non-JSON"):
        XAIImageAdapter(api_key="k").list_models()


@respx.mock
def test_list_models_with_an_unexpected_shape_is_empty() -> None:
    respx.get(f"{XAI}/image-generation-models").mock(return_value=httpx.Response(200, json={"x": 1}))
    assert XAIImageAdapter(api_key="k").list_models() == []


def test_xai_without_key_is_an_authentication_error() -> None:
    with pytest.raises(AuthenticationError, match="XAI_API_KEY"):
        XAIImageAdapter()


# ---------------------------------------------------------------- 表


def test_the_plain_openai_compatible_adapter_is_unchanged() -> None:
    """素の OpenAI 互換の口は今までどおり size を送り、既定の接続先もキーの必須も持たない。"""
    assert not issubclass(OpenAICompatibleImageAdapter, AgnesImageAdapter)
    body, _ = OpenAICompatibleImageAdapter(base_url="http://h/v1")._build_body("x", None, "", 1, {})
    assert body["size"] == ""


def test_image_providers_table_matches_the_adapters() -> None:
    assert set(IMAGE_PROVIDERS) == {"agnes", "xai", "gemini"}
    for name, cls in (("agnes", AgnesImageAdapter), ("xai", XAIImageAdapter), ("gemini", GeminiImageAdapter)):
        info = IMAGE_PROVIDERS[name]
        assert supports_image(name)
        assert info.default_model in info.known_models
        assert cls.known_models == info.known_models
        adapter = create_image_adapter(name, api_key="k")
        assert type(adapter) is cls
        assert adapter.default_model == info.default_model
    assert not supports_image("ollama")


def test_create_image_adapter_rejects_an_unknown_provider() -> None:
    with pytest.raises(ValueError, match="no image generation"):
        create_image_adapter("ollama")


def test_create_image_adapter_passes_the_key_through() -> None:
    adapter = create_image_adapter("xai", api_key="kk", default_model="grok-imagine-image-2.0")
    assert adapter._sync.headers["Authorization"] == "Bearer kk"
    assert adapter.default_model == "grok-imagine-image-2.0"
