"""GeminiImageAdapter — Gemini Developer API（v1beta）の画像生成。

モデルの名前で口が分かれる:

- ``imagen-*``: ``POST /models/{model}:predict``
  要求 ``{"instances": [{"prompt"}], "parameters": {"sampleCount", "aspectRatio"?}}``・
  応答 ``{"predictions": [{"bytesBase64Encoded", "mimeType"}]}``
- それ以外（``gemini-*-image`` など）: ``POST /models/{model}:generateContent`` に
  ``generationConfig.responseModalities = ["TEXT", "IMAGE"]``。応答の ``inlineData`` が画像。
  1 回の要求で 1 枚（``n > 1`` は ``InvalidRequestError``）

``size``（``"WxH"``）は近い縦横比（``aspectRatio``）にして送る。空なら送らない。
``provider_options={"gemini": {...}}`` は ``parameters``（imagen）／``generationConfig``（それ以外）へ足す。

[未検証] 2026-11-23 時点で実 API の応答を記録できていない（手元のキーが ``API_KEY_INVALID``）。
形は公開資料に沿った。
"""

from __future__ import annotations

import base64
import binascii
import logging
import time
from collections.abc import Mapping
from typing import Any, ClassVar

import httpx

from ..._http import AsyncTransport, RetryPolicy, SyncTransport
from ...capabilities import ImageCapability
from ...config import resolve_setting
from ...exceptions import AuthenticationError, InvalidRequestError, OmniError
from ...settings import IMAGE_PROVIDERS
from ...types import GeneratedImage, ImageResponse, ResponseMeta
from . import codec
from .codec import model_path

__all__ = ["DEFAULT_IMAGE_MODEL", "GeminiImageAdapter"]

logger = logging.getLogger("omni_ai")

DEFAULT_IMAGE_MODEL = IMAGE_PROVIDERS["gemini"].default_model
IMAGE_TIMEOUT = httpx.Timeout(connect=15.0, read=300.0, write=60.0, pool=10.0)
# 公開資料にある縦横比（imagen・gemini の画像モデルの共通部分）
_ASPECTS: tuple[tuple[str, float], ...] = (
    ("1:1", 1.0),
    ("3:4", 3 / 4),
    ("4:3", 4 / 3),
    ("9:16", 9 / 16),
    ("16:9", 16 / 9),
)


def aspect_ratio_of(size: str) -> str | None:
    """``"1536x1024"`` → いちばん近い縦横比（``"4:3"``）。空・読めない形は ``None``。"""
    if not size:
        return None
    w, sep, h = size.lower().partition("x")
    try:
        width, height = float(w), float(h)
    except ValueError:
        return None
    if not sep or width <= 0 or height <= 0:
        return None
    ratio = width / height
    return min(_ASPECTS, key=lambda a: abs(a[1] - ratio))[0]


def _decode(b64: Any, *, model: str) -> bytes:
    try:
        raw = base64.b64decode(b64)
    except (binascii.Error, ValueError, TypeError) as exc:
        raise OmniError(
            f"gemini image data is not valid base64: {exc}", provider="gemini", model=model, raw_error=exc
        ) from exc
    if not raw:
        raise OmniError("gemini image data decoded to 0 bytes", provider="gemini", model=model)
    return raw


class GeminiImageAdapter(ImageCapability):
    provider_name: ClassVar[str] = "gemini"
    #: 公開資料で画像を作れるモデル（[未検証]・設定の選択肢などに使う）。その場の一覧は ``list_models()``
    known_models: ClassVar[tuple[str, ...]] = IMAGE_PROVIDERS["gemini"].known_models

    def __init__(
        self,
        *,
        api_key: str | None = None,
        default_model: str | None = None,
        base_url: str | None = None,
        retry: RetryPolicy | None = None,
        timeout: httpx.Timeout | float | None = None,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        key = resolve_setting("gemini", "api_key", api_key)
        if not key.value:
            raise AuthenticationError(
                "Gemini API key not found (api_key=, OMNI_GEMINI_API_KEY, GEMINI_API_KEY, GOOGLE_API_KEY "
                "or [gemini] api_key in secrets.toml)",
                provider=self.provider_name,
            )
        from . import DEFAULT_BASE_URL

        url = (
            resolve_setting("gemini", "base_url", base_url, default=DEFAULT_BASE_URL).value
            or DEFAULT_BASE_URL
        )
        self.default_model = default_model or DEFAULT_IMAGE_MODEL
        common: dict[str, Any] = {
            "provider": self.provider_name,
            "base_url": url,
            # キーは URL に入れずヘッダで送る（ログに残りにくい）
            "headers": {"x-goog-api-key": key.value},
            "timeout": timeout if timeout is not None else IMAGE_TIMEOUT,
            "retry": retry,
            "error_mapper": self._map_error,
        }
        self._sync = SyncTransport(client=http_client, **common)
        self._async = AsyncTransport(client=async_http_client, **common)

    @property
    def base_url(self) -> str:
        return self._sync.base_url

    def _map_error(self, status: int, body: bytes, headers: Mapping[str, str]) -> OmniError:
        return codec.map_error(status, body, headers, None)

    # ------------------------------------------------------------------ 要求・応答

    @staticmethod
    def _is_imagen(model: str) -> bool:
        return model.removeprefix("models/").startswith("imagen-")

    def _request(
        self, prompt: str, model: str | None, size: str, n: int, provider_options: dict[str, Any]
    ) -> tuple[str, dict[str, Any], str]:
        """``(パス, 本文, モデル)``。"""
        if not prompt or not prompt.strip():
            raise InvalidRequestError("prompt is empty", provider=self.provider_name)
        if n < 1:
            raise InvalidRequestError(f"n must be >= 1 (got {n})", provider=self.provider_name)
        resolved = model or self.default_model
        ours = dict(provider_options.get(self.provider_name) or {})
        for other in provider_options:
            if other != self.provider_name:
                logger.debug("gemini image adapter ignored provider option %r", other)
        aspect = aspect_ratio_of(size)
        if size and aspect is None:
            raise InvalidRequestError(f"size must be 'WxH' (got {size!r})", provider=self.provider_name)
        if self._is_imagen(resolved):
            params: dict[str, Any] = {"sampleCount": n}
            if aspect:
                params["aspectRatio"] = aspect
            params.update(ours)
            body: dict[str, Any] = {"instances": [{"prompt": prompt}], "parameters": params}
            return f"/{model_path(resolved)}:predict", body, resolved
        if n != 1:
            raise InvalidRequestError(
                f"{resolved} makes one image per request (got n={n})",
                provider=self.provider_name,
                model=resolved,
            )
        gen: dict[str, Any] = {"responseModalities": ["TEXT", "IMAGE"]}
        if aspect:
            gen["imageConfig"] = {"aspectRatio": aspect}
        gen.update(ours)
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
        return f"/{model_path(resolved)}:generateContent", body, resolved

    def _parse(self, data: Any, model: str) -> list[GeneratedImage]:
        images: list[GeneratedImage] = []
        if not isinstance(data, dict):
            raise OmniError(
                "gemini image response is not an object", provider="gemini", model=model, raw_error=data
            )
        if self._is_imagen(model):
            for pred in data.get("predictions") or []:
                if isinstance(pred, dict) and pred.get("bytesBase64Encoded"):
                    raw = _decode(pred["bytesBase64Encoded"], model=model)
                    images.append(
                        GeneratedImage(data=raw, mime_type=str(pred.get("mimeType") or "image/png"))
                    )
                else:
                    logger.warning("gemini image: a prediction has no image (filtered?); skipped")
        else:
            text: list[str] = []
            for cand in data.get("candidates") or []:
                parts = (
                    ((cand or {}).get("content") or {}).get("parts") or [] if isinstance(cand, dict) else []
                )
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    inline = part.get("inlineData") or part.get("inline_data")
                    if isinstance(inline, dict) and inline.get("data"):
                        raw = _decode(inline["data"], model=model)
                        mime = str(inline.get("mimeType") or inline.get("mime_type") or "image/png")
                        images.append(GeneratedImage(data=raw, mime_type=mime))
                    elif isinstance(part.get("text"), str):
                        text.append(part["text"])
            if images and text:
                images[0].revised_prompt = "".join(text).strip() or None
        if not images:
            raise OmniError(
                "gemini image response has no image (blocked or text only)",
                provider=self.provider_name,
                model=model,
                raw_error=data,
            )
        return images

    def _response(self, data: Any, model: str, started: float, result: Any) -> ImageResponse:
        images = self._parse(data, model)
        meta = ResponseMeta(
            provider=self.provider_name,
            model=model,
            latency_ms=(time.monotonic() - started) * 1000.0,
            attempts=result.attempts,
        )
        return ImageResponse(images=images, meta=meta)

    def _json(self, result: Any) -> Any:
        try:
            return result.json()
        except ValueError as exc:
            raise OmniError(
                f"gemini image returned a non-JSON body (check base_url={self.base_url})",
                provider=self.provider_name,
                raw_error=exc,
            ) from exc

    # ------------------------------------------------------------------ 公開

    def generate_image(
        self,
        prompt: str,
        *,
        model: str | None = None,
        size: str = "1024x1024",
        n: int = 1,
        **provider_options: Any,
    ) -> ImageResponse:
        path, body, resolved = self._request(prompt, model, size, n, provider_options)
        started = time.monotonic()
        result = self._sync.request("POST", path, json=body)
        return self._response(self._json(result), resolved, started, result)

    async def agenerate_image(
        self,
        prompt: str,
        *,
        model: str | None = None,
        size: str = "1024x1024",
        n: int = 1,
        **provider_options: Any,
    ) -> ImageResponse:
        path, body, resolved = self._request(prompt, model, size, n, provider_options)
        started = time.monotonic()
        result = await self._async.request("POST", path, json=body)
        return self._response(self._json(result), resolved, started, result)

    # ------------------------------------------------------------------ 画像のモデルの一覧（課金なし）

    @staticmethod
    def _image_models(pages: list[Any]) -> list[str]:
        out: list[str] = []
        for data in pages:
            for m in (data.get("models") if isinstance(data, dict) else None) or []:
                if not isinstance(m, dict) or not isinstance(m.get("name"), str):
                    continue
                name = m["name"].removeprefix("models/")
                methods = m.get("supportedGenerationMethods") or []
                imagen = name.startswith("imagen-") and "predict" in methods
                native = "image" in name and "generateContent" in methods and "embed" not in name
                if (imagen or native) and name not in out:
                    out.append(name)
        return out

    def list_models(self) -> list[str]:
        """画像を作れるモデルの名前（その場で ``GET /models`` を引く）。"""
        pages: list[Any] = []
        token: str | None = None
        for _ in range(20):
            params: dict[str, Any] = {"pageSize": 100, **({"pageToken": token} if token else {})}
            data = self._json(self._sync.request("GET", "/models", params=params))
            pages.append(data)
            token = data.get("nextPageToken") if isinstance(data, dict) else None
            if not token:
                break
        return self._image_models(pages)

    async def alist_models(self) -> list[str]:
        pages: list[Any] = []
        token: str | None = None
        for _ in range(20):
            params: dict[str, Any] = {"pageSize": 100, **({"pageToken": token} if token else {})}
            data = self._json(await self._async.request("GET", "/models", params=params))
            pages.append(data)
            token = data.get("nextPageToken") if isinstance(data, dict) else None
            if not token:
                break
        return self._image_models(pages)

    def close(self) -> None:
        self._sync.close()
        self._async.mark_closed_sync()

    async def aclose(self) -> None:
        await self._async.aclose()
        self._sync.close()
