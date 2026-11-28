"""MLXLMChatAdapter — mlx-lm（Apple MLX）によるプロセス内の Chat。

extras ``[mlx]``。Apple Silicon の macOS 専用。

- サーバーを立てず、呼び出し側のプロセスでモデルを読み込んで生成する（初回利用時に 1 度だけ読み込む）
- ``model`` は Hugging Face のリポジトリ名（``mlx-community/gemma-4-e2b-it-4bit``）か、変換済みモデルの
  **ディレクトリパス**。既定のモデルは持たない。同時に保持するモデルは 1 本
  （別のモデルを指定すると読み替える）
- 生成は 1 本ずつ直列に行う（MLX の GPU 実行は並行に向かない）。async は別スレッドで回す
- 思考モードはモデル（chat template）の既定に従う。呼び出しごとに
  ``provider_options={"mlx-lm": {"think": bool}}`` で切り替える。思考は tokenizer の
  ``think_start`` / ``think_end`` で本文から分け、``reasoning`` に入れる
- ツール呼び出し: chat template にツールを渡し、tokenizer の ``tool_call_start`` / ``tool_call_end`` で
  囲まれた部分を ``tool_parser`` で ``ToolCall`` に戻す。``tool_choice`` は ``"auto"`` / ``"none"`` だけ
  （生成を縛る仕組みが無いので ``"required"`` と関数名の指定は ``UnsupportedFeatureError``。Ollama と同じ）
- 構造化出力: スキーマを system に入れて生成し、受け取った後に検査する
  （合わなければ ``SchemaValidationError``）
- 画像入力: extras ``[mlx-vlm]`` を入れ、画像を読めるモデル（config に ``vision_config``）を使うとき、
  モデルを mlx-vlm で読み込む。プロンプトの組み立て・思考・ツールの解析は mlx-lm の tokenizer のまま。
  画像は bytes / Path / ストリームで渡す（``UrlRef`` は SDK が自動ダウンロードしないので受け付けない）
"""

from __future__ import annotations

import contextlib
import json
import logging
import platform
import queue
import sys
import threading
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

import anyio.to_thread
from pydantic import BaseModel, ValidationError

from ..._media import load_bytes
from ...capabilities import ChatCapability, ToolChoice
from ...exceptions import (
    InvalidRequestError,
    NotFoundError,
    OmniError,
    ProviderTimeoutError,
    SchemaValidationError,
    StreamInterruptedError,
    UnsupportedFeatureError,
)
from ...types import (
    BuiltinTool,
    ChatMessage,
    ChatResponse,
    MediaPart,
    ResponseMeta,
    Role,
    StreamEvent,
    TextPart,
    ToolCall,
    ToolDefinition,
    ToolSpec,
    Usage,
)
from ...types.common import FinishReason
from ...types.media import FileRef, UrlRef
from ...types.tools import new_tool_call_id, normalize_json_schema
from .._base import strip_code_fence

__all__ = ["MLXBackend", "MLXLMChatAdapter", "is_supported_platform"]

logger = logging.getLogger("omni_ai")

PROVIDER = "mlx-lm"
DEFAULT_MAX_TOKENS = 8192
# provider_options={"mlx-lm": {...}} で受け付けるキー
_SAMPLER_KEYS = ("top_p", "top_k", "min_p")
_OPTION_KEYS = frozenset({"think", *_SAMPLER_KEYS})
# 1 枚の画像の上限（ローカルで読むだけだが、誤って巨大なファイルを渡したときに止める）
IMAGE_LIMIT_BYTES = 32 * 1024 * 1024
_SCHEMA_INSTRUCTION = (
    "Reply with only a JSON object that matches this JSON Schema. "
    "No prose, no explanations, no code fences.\nJSON Schema:\n"
)


def is_supported_platform() -> bool:
    """mlx-lm が動くのは Apple Silicon の macOS だけ。"""
    return sys.platform == "darwin" and platform.machine() == "arm64"


# ----------------------------------------------------------------------------- 実行部（差し替え可能）


@dataclass
class GenChunk:
    """生成の 1 区切り（mlx-lm の ``GenerationResponse`` から必要なものだけ）。"""

    text: str
    prompt_tokens: int = 0
    generation_tokens: int = 0
    finish_reason: str | None = None


class Backend(Protocol):
    """モデルの読み込み・プロンプトの組み立て・生成。試験では偽物に差し替える。"""

    def load(self, model: str) -> tuple[Any, Any]: ...

    def render(
        self,
        tokenizer: Any,
        messages: list[dict[str, Any]],
        think: bool | None,
        tools: list[dict[str, Any]] | None,
    ) -> str: ...

    def think_markers(self, tokenizer: Any) -> tuple[str, str] | None: ...

    def tool_markers(self, tokenizer: Any) -> tuple[str, str] | None: ...

    def parse_tool_call(self, tokenizer: Any, body: str, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """区切りの内側の文字列を ``[{"name": ..., "arguments": {...}}, ...]`` にする。"""
        ...

    def accepts_images(self, model: Any) -> bool: ...

    def generate(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        *,
        images: list[bytes],
        max_tokens: int,
        temperature: float | None,
        sampler_options: dict[str, Any],
    ) -> Iterator[GenChunk]: ...

    def release(self) -> None: ...


@dataclass
class _VisionModel:
    """mlx-vlm で読み込んだモデル（画像も読める）。"""

    model: Any
    processor: Any


def _has_mlx_vlm() -> bool:
    import importlib.util

    return importlib.util.find_spec("mlx_vlm") is not None


class MLXBackend:
    """本物の mlx-lm（画像を読めるモデルで mlx-vlm があれば mlx-vlm）を呼ぶ実行部。

    ``vision=False`` にすると、画像を読めるモデルでも mlx-lm で読み込む（画像は使えないが、
    視覚部分の重みを持たないぶんメモリが少ない。gemma-4-e2b-it-4bit で 4.2GB → 2.7GB・実測）。
    """

    def __init__(self, *, vision: bool = True) -> None:
        self.vision = vision

    def load(self, model: str) -> tuple[Any, Any]:
        try:
            from mlx_lm import utils as lm_utils
        except ImportError as exc:  # pragma: no cover - extras 未導入
            raise ImportError(
                'MLXLMChatAdapter requires mlx-lm: pip install "omni-ai-sdk[mlx]" (Apple Silicon macOS only)'
            ) from exc
        path = lm_utils._download(model)
        config = lm_utils.load_config(path)
        if self.vision and config.get("vision_config") and _has_mlx_vlm():
            from mlx_vlm.utils import load as vlm_load

            vlm_model, processor = vlm_load(str(path))
            # 組み立て・思考・ツールの解析は、テキストだけのときと同じ mlx-lm の tokenizer で行う
            # load_tokenizer は型注釈が無い。extras の有無で mypy の見え方が変わるので Any で受ける
            load_tokenizer: Any = lm_utils.load_tokenizer
            tokenizer = load_tokenizer(path, eos_token_ids=config.get("eos_token_id"))
            return _VisionModel(vlm_model, processor), tokenizer
        from mlx_lm import load

        loaded = load(str(path))
        return loaded[0], loaded[1]

    def render(
        self,
        tokenizer: Any,
        messages: list[dict[str, Any]],
        think: bool | None,
        tools: list[dict[str, Any]] | None,
    ) -> str:
        kw: dict[str, Any] = {}
        if think is not None:
            # mlx-lm の TokenizerWrapper がモデルごとの引数名（enable_thinking など）に読み替える
            kw["enable_thinking"] = think
        if tools:
            kw["tools"] = tools
        return str(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kw))

    def think_markers(self, tokenizer: Any) -> tuple[str, str] | None:
        return _marker_pair(getattr(tokenizer, "think_start", None), getattr(tokenizer, "think_end", None))

    def tool_markers(self, tokenizer: Any) -> tuple[str, str] | None:
        if not getattr(tokenizer, "has_tool_calling", False):
            return None
        return _marker_pair(
            getattr(tokenizer, "tool_call_start", None), getattr(tokenizer, "tool_call_end", None)
        )

    def parse_tool_call(self, tokenizer: Any, body: str, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        parsed = tokenizer.tool_parser(body, tools)
        return parsed if isinstance(parsed, list) else [parsed]

    def accepts_images(self, model: Any) -> bool:
        return isinstance(model, _VisionModel)

    def generate(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        *,
        images: list[bytes],
        max_tokens: int,
        temperature: float | None,
        sampler_options: dict[str, Any],
    ) -> Iterator[GenChunk]:
        if isinstance(model, _VisionModel):
            yield from self._generate_vlm(
                model, tokenizer, prompt, images, max_tokens, temperature, sampler_options
            )
            return
        from mlx_lm import stream_generate

        kw: dict[str, Any] = {"max_tokens": max_tokens}
        if temperature is not None or sampler_options:
            from mlx_lm.sample_utils import make_sampler

            skw = dict(sampler_options)
            if temperature is not None:
                skw["temp"] = temperature
            kw["sampler"] = make_sampler(**skw)
        for r in stream_generate(model, tokenizer, prompt, **kw):
            yield GenChunk(
                text=r.text,
                prompt_tokens=int(r.prompt_tokens),
                generation_tokens=int(r.generation_tokens),
                finish_reason=r.finish_reason,
            )

    @staticmethod
    def _generate_vlm(
        model: _VisionModel,
        tokenizer: Any,
        prompt: str,
        images: list[bytes],
        max_tokens: int,
        temperature: float | None,
        sampler_options: dict[str, Any],
    ) -> Iterator[GenChunk]:
        import io

        from mlx_vlm.generate.dispatch import stream_generate
        from PIL import Image

        pictures: Any = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        # mlx-vlm は指定が無いとモデルの generation_config（Gemma 4 では temperature=1.0）で標本を取る。
        # mlx-lm の経路（既定は貪欲）と振る舞いをそろえるため、指定が無ければ 0.0 を渡す
        kw: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": 0.0 if temperature is None else temperature,
            **sampler_options,
        }
        # mlx-vlm の文字列は空白の区切りでしか出てこない（日本語は最後に一度に届く）。
        # トークンを mlx-lm の detokenizer に通し、mlx-lm の経路と同じ細かさで流す。
        # mlx-vlm は 1 トークンに 1 件返す。finish_reason の入った最後の 1 件は締めくくりで、
        # 新しいトークンではない（stop なら EOS、length なら直前のトークンの繰り返し。実測）
        detok = tokenizer.detokenizer
        for r in stream_generate(model.model, model.processor, prompt, image=pictures or None, **kw):
            if r.finish_reason is None:
                detok.add_token(int(r.token or 0))
            else:
                detok.finalize()
            yield GenChunk(
                text=detok.last_segment,
                prompt_tokens=int(r.prompt_tokens),
                generation_tokens=int(r.generation_tokens),
                finish_reason=r.finish_reason,
            )

    def release(self) -> None:
        with contextlib.suppress(Exception):
            import mlx.core as mx

            mx.clear_cache()


def _marker_pair(start: Any, end: Any) -> tuple[str, str] | None:
    if isinstance(start, str) and isinstance(end, str) and start and end:
        return start, end
    return None


# ----------------------------------------------------------------------------- 思考の切り分け


class ThinkSplitter:
    """生成文を思考（reasoning）と本文（content）に分ける。区切りがトークンの途中で切れても扱える。"""

    def __init__(self, markers: tuple[str, str] | None, *, start_in_thinking: bool = False) -> None:
        self._markers = markers
        self._thinking = start_in_thinking
        self._buf = ""
        self._at_block_start = True

    def _emit(self, kind: str, text: str, out: list[tuple[str, str]]) -> None:
        if self._at_block_start:
            text = text.lstrip()
            if not text:
                return
            self._at_block_start = False
        out.append((kind, text))

    def feed(self, text: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if self._markers is None:
            if text:
                self._emit("content", text, out)
            return out
        self._buf += text
        while self._buf:
            marker = self._markers[1] if self._thinking else self._markers[0]
            kind = "reasoning" if self._thinking else "content"
            idx = self._buf.find(marker)
            if idx >= 0:
                if idx:
                    self._emit(kind, self._buf[:idx], out)
                self._buf = self._buf[idx + len(marker) :]
                self._thinking = not self._thinking
                self._at_block_start = True
                continue
            # 末尾が区切りの途中かもしれない分は持ち越す
            keep = _partial_suffix(self._buf, marker)
            if len(self._buf) > keep:
                self._emit(kind, self._buf[: len(self._buf) - keep], out)
                self._buf = self._buf[len(self._buf) - keep :]
            break
        return out

    def finish(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if self._buf:
            self._emit("reasoning" if self._thinking else "content", self._buf, out)
            self._buf = ""
        return out


def _partial_suffix(text: str, marker: str) -> int:
    """``text`` の末尾が ``marker`` の先頭と一致する最長の長さ。"""
    for n in range(min(len(marker) - 1, len(text)), 0, -1):
        if marker.startswith(text[-n:]):
            return n
    return 0


class ToolCallExtractor:
    """本文から ``start … end`` で囲まれたツール呼び出しを抜き出す。区切りがトークンの途中で切れても扱える。

    ``feed`` / ``finish`` は ``("content", 文字列)`` と ``("tool", 区切りの内側)`` の列を返す。
    """

    def __init__(self, markers: tuple[str, str]) -> None:
        self._start, self._end = markers
        self._inside = False
        self._buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self._buf += text
        while self._buf:
            marker = self._end if self._inside else self._start
            idx = self._buf.find(marker)
            if idx >= 0:
                if self._inside:
                    out.append(("tool", self._buf[:idx]))
                elif idx:
                    out.append(("content", self._buf[:idx]))
                self._buf = self._buf[idx + len(marker) :]
                self._inside = not self._inside
                continue
            if not self._inside:
                keep = _partial_suffix(self._buf, marker)
                if len(self._buf) > keep:
                    out.append(("content", self._buf[: len(self._buf) - keep]))
                    self._buf = self._buf[len(self._buf) - keep :]
            break  # 呼び出しの内側は終わりの区切りまで溜める
        return out

    def finish(self) -> list[tuple[str, str]]:
        """生成が終わったときの残り。終わりの区切りが無くても、内側にあった分は呼び出しとして返す。"""
        out: list[tuple[str, str]] = []
        if self._buf:
            out.append(("tool" if self._inside else "content", self._buf))
        self._buf = ""
        self._inside = False
        return out


# ----------------------------------------------------------------------------- 要求


@dataclass
class _Request:
    model: str
    messages: list[dict[str, Any]]
    max_tokens: int
    temperature: float | None
    timeout: float | None
    think: bool | None
    sampler_options: dict[str, Any] = field(default_factory=dict)
    tools: list[dict[str, Any]] = field(default_factory=list)  # chat template に渡す形
    images: list[bytes] = field(default_factory=list)
    response_schema: type[BaseModel] | None = None


def _is_oom(exc: BaseException) -> bool:
    msg = str(exc)
    return "Insufficient Memory" in msg or "OutOfMemory" in msg


class MLXLMChatAdapter(ChatCapability):
    provider_name: ClassVar[str] = PROVIDER

    def __init__(
        self,
        *,
        default_model: str | None = None,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
        backend: Backend | None = None,
    ) -> None:
        if backend is None and not is_supported_platform():
            raise UnsupportedFeatureError(
                f"mlx-lm runs only on Apple Silicon macOS (this is {sys.platform}/{platform.machine()})",
                provider=PROVIDER,
            )
        self.default_model = default_model
        self.default_max_tokens = default_max_tokens
        self._backend: Backend = backend or MLXBackend()
        self._loaded_name: str | None = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()  # 読み込みと生成を直列にする
        self._closed = False

    # ------------------------------------------------------------------ モデル

    @property
    def loaded_model(self) -> str | None:
        return self._loaded_name

    def _ensure_loaded(self, name: str) -> tuple[Any, Any]:
        """``self._lock`` を持った状態で呼ぶ。"""
        if self._closed:
            raise OmniError("adapter is closed", provider=PROVIDER)
        if self._loaded_name == name:
            return self._model, self._tokenizer
        if self._loaded_name is not None:
            logger.info("mlx-lm: unloading %s to load %s", self._loaded_name, name)
            self._model = self._tokenizer = None
            self._loaded_name = None
            self._backend.release()
        started = time.perf_counter()
        logger.info("mlx-lm: loading %s", name)
        try:
            self._model, self._tokenizer = self._backend.load(name)
        except ImportError:
            raise
        except Exception as exc:
            raise self._map_load_error(exc, name) from exc
        self._loaded_name = name
        logger.info("mlx-lm: loaded %s in %.1fs", name, time.perf_counter() - started)
        return self._model, self._tokenizer

    @staticmethod
    def _map_load_error(exc: Exception, name: str) -> OmniError:
        text = f"{type(exc).__name__}: {exc}"
        if _is_oom(exc):
            return OmniError(
                f"not enough GPU memory to load the model: {text}",
                provider=PROVIDER,
                model=name,
                raw_error=exc,
            )
        not_found = isinstance(exc, FileNotFoundError) or type(exc).__name__ in (
            "RepositoryNotFoundError",
            "GatedRepoError",
            "EntryNotFoundError",
            "LocalEntryNotFoundError",
        )
        if not_found:
            return NotFoundError(f"model not found: {text}", provider=PROVIDER, model=name, raw_error=exc)
        return OmniError(
            f"mlx-lm failed to load the model: {text}", provider=PROVIDER, model=name, raw_error=exc
        )

    # ------------------------------------------------------------------ 要求の正規化

    def _prepare(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None,
        temperature: float | None,
        max_tokens: int | None,
        tools: Sequence[ToolSpec] | None,
        tool_choice: ToolChoice,
        response_schema: type[BaseModel] | None,
        timeout: float | None,
        provider_options: dict[str, Any],
    ) -> _Request:
        resolved = model or self.default_model
        if not resolved:
            raise InvalidRequestError(
                "model is required (mlx-lm adapter has no default_model)", provider=PROVIDER
            )
        resolved = _normalize_model(resolved)
        functions: list[ToolDefinition] = []
        for t in tools or ():
            if isinstance(t, BuiltinTool):
                raise UnsupportedFeatureError(
                    f"{t.value} is not executed server-side by {PROVIDER}; "
                    "use ToolRunner (ai.tools.arun) to emulate it client-side",
                    provider=PROVIDER,
                    model=resolved,
                )
            if isinstance(t, ToolDefinition):
                functions.append(t)
            else:
                raise TypeError(f"unsupported tool spec: {t!r}")
        if functions and tool_choice not in ("auto", "none"):
            raise UnsupportedFeatureError(
                f"mlx-lm cannot force tool calls (tool_choice={tool_choice!r}); use 'auto' or 'none'",
                provider=PROVIDER,
                model=resolved,
            )
        template_tools = (
            [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    },
                }
                for t in functions
            ]
            if tool_choice != "none"
            else []
        )
        ours: dict[str, Any] = {}
        for key, value in provider_options.items():
            if key == PROVIDER and isinstance(value, dict):
                ours = dict(value)
            else:
                logger.debug("mlx-lm adapter ignored provider option %r", key)
        unknown = sorted(set(ours) - _OPTION_KEYS)
        if unknown:
            raise InvalidRequestError(
                f"unknown mlx-lm option(s): {', '.join(unknown)} "
                f"(accepted: {', '.join(sorted(_OPTION_KEYS))})",
                provider=PROVIDER,
                model=resolved,
            )
        think = ours.get("think")
        if think is not None and not isinstance(think, bool):
            raise InvalidRequestError(
                "mlx-lm option 'think' must be a bool", provider=PROVIDER, model=resolved
            )
        limit = self.default_max_tokens if max_tokens is None else max_tokens
        if limit <= 0:
            raise InvalidRequestError("max_tokens must be positive", provider=PROVIDER, model=resolved)
        converted, images = _to_template_messages(messages, resolved)
        if response_schema is not None:
            converted = _with_schema_instruction(converted, response_schema)
        return _Request(
            model=resolved,
            messages=converted,
            max_tokens=limit,
            temperature=temperature,
            timeout=timeout,
            think=think,
            sampler_options={k: ours[k] for k in _SAMPLER_KEYS if k in ours},
            tools=template_tools,
            images=images,
            response_schema=response_schema,
        )

    # ------------------------------------------------------------------ 生成（芯）

    def _run(self, req: _Request, cancel: threading.Event | None = None) -> Iterator[StreamEvent]:
        """ロックを持って 1 本生成し、イベントを流す。最後に message_complete を出す。"""
        started = time.perf_counter()
        deadline = started + req.timeout if req.timeout is not None else None
        emitted = False
        with self._lock:
            mdl, tok = self._ensure_loaded(req.model)
            if req.images and not self._backend.accepts_images(mdl):
                raise UnsupportedFeatureError(
                    "this model was loaded without image support; image input needs a vision model "
                    '(config.json has vision_config) and mlx-vlm: pip install "omni-ai-sdk[mlx-vlm]"',
                    provider=PROVIDER,
                    model=req.model,
                )
            tool_markers = self._backend.tool_markers(tok) if req.tools else None
            if req.tools and tool_markers is None:
                raise UnsupportedFeatureError(
                    "this model's tokenizer has no tool-calling format known to mlx-lm",
                    provider=PROVIDER,
                    model=req.model,
                )
            try:
                prompt = self._backend.render(tok, req.messages, req.think, req.tools or None)
            except Exception as exc:
                raise InvalidRequestError(
                    f"chat template failed: {type(exc).__name__}: {exc}",
                    provider=PROVIDER,
                    model=req.model,
                    raw_error=exc,
                ) from exc
            markers = self._backend.think_markers(tok)
            # chat template が思考の開始をプロンプト側に置く型（本文が思考の途中から始まる）
            opened = markers is not None and prompt.rstrip().endswith(markers[0])
            splitter = ThinkSplitter(markers, start_in_thinking=opened)
            extractor = ToolCallExtractor(tool_markers) if tool_markers is not None else None
            content: list[str] = []
            reasoning: list[str] = []
            calls: list[ToolCall] = []
            first_at: float | None = None
            last: GenChunk | None = None

            def events(parts: list[tuple[str, str]], final: bool = False) -> Iterator[StreamEvent]:
                for kind, text in parts:
                    if kind == "content" and extractor is not None:
                        pieces = extractor.feed(text)
                    else:
                        pieces = [(kind, text)]
                    yield from pieces_to_events(pieces)
                if final and extractor is not None:
                    yield from pieces_to_events(extractor.finish())

            def pieces_to_events(pieces: list[tuple[str, str]]) -> Iterator[StreamEvent]:
                nonlocal first_at
                for kind, text in pieces:
                    if first_at is None:
                        first_at = time.perf_counter()
                    if kind == "tool":
                        for tc in self._parse_calls(tok, text, req):
                            calls.append(tc)
                            yield StreamEvent(type="tool_call", tool_call=tc)
                    elif kind == "reasoning":
                        reasoning.append(text)
                        yield StreamEvent(type="reasoning_delta", delta_text=text)
                    elif text:
                        content.append(text)
                        yield StreamEvent(type="text_delta", delta_text=text)

            try:
                for chunk in self._backend.generate(
                    mdl,
                    tok,
                    prompt,
                    images=req.images,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    sampler_options=req.sampler_options,
                ):
                    last = chunk
                    for ev in events(splitter.feed(chunk.text)):
                        yield ev
                        emitted = True
                    if cancel is not None and cancel.is_set():
                        return
                    if deadline is not None and time.perf_counter() > deadline:
                        raise ProviderTimeoutError(
                            f"generation exceeded timeout={req.timeout}s", provider=PROVIDER, model=req.model
                        )
                for ev in events(splitter.finish(), final=True):
                    yield ev
                    emitted = True
            except OmniError as exc:
                if emitted and not isinstance(exc, StreamInterruptedError):
                    raise StreamInterruptedError(
                        f"stream interrupted after partial output: {exc.message}",
                        provider=PROVIDER,
                        model=req.model,
                        raw_error=exc,
                    ) from exc
                raise
            except Exception as exc:
                text = f"{type(exc).__name__}: {exc}"
                if _is_oom(exc):
                    err: OmniError = OmniError(
                        f"not enough GPU memory to run the model (try a smaller model or raise "
                        f"iogpu.wired_limit_mb): {text}",
                        provider=PROVIDER,
                        model=req.model,
                        raw_error=exc,
                    )
                else:
                    err = OmniError(
                        f"mlx-lm generation failed: {text}", provider=PROVIDER, model=req.model, raw_error=exc
                    )
                if emitted:
                    raise StreamInterruptedError(
                        f"stream interrupted after partial output: {err.message}",
                        provider=PROVIDER,
                        model=req.model,
                        raw_error=err,
                    ) from exc
                raise err from exc
        finish: FinishReason
        if calls:
            finish = "tool_calls"
        elif last is not None and last.finish_reason == "length":
            finish = "length"
        else:
            finish = "stop"
        prompt_tokens = last.prompt_tokens if last else 0
        completion = last.generation_tokens if last else 0
        meta = ResponseMeta(
            provider=PROVIDER,
            model=req.model,
            latency_ms=(time.perf_counter() - started) * 1000,
            time_to_first_event_ms=(first_at - started) * 1000 if first_at is not None else None,
            estimated_cost_usd=0.0,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion,
                total_tokens=prompt_tokens + completion,
            ),
        )
        res = ChatResponse(
            content="".join(content),
            reasoning="".join(reasoning) or None,
            tool_calls=calls,
            finish_reason=finish,
            meta=meta,
        )
        if req.response_schema is not None and finish != "tool_calls":
            try:
                res.parsed = req.response_schema.model_validate_json(strip_code_fence(res.content or ""))
            except (ValidationError, ValueError) as exc:
                raise SchemaValidationError(
                    f"response did not match {req.response_schema.__name__}: {exc}",
                    provider=PROVIDER,
                    model=req.model,
                    raw_error=exc,
                ) from exc
        yield StreamEvent(type="message_complete", finish_reason=finish, response=res, meta=meta)

    def _parse_calls(self, tok: Any, body: str, req: _Request) -> list[ToolCall]:
        try:
            parsed = self._backend.parse_tool_call(tok, body.strip(), req.tools)
        except Exception as exc:
            raise OmniError(
                f"could not parse the model's tool call ({type(exc).__name__}: {exc}); "
                f"the text was {body[:200]!r}",
                provider=PROVIDER,
                model=req.model,
                raw_error=exc,
            ) from exc
        out: list[ToolCall] = []
        for item in parsed:
            args = item.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            out.append(
                ToolCall(
                    id=new_tool_call_id(),
                    name=str(item.get("name", "")),
                    arguments=args if isinstance(args, dict) else {"_raw": args},
                )
            )
        return out

    # ------------------------------------------------------------------ 公開面（同期）

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
        tool_choice: ToolChoice = "auto",
        response_schema: type[BaseModel] | None = None,
        timeout: float | None = None,
        **provider_options: Any,
    ) -> ChatResponse:
        req = self._prepare(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_schema=response_schema,
            timeout=timeout,
            provider_options=provider_options,
        )
        return _collect(self._run(req))

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
        tool_choice: ToolChoice = "auto",
        response_schema: type[BaseModel] | None = None,
        timeout: float | None = None,
        **provider_options: Any,
    ) -> Iterator[StreamEvent]:
        req = self._prepare(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_schema=response_schema,
            timeout=timeout,
            provider_options=provider_options,
        )
        return self._run(req)

    # ------------------------------------------------------------------ 公開面（非同期）

    async def agenerate(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
        tool_choice: ToolChoice = "auto",
        response_schema: type[BaseModel] | None = None,
        timeout: float | None = None,
        **provider_options: Any,
    ) -> ChatResponse:
        req = self._prepare(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_schema=response_schema,
            timeout=timeout,
            provider_options=provider_options,
        )
        return await anyio.to_thread.run_sync(lambda: _collect(self._run(req)))

    def astream(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
        tool_choice: ToolChoice = "auto",
        response_schema: type[BaseModel] | None = None,
        timeout: float | None = None,
        **provider_options: Any,
    ) -> AsyncIterator[StreamEvent]:
        req = self._prepare(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_schema=response_schema,
            timeout=timeout,
            provider_options=provider_options,
        )
        return self._astream(req)

    async def _astream(self, req: _Request) -> AsyncIterator[StreamEvent]:
        """生成はスレッドで回し、イベントを順に受け取る。途中で抜けたら生成を止める。"""
        done = object()
        q: queue.Queue[Any] = queue.Queue(maxsize=64)
        cancel = threading.Event()

        def put(item: Any) -> None:
            while not cancel.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return
                except queue.Full:
                    continue

        def worker() -> None:
            try:
                for ev in self._run(req, cancel):
                    put(ev)
            except BaseException as exc:  # 受け手に渡す
                put(("error", exc))
            finally:
                put(done)

        def take() -> Any:
            # 受け手が取り消されてもスレッドが残り続けないよう、短い間隔で起きる
            while True:
                try:
                    return q.get(timeout=0.1)
                except queue.Empty:
                    if cancel.is_set():
                        return done

        thread = threading.Thread(target=worker, name="omni-mlx-lm-generate", daemon=True)
        thread.start()
        try:
            while True:
                item = await anyio.to_thread.run_sync(take, abandon_on_cancel=True)
                if item is done:
                    break
                if isinstance(item, tuple) and item and item[0] == "error":
                    raise item[1]
                yield item
        finally:
            cancel.set()
            # 生成はトークンの区切りで止まる。ロックを放すまで待つ（イベントループは塞がない）
            await anyio.to_thread.run_sync(thread.join)

    # ------------------------------------------------------------------ 後始末

    def close(self) -> None:
        with self._lock:
            self._model = self._tokenizer = None
            self._loaded_name = None
            self._closed = True
            self._backend.release()

    async def aclose(self) -> None:
        await anyio.to_thread.run_sync(self.close)


# ----------------------------------------------------------------------------- 補助


def _normalize_model(name: str) -> str:
    """``~`` を含むローカルパスは展開する（リポジトリ名はそのまま）。"""
    if name.startswith("~"):
        return str(Path(name).expanduser())
    return name


def _to_template_messages(
    messages: Sequence[ChatMessage], model: str
) -> tuple[list[dict[str, Any]], list[bytes]]:
    """chat template に渡す形にする。

    画像は本文の位置に ``{"type": "image"}`` を置き、中身（bytes）は出てきた順に別の列で返す。
    """
    out: list[dict[str, Any]] = []
    images: list[bytes] = []
    for m in messages:
        entry: dict[str, Any] = {"role": m.role.value}
        if isinstance(m.content, str) or not any(isinstance(p, MediaPart) for p in m.content):
            entry["content"] = m.text()
        else:
            parts: list[dict[str, Any]] = []
            for p in m.content:
                if isinstance(p, TextPart):
                    parts.append({"type": "text", "text": p.text})
                    continue
                if p.type != "image":
                    raise UnsupportedFeatureError(
                        f"mlx-lm accepts images only (got {p.type})", provider=PROVIDER, model=model
                    )
                if isinstance(p.source, (UrlRef, FileRef)):
                    raise UnsupportedFeatureError(
                        "mlx-lm reads local images only; pass bytes, Path or a stream "
                        "(the SDK does not download UrlRef)",
                        provider=PROVIDER,
                        model=model,
                    )
                images.append(load_bytes(p.source, limit=IMAGE_LIMIT_BYTES, provider=PROVIDER))
                parts.append({"type": "image"})
            entry["content"] = parts
        if m.role == Role.ASSISTANT and m.tool_calls:
            entry["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
                for tc in m.tool_calls
            ]
        if m.role == Role.TOOL:
            if m.tool_call_id:
                entry["tool_call_id"] = m.tool_call_id
            if m.name:
                entry["name"] = m.name
        out.append(entry)
    if not out:
        raise InvalidRequestError("messages must not be empty", provider=PROVIDER, model=model)
    return out, images


def _with_schema_instruction(messages: list[dict[str, Any]], schema: type[BaseModel]) -> list[dict[str, Any]]:
    """スキーマの指示を system に足す（system が無ければ先頭に置く）。"""
    instruction = _SCHEMA_INSTRUCTION + json.dumps(
        normalize_json_schema(schema.model_json_schema()), ensure_ascii=False
    )
    out = [dict(m) for m in messages]
    if out and out[0]["role"] == "system" and isinstance(out[0]["content"], str):
        base = out[0]["content"]
        out[0]["content"] = f"{base}\n\n{instruction}" if base else instruction
    else:
        out.insert(0, {"role": "system", "content": instruction})
    return out


def _collect(events: Iterator[StreamEvent]) -> ChatResponse:
    for ev in events:
        if ev.type == "message_complete" and ev.response is not None:
            return ev.response
    raise OmniError("generation ended without a response", provider=PROVIDER)  # pragma: no cover
