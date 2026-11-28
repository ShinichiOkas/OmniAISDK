"""mlx-lm の実物テスト。Apple Silicon の macOS で、mlx-lm が入っていて、
OMNI_LIVE_MLX_MODEL（HF のリポジトリ名かディレクトリパス）があるときだけ実行する。

例: OMNI_LIVE_MLX_MODEL=~/models/gemma-4-e2b-it-4bit（または mlx-community/gemma-4-e2b-it-4bit）
"""

import importlib.util
import os

import pytest
from pydantic import BaseModel

from omni_ai import ChatMessage, OmniClient, omni_tool
from omni_ai.providers.mlx_lm import MLXBackend, MLXLMChatAdapter, is_supported_platform
from omni_ai.types import MediaPart, TextPart

MODEL = os.environ.get("OMNI_LIVE_MLX_MODEL", "")
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not is_supported_platform(), reason="mlx-lm runs only on Apple Silicon macOS"),
    pytest.mark.skipif(importlib.util.find_spec("mlx_lm") is None, reason='pip install "omni-ai-sdk[mlx]"'),
    pytest.mark.skipif(not MODEL, reason="set OMNI_LIVE_MLX_MODEL=<repo id or directory>"),
]


async def test_live_generate_stream_and_think_switch() -> None:
    async with OmniClient(chat=MLXLMChatAdapter(default_model=MODEL)) as ai:
        off = await ai.chat.agenerate(
            [ChatMessage.user("日本の首都はどこ？一言で。")], max_tokens=256, **{"mlx-lm": {"think": False}}
        )
        assert "東京" in (off.content or "") and off.reasoning is None
        assert off.meta.usage.prompt_tokens > 0 and off.meta.usage.completion_tokens > 0
        assert off.finish_reason == "stop"

        evs = [e async for e in ai.chat.astream([ChatMessage.user("1 から 3 まで数えて。")], max_tokens=512)]
        assert evs[-1].type == "message_complete" and evs[-1].response is not None
        text = "".join(e.delta_text for e in evs if e.type == "text_delta")
        assert text == evs[-1].response.content and "3" in text
        for marker in ("<|channel>", "<channel|>", "<think>", "</think>"):
            assert marker not in text

        short = await ai.chat.agenerate(
            [ChatMessage.user("1 から 30 まで数えて。")], max_tokens=4, **{"mlx-lm": {"think": False}}
        )
        assert short.finish_reason == "length"


@omni_tool
def get_weather(city: str) -> str:
    """Get current weather for a city"""
    return "晴れ・18度"


class Person(BaseModel):
    name: str
    age: int
    hobbies: list[str]


OFF = {"mlx-lm": {"think": False}}


async def test_live_tools_schema_on_text_only_load() -> None:
    """画像なしの経路（mlx-lm で読み込み）でもツールと構造化出力が通る。"""
    async with OmniClient(chat=MLXLMChatAdapter(default_model=MODEL, backend=MLXBackend(vision=False))) as ai:
        await _tools_and_schema(ai)


@pytest.mark.skipif(importlib.util.find_spec("mlx_vlm") is None, reason='pip install "omni-ai-sdk[mlx-vlm]"')
async def test_live_image_tools_schema_on_vision_load() -> None:
    """画像を読めるモデルを mlx-vlm で読み込む経路。モデルが画像を読めない場合は飛ばす。"""
    adapter = MLXLMChatAdapter(default_model=MODEL)
    async with OmniClient(chat=adapter) as ai:
        await _tools_and_schema(ai)
        if not adapter._backend.accepts_images(adapter._model):
            pytest.skip("the model was not loaded with vision (no vision_config)")
        png = _shapes_png()
        msg = ChatMessage.user(
            [
                MediaPart(type="image", source=png, mime_type="image/png"),
                TextPart(text="図形の色を日本語で答えて。"),
            ]
        )
        evs = [e async for e in ai.chat.astream([msg], max_tokens=128, **OFF)]
        deltas = [e.delta_text for e in evs if e.type == "text_delta"]
        text = "".join(deltas)
        assert "赤" in text and "青" in text
        assert len(deltas) > 3  # 日本語でも 1 回にまとめず、少しずつ流れる


async def _tools_and_schema(ai: OmniClient) -> None:
    q = [ChatMessage.user("東京の天気を調べて")]
    res = await ai.chat.agenerate(q, tools=[get_weather], max_tokens=256, **OFF)
    assert res.finish_reason == "tool_calls"
    assert [(tc.name, tc.arguments.get("city")) for tc in res.tool_calls] == [("get_weather", "東京")]
    tc = res.tool_calls[0]
    follow = [
        *q,
        ChatMessage(role="assistant", content="", tool_calls=[tc]),
        ChatMessage.tool("晴れ・18度", tool_call_id=tc.id, name=tc.name),
    ]
    again = await ai.chat.agenerate(follow, tools=[get_weather], max_tokens=256, **OFF)
    assert again.finish_reason == "stop" and "晴" in (again.content or "")

    person = await ai.chat.agenerate(
        [ChatMessage.user("山田太郎は35歳で釣りと将棋が好き。")],
        response_schema=Person,
        max_tokens=256,
        **OFF,
    )
    assert isinstance(person.parsed, Person) and person.parsed.age == 35


def _shapes_png() -> bytes:
    import io

    from PIL import Image, ImageDraw

    im = Image.new("RGB", (320, 200), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([20, 40, 120, 140], fill="red")
    d.ellipse([180, 40, 280, 140], fill="blue")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()
