"""寛容な JSON 取り出しの単体試験（Mnemo の実測事故を再現する）。"""

from __future__ import annotations

import json

import pytest

from omni_ai._json_extract import extract_json_block, parse_json_response, repair_trailing_commas


def test_plain_object():
    assert parse_json_response('{"a": 1}') == {"a": 1}


def test_fenced_json():
    text = "```json\n{\"a\": 1}\n```"
    assert parse_json_response(text) == {"a": 1}


def test_fence_with_prose_before_and_after():
    """KG 0 ノード事故（2026-07-30）の再現。"""
    text = "以下は結果です。\n\n```json\n{\"nodes\": [], \"edges\": []}\n```\n\n以上です。"
    assert parse_json_response(text) == {"nodes": [], "edges": []}


def test_trailing_comma_repair():
    """gemma4:31b の末尾カンマ事故（2026-10-12）の再現。"""
    text = '{"a": 1, "b": [1, 2,],}'
    assert parse_json_response(text) == {"a": 1, "b": [1, 2]}


def test_extra_data_after_valid_json():
    """`Extra data` 事故（6 日 208 件）の再現: 先頭 JSON のあとに同じ JSON の再掲や説明が続く。"""
    text = '{"unknown": ["foo"]}\n\n（注: 上の JSON の意味は...）\n{"unknown": ["foo"]}'
    assert parse_json_response(text) == {"unknown": ["foo"]}


def test_json_in_middle_of_prose():
    text = "これが結果: {\"x\": 42} です"
    assert parse_json_response(text) == {"x": 42}


def test_truncated_json_raises():
    with pytest.raises(json.JSONDecodeError):
        parse_json_response('{"a": 1, "b":')


def test_trailing_comma_in_string_untouched():
    assert repair_trailing_commas('{"a": "x,"}') == '{"a": "x,"}'


def test_extract_only():
    assert extract_json_block("ignored\n```json\n{\"a\":1}\n```\nignored") == '{"a":1}'


# 実運用の事故（2026-12-08・研究の型の q1）: フェンスの中で完結したオブジェクトの後ろに
# 余分な `]` `}` が付き、`Extra data` で周が丸ごと落ちた。フェンスの中も、フェンスの無い応答と
# 同じ規則（先頭の完結した値＋余り）で読む。
_EXTRA_CLOSERS_IN_FENCE = (
    '```json\n{\n  "questions": [\n'
    '    {"id": "Q1", "mode": "research", "text": "問い1",\n'
    '     "origin": {"kind": "master", "ref": "r15.M1"}},\n'
    '    {"id": "Q2", "mode": "reasoning", "text": "問い2",\n'
    '     "origin": {"kind": "hypothesis", "ref": "r7.H2"}}\n'
    '  ],\n  "reasoned": [\n'
    '    {"question": "Q2", "answer": "答え",\n     "unanswerable": false, "why": ""}\n'
    '  ],\n  "request": "依頼文\\n- 観点"}\n]\n}\n```'
)


def test_fenced_extra_closers_after_complete_value_reads_first_value():
    got = parse_json_response(_EXTRA_CLOSERS_IN_FENCE)
    assert [q["id"] for q in got["questions"]] == ["Q1", "Q2"]
    assert got["reasoned"][0]["question"] == "Q2" and got["request"] == "依頼文\n- 観点"


def test_fenced_extra_data_is_cut_at_first_matching_bracket():
    assert extract_json_block('```json\n{"a": 1}\n]\n}\n```') == '{"a": 1}'
    assert extract_json_block('```json\n[1, 2]\n[1, 2]\n```') == "[1, 2]"


def test_fenced_extra_data_cut_leaves_a_warning(caplog):
    with caplog.at_level("WARNING", logger="omni_ai"):
        assert parse_json_response('```json\n{"a": 1}\n]\n}\n```') == {"a": 1}
    hits = [r.getMessage() for r in caplog.records if r.name == "omni_ai" and r.levelname == "WARNING"]
    assert len(hits) == 1 and "after the first JSON value" in hits[0]


def test_clean_fenced_json_is_unchanged_and_silent(caplog):
    with caplog.at_level("WARNING", logger="omni_ai"):
        assert extract_json_block('```json\n{"a": [1, {"b": "}"}]}\n```') == '{"a": [1, {"b": "}"}]}'
        assert parse_json_response('```json\n{"a": 1}\n```') == {"a": 1}
    assert [r for r in caplog.records if r.name == "omni_ai"] == []


def test_fenced_truncated_json_still_raises():
    with pytest.raises(json.JSONDecodeError):
        parse_json_response('```json\n{"a": [1, 2\n```')
    with pytest.raises(json.JSONDecodeError):
        parse_json_response('```json\n{\n  "facts":\n```')


def test_fenced_block_whose_first_span_does_not_parse_is_returned_whole():
    # 先頭の対応括弧までが JSON として読めない（中身の崩れ）なら切らずに丸ごと返す（呼び手の直しに委ねる）
    block = '{"a": 1,}\n{"b": 2}'
    assert extract_json_block(f"```json\n{block}\n```") == block
