---
sprint_id: f6dcdb4f-522e-47a7-a133-b568eb9e0b5e
version: 1
status: executing
size: おまかせ
created_at: 2026-11-15
domain_tags: [python-sdk, chat, providers, local, mlx, mlx-vlm, macos, tools, structured-output, vision]
---

# スプリントゴール

mlx-lm プロバイダーに、ツール呼び出し・構造化出力・画像入力を加える（前スプリントで「必須」とした 3 つ）。

票: `.pair-agent/requests/2026-11-15-1610-mlx-lm-tools-schema-vision.md`

## 師匠の指示（原文）

- 2026-11-15（前スプリント中）「ツール呼び出しや号増加出力、画像入力は実用上は必要なので、次ステップでは必ず実装する前提で進めて」
- 2026-11-15「次のスプリントに進んで」（前スプリントの振り返りは先送り）

## 師匠の決定（選択肢への回答 2026-11-15）

- 画像入力: 最初の回答「とりあえずこのまま、LLMが持つ画像能力を利用」→ 確認後「誤解していた、ならばmlx-vlmを導入」
  - → **mlx-vlm を導入する**（Gemma 4 の画像能力は mlx-lm では使えないため）
- 構造化出力: 「指示＋事後検査（推奨）」
  - → スキーマを system に入れて生成し、SDK 既存の検査（`model_validate_json`＋コードフェンス除去）で合わなければエラー。追加依存なし
- tool_choice: 「他プロバイダーと同じ扱い」→ 確認「あってます」
  - → Ollama と同じ。`"auto"` / `"none"` は受け付け、`"required"` と関数名指定は `UnsupportedFeatureError`
- サイズ: 「おまかせ」
  - → AI 推奨案で自律進行し、判断一覧を事後報告に集約する

## 探針 3（2026-11-15・M1 / 16GB、.venv: mlx-lm 0.32.2 / mlx 0.32.4 / transformers 5.23.0、gemma-4-e2b-it-4bit）

- ツール呼び出し: **通る**
  - tokenizer: `has_tool_calling=True`、区切り `<|tool_call>` / `<tool_call|>`、`tool_parser` あり
  - 「東京の天気を調べて」→ `<|tool_call>call:get_weather{city:<|"|>東京<|"|>}<tool_call|>`（0.9 秒）→ 解析器で `{'name': 'get_weather', 'arguments': {'city': '東京'}}`
  - 往復: assistant の `tool_calls`（arguments は dict）＋ `role: tool` の結果を chat template に渡すと `<|tool_response>…<tool_response|>` に組まれ、「東京の天気は**晴れ**で、気温は**18度**です。」
  - mlx-lm の server は、arguments が文字列なら `json.loads` して dict にしてから template に渡している
- 構造化出力: mlx-lm に JSON スキーマで生成を縛る仕組みは無い（server も response_format 非対応）。指示だけで 5/5 件、スキーマどおりの JSON（コードフェンスなし）
- 画像入力: mlx-lm 0.32 の画像対応は `processors.PROCESSORS = {"muse_spark": …}` だけ。Gemma 4 は `sanitize` で `vision_tower` 等の重みを捨てる → **Gemma 4 の画像は mlx-lm では不可**
- mlx-vlm 0.7.12（PyPI）の依存: mlx>=0.32.4, transformers>=5.14.0, datasets, opencv-python, mlx-audio, llguidance, fastapi, uvicorn など（重い）
- ディスクの空き: 17GB（使用率 97%）

## 探針 4（2026-11-15・作業用の別環境 → 後にプロジェクトの .venv にも導入）

- mlx-vlm 0.7.12 を入れても既存の版は動かない（mlx 0.32.4 / transformers 5.23.0 / mlx-lm 0.32.2 のまま。追加 14 パッケージ・約 0.8GB）
- Gemma 4 e2b を mlx-vlm で読み込み: 3.8 秒、ピーク 4.2GB。画像「赤色の正方形と青色の円」、2 枚の比較も可。テキスト 34 トークン/秒
- mlx-lm の tokenizer（`load_tokenizer`）で組み立てたプロンプトを mlx-vlm で生成できる → 思考の既定（ON）・区切り・ツールの解析を mlx-lm の経路と共通にできる
- **mlx-vlm の `GenerationResult.text` は空白の区切りでしか出ない**（日本語は最後に一度に届く）。トークン（`r.token`）を mlx-lm の detokenizer に通せば 1 トークンずつ流れる
- mlx-vlm は 1 トークンに 1 件返し、`finish_reason` 付きの最後の 1 件は締めくくり（stop なら EOS、length なら直前のトークンの繰り返し）
- mlx-vlm は temperature 未指定だとモデルの generation_config（1.0）で標本を取る（mlx-lm は貪欲）

## 判断（おまかせ。事後報告で確認）

- J-V1: ツール呼び出し — tokenizer の `tool_call_start` / `tool_call_end` / `tool_parser` で取り出す。区切りを持たないモデルに tools を渡したら `UnsupportedFeatureError`。tools を渡さなければ区切りは本文のまま。解析できなければ `OmniError`。終わりの区切りが無いまま終わったら内側を解析する
- J-V2: 構造化出力 — 師匠の決定どおり、指示＋事後検査。指示は英語で system に足す（system が無ければ先頭）。不一致は `SchemaValidationError`
- J-V3: tool_choice — 師匠の決定どおり、Ollama と同じ。組み込みツールも `UnsupportedFeatureError`
- J-V4: 画像入力 — extras `[mlx-vlm]` を `[mlx]` と分けて新設（依存が重いため）。`vision_config` があり mlx-vlm が入っていれば mlx-vlm で読み込み、テキストも同じモデルで処理（同時に持つのは 1 本）。テキストだけの経路は変えない
- J-V5: mlx-vlm 経路のストリーム — mlx-lm の detokenizer でトークンを文字にする（探針 4 の問題への対処）
- J-V6: mlx-vlm 経路の温度 — 指定が無ければ 0.0（mlx-lm の経路にそろえる）
- J-V7: 画像の受け取り方 — bytes / Path / ストリーム、1 枚 32MB まで。`UrlRef` / `FileRef` は断る（型の定義「SDK は自動ダウンロードしない」に従う）。画像以外のメディアも断る
- J-V8: `MLXBackend(vision=False)` — 画像を読めるモデルでも mlx-lm で読み込む切り替え（実物テストで両方の経路を試すため。公開の設定項目にはしていない）
- J-V9: プロジェクトの .venv に mlx-vlm を入れた（実物テストと記録のため。既存の版は変わらないことを dry-run で確認）
- J-V10: 試験 — 契約テストに 22 件追加（実応答 5 件を記録して再生）。実物テストは 2 件追加（mlx-lm 経路・mlx-vlm 経路）
- J-V11: git — **まだコミットしていない**（前スプリントの「コミット＋main へ push」は今回に引き継がず、師匠に確認する）

## 結果（2026-11-15）

- 契約・配線テスト 61 件通過。実物テスト 3 件通過（e2b、両方の経路）
- 全体 569 件通過・10 件失敗（変更前から落ちている MCP 6・web_fetch 4 と同じ）
- ruff 46 件・mypy 34 件（変更前と同じ。CI と同じ依存の環境でも同じ）

## 懸念

- （解消）mlx-vlm と mlx-lm の版の衝突 → 起きない（探針 4）
- （解消）同じモデルを両方で持つとメモリが倍 → mlx-vlm で読み込んだらテキストも同じモデルで処理し、1 本だけ持つ（J-V4）
- 残る: `[mlx-vlm]` を入れると、画像を使わない人もメモリが 1.5GB ほど増える（e2b で 2.7GB → 4.2GB）。避けるには `[mlx]` だけにする
- 残る: 構造化出力は縛らないので、小さいモデルでは `SchemaValidationError` になりうる（e2b では 5/5 件通った）
- 残る: mlx-vlm 0.7.12 の内部（`mlx_vlm.generate.dispatch.stream_generate` の位置、最後の 1 件が締めくくりという振る舞い）に依っている。版を上げたら実物テストで確かめる
- 未実施: 別コンテキストでの受入検査
