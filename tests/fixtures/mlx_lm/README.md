# mlx-lm の実応答（記録）

- 取得日: 2026-11-15
- 機械: Mac（arm64・Apple M1 / 16GB）
- 版: mlx-lm 0.32.2 / mlx 0.32.4
- モデル: mlx-community/gemma-4-e2b-it-4bit（ローカルのディレクトリから読み込み）
- 内容: `MLXBackend.render` が作ったプロンプトと、`MLXBackend.generate` が返した区切り（GenChunk）の列。温度は指定なし（mlx-lm の既定＝貪欲）

分かったこと:
- 思考モードは既定で ON（mlx-lm が `enable_thinking = has_thinking` を入れる）。思考は `<|channel>thought` … `<channel|>` で囲まれて本文に混ざる
- 区切りの文字列は 1 トークンずつ（`<|channel>` と `thought` が別の区切り）で届く
- 最後の区切りは text が空文字で finish_reason が入る

## 追加の記録（ツール・構造化出力・画像）

- 取得日: 2026-11-15
- 版: mlx-lm 0.32.2 / mlx-vlm 0.7.12 / mlx 0.32.4
- 経路: 画像を読めるモデルとして mlx-vlm で読み込み（`vision_loaded: true`）。プロンプトは mlx-lm の tokenizer で組み立て
- ファイル: `tool_call.json`（思考なし）・`tool_call_think.json`（思考の後に呼び出し）・`tool_roundtrip.json`（結果を返した後の回答）・`schema.json`（Person のスキーマ）・`image.json`（`shapes.png` を見せた）
- `tool_parses` は mlx-lm の `tool_parser` が返した値（区切りの内側の文字列 → `[{"name", "arguments"}]`）

分かったこと:
- ツール呼び出しは `<|tool_call>call:get_weather{city:<|"|>東京<|"|>}<tool_call|>` の形で本文に出てくる
- mlx-vlm の `GenerationResult.text` は空白の区切りでしか出ない（日本語は最後に一度に届く）。トークンを mlx-lm の detokenizer に通すと 1 トークンずつ流れる（記録はその後のもの）
