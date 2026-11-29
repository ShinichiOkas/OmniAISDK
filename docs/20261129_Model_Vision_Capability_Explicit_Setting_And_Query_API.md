# モデル別 Vision 能力の明示設定と共通取得 API が無い（ray からの要求）

## 状態

未着手（起票 2026-11-29）。対象は main `57324b3`（`feat(mlx_lm): ツール呼び出し・構造化出力・画像入力（mlx-vlm）に対応`）。コードは変えていない。起票だけ。

元の票（ray 側・下書き）: `S:\work\develop\ray\bugs\resolved\20261126_OmniAISDK_Model_Vision_Capability_API_Draft.md`

## 症状（ray から見た要求）

利用側（ray）は「選んだモデルが画像を受けるか」を知って、画像を送るか・文で代替するかを決めたい。しかし SDK には、モデル別の Vision 能力を**明示設定する口**（settings／config.toml）と、アダプターから**共通 API で取得する口**が無い。利用側が「不明」を「非対応」として扱うと、画像を運べる OpenAI 互換経路でも送信を抑止してしまう。

画像送信そのものの不足ではない。OpenAI 互換 codec には `MediaPart` を画像リクエストへ変換する実装がある。Mnemo は経路の `accepts_images=True` を独自に明示し、ray も同じ方針に変えたので、本件は ray で画像を送るための必須改修ではない。

## 確認した事実（main `57324b3` の `src/omni_ai/` で読み直した行）

ray の票はインストール済み `.venv/Lib/site-packages/omni_ai`（ray の固定 SHA `e2db69d2824b31df57cb2d1135c1c3aa2581b48d`）で確かめたもの。ここでは SDK のソースで行を読み直した。

- `src/omni_ai/_model_info.py:29–39` に `ModelInfo.supports_vision: bool | None = None` が在り、生成時に明示値を渡せる。Vision の解析は Ollama `/api/show` の `capabilities` から（同 `:133–140`）と OpenRouter の `architecture.input_modalities` から（同 `:189–200`）。
- `src/omni_ai/model_info.py:8–22` が公開の解析 API `parse_ollama_show`・`parse_ollama_tags`・`parse_openrouter_models` を再輸出している。情報型と解析 API は在る。
- `src/omni_ai/settings.py:170–172` の `ChatSection` は `providers`（フォールバック順）と `models`（プロバイダー名 → モデル）だけで、モデル別の Vision 能力の明示設定は無い。`supports_image`（同 `:129–131`）は**画像生成**プロバイダーの判定（`IMAGE_PROVIDERS` に載っているか）で、Vision 入力の能力ではない。
- `src/omni_ai/capabilities.py:82` の `ChatCapability` は `generate`・`agenerate`・`stream`・`astream` だけで、モデル情報を返す口は無い。
- `src/omni_ai/providers/openai_compatible/__init__.py:46–100` の `OpenAICompatibleChatAdapter` の `__init__` 引数は `default_model`・`base_url`・`api_key`・`response_format`・`stream_usage`・`extra_headers`・`retry`・`timeout`・`http_client`・`async_http_client` で、Vision の明示設定も `model_info`／`list_models` のような取得 API も無い。
- 補足（ray の票には無い）: Ollama アダプターは `providers/ollama/__init__.py:95–112,126–171` で `/api/show` の `capabilities` をモデル別に引いて `codec.required_capabilities`（`providers/ollama/codec.py:131–144`・画像が在れば `"vision"`）と照合し、足りなければ `UnsupportedFeatureError` を投げる（`check_capabilities=True` のとき）。つまり**プロバイダー内部の事前検査**は在るが、利用側が送る前に問える共通 API ではなく、Ollama 以外（OpenAI 互換）には何も無い。mlx_lm は `providers/mlx_lm/__init__.py:165–177` でアダプター単位の `vision: bool` を持つが、これもモデル別の設定・取得ではない。

結論: 情報型（`ModelInfo.supports_vision`）と応答解析 API は在るが、「設定したモデル別 Vision 能力を共通 API で取得する経路」は無い。

## 提案（下書き・ray の票を基に）

1. **「経路が画像を運べる」と「選んだモデルが画像を受ける」を区別する。** 前者は codec（`MediaPart` 変換の有無）、後者はモデルの能力。
2. **明示設定の口**: `settings.py` の `ChatSection` に、モデル別の能力を書けるフィールドを足す下書き。例:
   ```toml
   [chat]
   providers = ["openai-compatible"]
   models = { openai-compatible = "bonsai-2-coder" }
   [chat.model_capabilities]
   "bonsai-2-coder" = { vision = false }
   "qwen2.5-vl" = { vision = true }
   ```
   接続先のメタデータで判定できない OpenAI 互換サービス（ellm-proxy・llama.cpp など）向け。OpenAI 互換というだけで全モデルを Vision 対応と断定しない。
3. **取得の口**: `ChatCapability`（または `BaseChatAdapter`）に `model_info(model: str | None = None) -> ModelInfo` の下書き。返す `supports_vision` は **三値**（`True`／`False`／`None`＝不明）を保つ。優先順は「明示設定 ＞ プロバイダーの照会（Ollama `/api/show`・OpenRouter `/models`）＞ `None`」。取得元（`"config"`・`"ollama_show"`・`"openrouter"`・`None`）を `ModelInfo` に添える（`raw` か新フィールド）。
4. Ollama の既存の `_capabilities` 辞書（`/api/show` の結果の記憶）は 3 の実装にそのまま使える。OpenAI 互換は照会手段が無いので、明示設定が無ければ `None` を返す。
5. 既定は変えない（明示設定が無く取得できなければ `None`）。利用側が `None` をどう扱うかは利用側の判断。

## 受入の目安

- config.toml にモデル別 `vision = false` を書くと、そのモデルの `model_info().supports_vision` が `False` になる（LLM なしのテスト）。
- 設定が無い OpenAI 互換では `None`。
- Ollama では `/api/show` の `capabilities` に `vision` が在れば `True`、無ければ `False`（`capabilities` を返さない古い Ollama は `None`）。
- 既存のテスト（`tests/`）は全部緑のまま。
