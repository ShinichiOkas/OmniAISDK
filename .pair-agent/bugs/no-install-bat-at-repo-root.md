# リポジトリの根に install.bat が無い

- 見た日: 2026-12-08
- 見た役: json-to-sdk（Mnemo から JSON の取り出しの直しで来た）
- 見たこと:
  - 根に `install.bat` も venv も無かった。全プロジェクトの決まり（clone と pull の後は install.bat だけで環境が整う）を満たしていない。
  - 今回は `py -3.12 -m venv .venv` → `.venv/Scripts/python.exe -m pip install -e ".[dev]"` を手で撃った（`.venv` は .gitignore 済み）。
  - extras 無しの `.[dev]` では、`pytest -m "not live"` が 9 件赤・1 件収集エラー（fastembed・mcp・web の依存が無い）。CI は extras を入れて回している。
