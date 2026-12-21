# Typing Summary

気持ちよく打ちながら運指のボトルネックを発見し、ピンポイントで矯正し、改善を数値で確認するためのローカル実行タイピング練習・統計分析Webアプリです。
QWERTY配列はもちろん、カスタム配列（レイヤー・Shift・指担当の任意登録）にも対応しています。

打鍵ログはローカルの **SQLite（WALモード）** に保存され、必要に応じて **Malloy（DuckDB SQLite拡張経由）** での外部アドホック分析にも接続できます。

## 構成

- **ランタイム / サーバー**: Bun + TypeScript (`src/server/server.ts`, `bun:sqlite`)
- **フロントエンド**: フレームワーク非依存のバニラ HTML / CSS / TypeScript (`src/client/`)
  - セマンティックHTML + `<template>` による動的描画
  - CSS変数と `data-*` 属性セレクタのみで構成（`#id` セレクタ・`classList` 操作なし）
- **分析モデル**: `src/analytics/typing.malloy`（`@malloydata/malloy` + `@malloydata/db-duckdb` / `@duckdb/node-api` 経由で `data/typing.db` をリアルタイム集計）
- **設定・問題データ**: `config/app.yaml`, `config/romaji.yaml`, `config/physical-codes.yaml`, `config/calibration.yaml`, `config/layouts/custom-template.yaml`, `config/layouts/presets.yaml`, `config/problems.yaml`

## セットアップ

1. Bun をインストール（未導入の場合）

   ```sh
   curl -fsSL https://bun.sh/install | bash
   ```

1. 依存パッケージをインストール

   ```sh
   bun install
   ```

1. 開発サーバーを起動

   ```sh
   bun run dev
   ```

ブラウザで `http://localhost:3000` を開きます。初回起動時に `data/typing.db` が自動作成され、`config/problems.yaml` の問題セット（16セット・162文）が登録されます。

> `data/*.db*` は `.gitignore` 対象のため、個人の打鍵ログがリポジトリに混入することはありません。

## macOS アプリ（`.app`）ビルド

ローカル実行用の macOS `.app` バンドル（`dist/Typing Summary.app`）をビルドできます。開発時は `bun run dev` で動的ビルドを保ちつつ、`.app` ビルド時はクライアントの事前静的ビルド、`Contents/Frameworks/` への DuckDB ネイティブバイナリ（`duckdb.node` / `libduckdb.dylib`）同梱、`Contents/Resources/duckdb-extensions/` への SQLite 拡張同梱、および ad-hoc コード署名まで一括で行います。

```sh
bun run build:app
open "dist/Typing Summary.app"
```

- **打鍵データベース保存先**: `~/Library/Application Support/typing-summary/typing.db`
- **サーバーログ**: `~/Library/Logs/TypingSummary/server.log`
- **署名IDの指定**: デフォルトはローカル ad-hoc 署名（`-`）です。Developer ID 等で署名する場合は `CODESIGN_IDENTITY="..." bun run build:app` を指定してください。
- **リリースビルドのBunと最小macOS**: `bun build --compile` は実行中のBunランタイムのminosを実行ファイルに引き継ぐため、リリース用は公式配布のBun（`bun-darwin-aarch64.zip`・minos 13.0）を使用してください。Homebrew版などminosの高いBunでビルドした場合でも、`LSMinimumSystemVersion` は同梱バイナリ全Mach-Oの実測minos（最大値）から自動設定されるため、宣言と実態がズレません。

## デスクトップアプリ（Tauri）

外部ブラウザを開かず、アプリウィンドウ内の WebView（macOS では WKWebView）に表示するデスクトップ版です。Tauri シェル（`src-tauri/`）が Bun サーバーを sidecar として起動し、`http://127.0.0.1:3000` をウィンドウに表示します。すでにサーバーが稼働している場合はそれを採用し、ウィンドウを閉じると起動したサーバーを `/api/app/shutdown` でグレースフルに停止します。

- **開発時**: `bun run desktop` で Bun サーバー（ウォッチ付き）と Tauri ウィンドウを同時起動します
- **ビルド**: `bun run build:desktop` で `src-tauri/target/release/bundle/macos/Typing Summary.app` を生成します（sidecar・静的クライアント・DuckDB ネイティブ・SQLite 拡張の同梱と ad-hoc 署名まで一括）
- **打鍵データベース保存先**: `~/Library/Application Support/typing-summary/typing.db`（`.app` ビルドと共通）
- **Rust toolchain**: 未導入の場合は `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh` で導入してください

## 主な機能

- **リアルタイム・リズムストリップ＆登録配列キーボード**: 打鍵テンポ（IKI）をリアルタイムに可視化し、次打鍵ガイドや弱点キー表示、半角スペースの明示（`␣`）でテンポよく練習できます。
- **ローマ字入力＆日本語IME変換入力の両対応**:
  - ローマ字入力では `si`/`shi`/`ci`、`ti`/`chi`、`tu`/`tsu`、`hu`/`fu`、`sya`/`sha`、促音 `っ`（子音重ね / `xtu` / `ltu`）、`ん`（単体 `n` / `nn`）などの複数綴りを動的判定し、`kana_attempts` へ記録します。
  - IME変換入力ではバックスペースでの訂正を遡及的に対応キーのミスとして記録します。
- **運指ボトルネック分析＆ヒートマップ**: 単一キー（通常キーと `⇧Shift` 併用キーを分離集計）・ダイグラフ（2打鍵遷移）・同一指連続（SFB）・左右交互打鍵・レイヤー移動を統計集計します。
- **複数綴りの打鍵効率レコメンド (`src/server/recommend.ts`)**: 実測中央値とミス率ペナルティに加え、登録された配列の運指負荷を評価して推奨綴りと直前キー別の傾向を提示します。
- **弱点特訓ドリル**: ボトルネック単一キーと遅いかなを含む文を自動抽出してピンポイントで練習できます。
- **カスタム配列設定＆キャリブレーション**: QWERTYを前提とせず、各キーの `hand` / `finger` / `row` / `layer` / `needsShift` をプリセット読み込み・手動登録・キャリブレーション・YAML/JSONエクスポートで管理できます。
- **Malloy モデル連携**: `src/analytics/typing.malloy` に分析モデルを定義しており、DuckDB CLI 導入環境では `bun run malloy:check` や Malloy ツールから `data/typing.db` を直接参照できます。

## MCP サーバー連携（stdio）

外部 AI クライアント（Claude Desktop / Cursor / Orca 等）から、`READ_ONLY` DuckDB + Malloy ガードレール経由で打鍵ログを安全に分析できる MCP サーバー（`src/mcp/server.ts`）を提供しています。

```sh
bun run mcp
```

### クライアント設定例

```json
{
  "mcpServers": {
    "typing-summary": {
      "command": "bun",
      "args": ["run", "mcp"],
      "cwd": "/path/to/typing-summary",
      "env": {
        "TYPING_SUMMARY_DB_PATH": "/path/to/typing.db"
      }
    }
  }
}
```

> `TYPING_SUMMARY_DB_PATH` を省略した場合は、`data/typing.db`（アプリモードでは `~/Library/Application Support/typing-summary/typing.db`）を参照します。

- **公開ツール**: `list_views`, `get_model_schema`, `run_view`, `run_malloy_query`（事前コンパイル検証・危険構文遮断・行上限・タイムアウト・修正候補サジェスト付き）, `get_weakness_profile`
- **公開リソース**: `malloy://model/typing.malloy`

## ローカル分析エージェント（ダッシュボードチャット）

ダッシュボードの「ローカル分析エージェント」カードから、自然言語で打鍵ログを分析できます。Ollama（標準: `http://127.0.0.1:11434/v1`）または LM Studio（予備: `http://127.0.0.1:1234/v1`）等の OpenAI 互換ローカル LLM に接続し、View ルーティング →（必要に応じ）Ad-hoc Malloy 生成・自動修復 → 実測値のみを根拠とする回答合成の 3 段オーケストレーションで動作します。

- **プリセット質問チップ**（`config/app.yaml` の `agent.presetQuestions` で追加可能）と自由入力フォーム
- **根拠表示**: 回答カード内に実行した Malloy クエリ（折りたたみ）と実測データ表を表示
- **弱点ドリル連携**: 回答の実測行から提案キー／ビグラムを抽出し、ワンクリックで `POST /api/drill/custom` 経由の弱点特訓ドリルを起動
- **接続設定 UI**: プロバイダ・エンドポイント URL・モデル名をカード内で切替（`localStorage` に保存）。環境変数 `TYPING_SUMMARY_LLM_*` でも上書き可能

### 自然言語クエリ回帰評価スイート

`evals/questions.yaml` の 20 問について、期待 View 選択率・Malloy 実行成功率・実 DB 集計値との数値一致率・根拠性・レイテンシを自動採点する評価スイートです（`evals/scorer.ts`, `evals/run-eval.ts`）。プロンプトやローカル LLM モデルを切り替えた際の精度劣化を検知するために使用します。

```sh
# モック LLM で全 20 問を高速採点（CI・回帰確認用）
bun run eval:agent -- --mock

# 稼働中のローカル LLM で実測評価（モデル指定・レポート保存）
bun run eval:agent -- --model "minicpm5-15b-a2.5b:latest" --out /tmp/eval-report
```

- **主なオプション**: `--mock`（決定的モック）、`--limit N`（先頭 N 問のみ）、`--provider ollama|lmstudio|custom`、`--base-url URL`、`--model` / `--models`（カンマ区切りで複数モデル比較）、`--out DIR`（`eval-report.json` / `eval-report.md` を保存）
- 採点は決定的フィクスチャ DB（`evals/scorer.ts` の `seedEvalFixtureDatabase`）に対して行われ、個人の打鍵ログは使用しません

## ライセンス・サードパーティ表記

本プロジェクトは [MIT License](LICENSE) の下で公開されています。依存パッケージおよび利用ツール・配列プリセットのライセンス表記は [NOTICE](NOTICE) を参照してください。
