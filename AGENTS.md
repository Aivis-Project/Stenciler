# AGENTS.md

## 対応環境と配布方針

以下は実装と配布の目標仕様であり、各 OS での動作検証が完了していることを示すものではない。

- 対応環境は Windows / macOS arm64 / Linux とする。GPU は任意とし、すべての対応 OS で CPU だけでもサーバーの機能を利用できることを必須とする
- リポジトリは公開予定とする。PyPI で配布するかは未決定であり、Python やコマンド操作を知らない利用者がデスクトップから起動できる配布を優先して検討する。公開するコードと文書には、非公開の研究資料やデータ、利用元プロジェクトの固有情報を含めない
- ビルド済みのフロントエンドを wheel に含め、リポジトリのチェックアウトやカレントディレクトリに依存せず、`stenciler` コマンドで起動できる構成にする。このコマンドはランチャーからも利用する起動口であり、一般利用者へ Python や uv の手動操作を求める前提にはしない
- ユーザーの編集状態はフロントエンドで保持し、サーバーは音声処理など必要な処理を受け持つ。モデルのダウンロード先にはユーザー単位のキャッシュを使い、パッケージのインストール先への書き込みを前提にしない
- Windows と macOS では、Python や Git の事前導入を利用者へ求めず、タスクトレイやメニューバーから WebUI を開いて終了できるランチャーを用意する方針とする。Linux とリモート利用ではコマンド起動を維持する
- WebUI によるリモート利用を維持し、Electron 化や常時稼働を前提とする OS サービス化は行わない。デスクトップ用ランチャーはサーバーの起動と終了を担当し、音声処理の実装は Python 側で共有する
- アプリケーションの終了操作で、自分が起動したサーバーと処理用の子プロセスを終了する。ブラウザのタブを閉じることは、リモート利用や複数タブがあるためサーバー終了の条件にしない
- 配布に含める音声処理の依存は実際の利用箇所から決める。TorchCodec や FFmpeg の要否は推論ライブラリ内部の呼び出しまで確認し、CPU での動作と各 OS の配布物で検証する

## プロジェクト固有の重要な注意事項

このセクションは最も重要なので、作業開始前に必ず確認すること。

- フロントエンドの開発サーバー起動コマンドは `stenciler-client/` 以下に移動した上で `yarn dev`
  - 作業時はすでにサーバーが起動されている可能性がある。サーバーのポート番号は `http://localhost:10400`
  - フロントエンドを変更した時は、必ず実装した画面が動作しているか確認すること
- バックエンド (FastAPI) の開発サーバー起動コマンドは `uv run task dev`
  - 作業時はすでにサーバーが起動されている可能性がある。サーバーのポート番号は `http://localhost:10401`
- yarn は `stenciler-client/` 以下に移動した状態で実行すること。ルートディレクトリには Node.js 関連のパッケージ管理ファイルは配置していない
- バックエンドでは uv を使っているので、python コマンドは必ず全て `uv run` 経由で実行する。python を直接実行すると `.venv/` 以下のライブラリがインストールされていないために失敗する
- `stenciler-client/` と `stenciler/` の変更は、内容が同じレビュー対応でも絶対に同じコミットに入れない
  - コミット履歴から影響範囲を即座に判断できるように、Client 変更は `[Client]`、Server 変更は `[Server]` のコミットへ必ず分割する
  - `AGENTS.md` などルート直下の運用ルール変更は、Client / Server の実装変更と混ぜず `[AGENTS.md]` `[.gitignore]` などの独立したコミットにする
- フロントエンド (Remix) は **CSR のみ** で動作する。SSR は使わない (ローカル用途で SEO・OGP が不要なため)
- フロントエンドは Chromium 系ブラウザ (Chrome / Edge 等) のみサポートする。Firefox / Safari / モバイル環境は UA 判定で明示的に弾く
  - File System Access API・Web Audio API の FLAC デコードなど Chromium 限定 API を多用するため
- Button など HeroUI にクリックを設定する際は非推奨の `onClick` ではなく `onPress` を使い、キーボードユーザーに配慮する
- プロジェクトでユーザーに提示する文言は UX ライティングの観点で自然な日本語とし、内部実装の用語をそのまま提示しないこと
- API ルーターを追加・変更したら、必ず `yarn openapi:generate` でフロントの OpenAPI クライアントを再生成すること
  - `stenciler-client/app/openapi/` 配下は自動生成物なので、**手書きでの編集は禁止**
- バックエンド (`stenciler/`) のコードは将来ライブラリとして使えるようにするため、CLI 起動 (`__main__.py`) に密結合しないこと
  - ルーター・ユーティリティ・ロジックは pure な Python 関数として書き、FastAPI 固有のオブジェクト (Request / Response) に依存しすぎないこと
- **複雑なアルゴリズム・ロジックをルーター (`routers/`) に直接実装しないこと**。ルーターの責務は HTTP 境界 (multipart のパース・バリデーション・レスポンス構築) に限定し、信号処理や判定ロジックは専用モジュール (例: 話者クラスタリングは `stenciler/utils/clustering.py`) へ切り出す。純粋関数群は `staticmethod` / `classmethod` を持つクラスへ集約する
- **このリポジトリは将来公開予定である**。コード・コメント・コミットメッセージ・テスト・UI の例示に、非公開のリポジトリや文書への参照と、内部の作業経緯を指す語を書かないこと。設計判断の理由は、このリポジトリだけを読む外部開発者に通じる形で自足させて書く
- **日本語のコメント・Docstring で、行長を理由にした文中の機械的な折り返しをしないこと**。改行してよいのは文の切れ目・意味の単位だけで、単語や文の途中で行長のために折り返さない。1文はなるべく1行に書き、文の切れ目で改行すると行が多少長くなる場合も、行長の数値より文章のまとまりとしての視覚的な美しさを優先する (ruff の行長検査 E501 はこのリポジトリでは有効化しておらず、コメント行が line-length の目安を超えても lint は通る)
- **ログのファイル出力はしない**。Stenciler は永続的に起動するサーバではなく、作業中だけ立ち上げて使うため、標準エラー出力のみで十分
- DevTools MCP を使ってデバッグする際は、必ずスナップショットだけでなくスクショも撮って、視覚的に画面が崩れていないかを詳細に検証すること（アクセシビリティツリーだけで判断するとデザイン崩れを判定できないので絶対に許されない）

### 完全移植タスクにおける重要な注意事項

- **「完全移植」と指示された場合は、機能だけでなく UX の細部（フォーカス移動、キーボード操作、フィードバック）まで一対一で再現すること**
- 移植元のコードを詳細に読み、条件分岐の意図を理解した上で実装する
- 動作確認は実際に操作して、元のアプリケーションと同じ挙動になることを確認する
- 「移植できていない部分がある」と感じたら、移植元のコードを再度確認し、差異を特定して修正する

### フィードバックの提供（UX の根幹）

- **ユーザーのアクション後は必ず適切なフィードバックを提供する**
  - 成功時: スナックバー等で簡潔に通知 (ダイアログではなくスナックバーで統一)
  - エラー時: Axios interceptor に任せるが、必要に応じて追加のエラーハンドリング
- フィードバックメッセージは具体的かつ次のアクションにつながる内容にする
  - 良い例: 「プロジェクトを保存しました。Ctrl+S でいつでも上書き保存できます。」
  - 悪い例: 「完了しました。」（何が完了したのかわからない）
- **フィードバックがない実装は未完成と見なす。必ず実装後にフィードバックの有無をセルフチェックすること**

### 画面のチラつき・スクロール位置リセットの防止

- データの再取得時は、ローカル状態を先に更新してから非同期で再取得する (Optimistic UI)
- スクロール位置・タイムラインの再生位置が意図せずリセットされないように、再取得時は既存の DOM を維持する
- `isSaving` などのローディング状態を適切に管理し、UI のブロックを最小限にする
- 保存・削除後にリストが再描画されてチラつく場合は、状態管理のアプローチを見直す

### レスポンシブ対応・オーバーフロー処理

- ボタンやフォームがはみ出す可能性がある場合は、`flex-wrap` や `overflow-x-auto` を適切に使用する
- ただし Stenciler の DAW UI は基本的に**デスクトップ前提**であり、モバイル / タッチデバイスの最適化は対象外
- 横スクロール (タイムラインのズーム) は積極的に使う設計だが、ホイール操作・キーボード操作で快適に動かせるようにする

---

## プロジェクト概要

Stenciler は、音声ファイルに対して話者ごとの発話区間を DAW 風 UI でマスクアノテーションするための Web ツール。

- **フロントエンド** (`stenciler-client/`): TypeScript + Remix v2 (CSR のみ) + HeroUI + Tailwind CSS + SCSS + `@preact/signals-react`
- **バックエンド** (`stenciler/`): Python 3.13 + FastAPI + Uvicorn
- パッケージ管理はフロント (`stenciler-client/`) が yarn、バックエンドが uv

---

## ディレクトリ構成

### クライアント (`stenciler-client/`)

- `app/`: ソースコード
  - `routes/`: Remix v2 に基づくルーティングとページの実装
  - `components/`: React コンポーネント (.tsx) と、コンポーネントに基づく CSS Modules (.module.scss)
  - `stores/`: `@preact/signals-react` によるグローバルストア (コンポーネント横断で共有する状態のみ)
  - `hooks/`: React に基づく hook 群
  - `styles/global.scss`: グローバル SCSS の定義 / CSS カスタムプロパティ / フォント定義
  - `openapi/`: OpenAPI 定義に基づいて自動生成した API クライアント (Axios ベース、手書き禁止)
  - `constants.ts`: フロントエンド全体で用いられるグローバル定数
  - `root.tsx`: アプリケーションのエントリーポイント・初期化処理
  - `utils/`: フロントエンド全体で用いられるユーティリティメソッドとヘルパー群
- `package.json`: Node.js プロジェクト設定と依存関係 (yarn)
- `vite.config.ts`: Vite ビルド設定 (Remix + Babel + `@preact/signals-react-transform` + tsconfigPaths + プロキシ)
- `tailwind.config.ts`: Tailwind / HeroUI 設定
- `tsconfig.json`: TypeScript 設定
- `.eslintrc.cjs`: ESLint コードスタイル設定
- `.stylelintrc.json`: Stylelint コードスタイル設定
- `openapi-ts.config.ts`: `@hey-api/openapi-ts` の設定
- `dist/`: ビルド成果物 (Git 管理に含める。Python の依存だけで配信できるようにするため)

### サーバー (`stenciler/`)

普通の Python パッケージとして配置している (将来ライブラリとして使える設計にするため、`server/` ディレクトリで切らない)。

- `__init__.py`: パッケージマーカー (空)
- `__main__.py`: CLI エントリポイント (`python -m stenciler` で起動。typer + uvicorn)
- `app.py`: FastAPI アプリケーションやルーターの初期化・ライフサイクル管理
- `constants.py`: サーバー全体で用いられるグローバル定数 (`VERSION`, `JST`, `BASE_DIR`, `CLIENT_DIR`, `LOGGING_CONFIG` 等)
- `logging.py`: ロギング設定 (`from stenciler import logging` で使う)
- `routers/`: API ルートハンドラー (機能ごとにファイル分割)
- `utils/__init__.py`: ユーティリティ関数とヘルパー (アルファベット順、UpperCamelCase で実装)

---

## コーディング規約

### 全般

- コードをざっくり斜め読みした際の可読性を高めるため、日本語のコメントを多めに記述する
- コードを変更する際、既存のコメントは、変更によりコメント内容がコードの記述と合わなくなった場合を除き、コメント量に関わらずそのまま保持する
- ログメッセージに関しては文字化けを避けるため、必ず英語で記述する
- それ以外のコーディングスタイルは、原則変更箇所周辺のコードスタイルに合わせる
- 不要な薄いラッパーや別名関数は作らず、責務のあるコンポーネントだけを追加する
- コメントは冗長なくらいでちょうどよい。条件分岐・ループ・例外処理の直前にはその意図を書き、Python では `__init__()` で代入するインスタンス変数には「保持する情報」「参照されるメソッド」「前提条件」を必ずコメントとして記す。クラス Docstring には責務のみを記載し、引数説明は `__init__()` の Docstring に集約する
- **単独行の行コメント**では、日本語の文末に句点「。」を付けない (`#` / `##` / `//` のいずれも同様)。複数行に分ける場合は文の切れ目で改行し、単語の途中で改行しない
- **上記の対象外**: Python/TS の **Docstring** (Python の `"""` ブロック、TS の `/** */` ブロック)、ユーザー向け表示文言、**OpenAPI から自動生成したコード** (`stenciler-client/app/openapi/*.gen.ts`)。これらは本ルールの適用外とする

### Python コード

- コードの編集後は**必ず** `uv run task lint && uv run task format` を実行し、Ruff によるコードリンターと Pyright による型チェッカーを実行すること
  - **`uv run task lint` や `uv run task format` の実行に承認は一切不要。むしろ「リンターは実行していません」とか言うこと自体が論外。コード編集後は必ず実行しなさい**
- 文字列にはシングルクォートを用いる (Docstring を除く)
- Python 3.13 の機能を使う (3.12 以下での動作は考慮不要)
- ビルトイン型を使用した Type Hint で実装する (`from typing import List, Dict` などは避ける)
- Pydantic モデル定義では必ず Annotated 記法を使う。`= Field()` 型の定義は行わずに全て Annotated 記法で定義すること
- 変数・インスタンス変数は snake_case で命名する
- 関数・クラス名は UpperCamelCase で命名する (例: `class WaveformAnalyzer:`, `def GetClientIPAddress():`)
  - FastAPI で定義するエンドポイントの関数名も UpperCamelCase で命名する必要がある
  - FastAPI で定義するエンドポイント名は、文法的に比較的正しくなるようパス名や操作を並び替えた上で、「〇〇API」の形で命名すること
    - 例: POST `/api/preprocess` -> `PreprocessAPI`
    - 例: POST `/api/vad` -> `VADAPI`
    - 例: POST `/api/cluster` -> `ClusterAPI`
- クラスに生えたメソッド名は snake_case で命名する
- 複数行のコレクションには末尾カンマを含める
- `getattr()` で型チェッカーを黙らせるのは禁止。参照する属性は型ヒントやプロパティできちんと公開し、どうしても `getattr()` が必要な場合は「その属性が必ず存在する根拠」を詳細にコメントする
- すべての Docstring には Args / Returns を明記し、コメントは処理のまとまりごとに必ず加えて「なぜそうするのか」「何を意図した値なのか」を丁寧に説明する。コードを読まなくてもコメントから処理の流れを追えるようにする
- このプロジェクトでは必ずロギングモジュールとして `import logging` の代わりに `from stenciler import logging` を使うべき
- 例外が発生したことにより `HTTPException` を送出する場合、`raise HTTPException(...) from ex` のように、`from ex` で元となった例外の情報を含めて再送出するように実装すること
- `bool` 型の変数は視認性のため、`is_` / `has_` / `can_` / `should_` 等の接頭辞を付けて命名する
- `if success:` のような暗黙的真偽値比較ではなく、`if is_success is True:` や `if item is not None:` のように明示的に比較する
- 関数内インポートは循環インポート回避以外では行わない。トップレベルでインポートする

### React / TypeScript コード

- 文字列にはシングルクォートを用いる (JSX 構文上で属性を指定する場合のみ、HTML での慣例に合わせダブルクオートを用いる)
- TypeScript による型安全性を確保する。ただし明らかなケースでは過度な防御的型付けは避け、簡潔さを優先して適切な type assertion の使用を許容する
- コンポーネント属性は可能な限り1行に記述 (約100文字まで)
- 共通ユーティリティは `stenciler-client/app/utils/index.ts` の `Utils` クラスにメソッドとして集約し、定義は可能な限りアルファベット順に並べ、すべてのメソッドに丁寧な JSDoc を付与する
- **ボタンには必ず Iconify でアイコンを付与する。テキストのみのボタンは原則許容されない**
  - **当然、ダイアログ内のアクションボタンにも必ず Iconify でアイコンを付与すること**
  - **ダイアログを実装した後は、必ずアクションボタンにアイコンが付与されているか入念にセルフチェックすること**
- インポート文では、当該コンポーネントの CSS Modules (`.module.scss`) のみ相対パス (`./`) でインポートし、それ以外のプロジェクト内モジュールはすべて `~/` エイリアスを使用してインポートすること
  - 良い例: `import styles from './MyComponent.module.scss';` + `import { MyOther } from '~/components/path/MyOther';`
  - 悪い例: `import { MyOther } from './MyOther';` (SCSS 以外を相対パスでインポートしている)
- **特別な理由があったり、`new Date().getTime()` のように即座に Date オブジェクトから値に変換する場合を除き、日付時刻関連の計算には必ず day.js を使用しなければならない**。Date API は複雑でバグりやすいため
- `bool` 型の変数は `is*` / `has*` / `can*` / `should*` 等の接頭辞を付けて命名する

### CSS / SCSS スタイリング

- このプロジェクトで使用している配色 (CSS 変数) などは `stenciler-client/app/styles/global.scss` に定義しているので、それを参照すること
- 新規に UI を実装する際は、すでに実装されている他のコンポーネントやページの大まかなデザインの方向性を踏襲すること
- 初期にデザインを細かく調整したいコンポーネントは CSS Modules + SCSS で実装する
- CSS Modules で記述するクラスの命名には BEM を採用する
- BEM のブロック名・エレメント名・モディファイア名はすべてケバブケース (ハイフン区切り) で命名すること。キャメルケースは使用しない
  - 良い例: `.timeline-track`, `.track-header__solo-button`, `.region--selected`
  - 悪い例: `.timelineTrack`, `.trackHeader__soloButton` (キャメルケースは不可)
  - TSX での参照時はブラケット記法を使用する: `styles['timeline-track__waveform']`
- 新規に実装するページでは、CSS Modules + SCSS は必要がない限りは使わず、TailwindCSS のユーティリティクラスを使用すること
- TailwindCSS ベースで実装するページにおいても、なるべくこのプロジェクトで使用している配色の CSS 変数に対応するユーティリティクラスを活用すること (`tailwind.config.ts` の `extend` に定義されている)
- TailwindCSS や SCSS で要素間の上下マージンを設定する際は、可能な限り `margin-top` や `mt-*` レイアウトを組むように心がけるべき。`margin-bottom` や `mb-*` は避ける

### 状態管理 (`@preact/signals-react`): React でありながら Vue のような書き味

**Stenciler では `@preact/signals-react` を全面的に採用する**。React の `useState` / `useEffect` / `useMemo` は必要最小限にとどめ、基本は signals の `signal` / `computed` / `effect` を使用する。
これにより React の再レンダリングや useEffect の依存配列に関する複雑さを回避できる。

**重要: signals は『グローバルストア専用』ではない**。Stenciler はページ遷移が固定なのでストアだけで完結させることも一応可能だが、そうは作らない。**コンポーネント内のローカル状態管理にも signals を全面的に使う**。狙いは「React でありながら Vue のような書き味」で書くこと。

**基本パターン (Vue 3 との対応):**

```typescript
import { signal, computed, effect } from '@preact/signals-react';

// 状態定義 (Vue の ref に相当)
const count = signal(0);

// 派生状態 (Vue の computed に相当)
const doubled = computed(() => count.value * 2);

// 副作用 (Vue の watchEffect に相当)
effect(() => {
    console.log('Count changed:', count.value);
});

// 状態更新 (.value で読み書き)
count.value = 10;
```

**コンポーネント内ローカル signal の例:**

```typescript
function MyComponent() {
    // useState の代わりに signal を使う
    // signals-react-transform の Babel プラグインが入っているので、
    // コンポーネント内で signal を直接参照しても自動的に最適化される
    const isExpanded = signal(false);
    const items = signal<string[]>([]);
    const filteredCount = computed(() => items.value.filter(x => x.length > 0).length);

    // useEffect の代わりに effect を使う
    effect(() => {
        if (filteredCount.value > 10) {
            console.log('Many items');
        }
    });

    return (
        <div>
            <button onClick={() => { isExpanded.value = !isExpanded.value }}>Toggle</button>
            {isExpanded.value && <ItemList items={items} />}
        </div>
    );
}
```

**命名規約:**

- signal は camelCase で命名 (例: `isLoading`, `selectedItem`, `userList`)
- bool の signal は `is*` / `has*` / `can*` / `should*` を付ける
- computed は派生元がわかる名前 (例: `filteredUsers`, `totalPrice`)
- グローバルストアファイルは `stenciler-client/app/stores/` 配下に配置
- コンポーネントローカルな signal はコンポーネントファイル内に直接書く (ストアに分けない)

**ベストプラクティス:**

- `.value` で読み書き両方可能 (Vue の `ref` と同じ)
- 派生状態は必ず `computed()` で定義 (自動的に依存関係を追跡)
- 副作用は `effect()` 内で実行 (`useEffect` の依存配列が不要)
- API 呼び出しは通常の async 関数として定義し、signal を更新
- コンポーネント内で signal を直接参照可能 (JSX 内で `.value` を使用)
- `useState` を使ってよいのは、React の ref / DOM ハンドルを保持したい場合など、signals では表現しにくい場面のみ
- グローバルストアに置くのは「コンポーネント横断で共有する状態のみ」(Stenciler では話者定義・選択範囲・再生位置・ソロ状態・VAD 結果・ffmpeg ロード状態など)

### エラーハンドリングの設計思想

- **`root.tsx` の Axios interceptor にエラー処理を完全に集約**
- 各コンポーネントではエラーの詳細処理を行わない (重複したエラー処理は避ける)
- バックエンドの `HTTPException` の `detail` メッセージをそのまま表示する設計
- エラーメッセージをフロントエンドでハードコードしない (拡張性を重視)
- コンポーネント内では try-catch でコンソールログのみ出力し、エラー表示は Axios interceptor に委ねる
- `@hey-api/openapi-ts` の生成クライアントは `throwOnError: true` 設定なので、API エラーは例外として上位に投げられる

---

## 品質チェック必須コマンド

コード変更時は、以下のコマンドを実行して、エラーがないことを確認する。
もしエラーが発生していたら、エラーの内容を読み、コードを修正してから再度実行すること。

### クライアント (`stenciler-client/`)

```bash
yarn lint       # ESLint + Stylelint (自動修正)
yarn typecheck  # TypeScript 型チェック
```

### サーバー (`stenciler/`)

```bash
uv run task lint     # Ruff lint + Pyright (自動修正)
uv run task format   # Ruff format
uv run task typecheck # Pyright のみ
```

---

## 開発ノート

### ロギング

API ルートでは、例外を除き基本必ず `raise HTTPException` する前に、同じようなエラーメッセージを「英語で」ロギングする必要がある。
この時、ユーザーの入力値や操作由来のエラー (システムにとって避けられないエラー) は `logging.warning()`、システム自体の予期せぬエラーは `logging.error()` を使用する。

Stenciler ではログのファイル出力は行わない (永続的に起動するサーバではないため)。標準エラー出力のみ。
将来必要になれば `constants.py` の `LOGGING_CONFIG` にファイルハンドラを追加する。

### OpenAPI クライアント再生成

API ルーターを追加・変更したら、必ずフロントの OpenAPI クライアントを再生成すること:

```bash
# バックエンドの開発サーバーを起動した状態で
cd stenciler-client
yarn openapi:generate
```

生成された `stenciler-client/app/openapi/*.gen.ts` は手書きでの編集禁止。
TypeScript の型エラーが出ていたら、バックエンドの API 定義側を修正してから再生成すること。

### サーバー起動時の挙動

- `uv run task serve` で本番起動 (port 10401)
- `uv run task dev` で自動リロード起動 (port 10401)
- フロントエンドは `cd stenciler-client && yarn dev` で別途起動 (port 10400)
- フロントエンドの `/api/*` は Vite の dev proxy 経由でバックエンド (10401) に転送される
- ビルド済みフロントエンド (`stenciler-client/dist/`) はバックエンドが配信できる構成にする
