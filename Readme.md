# Stenciler

> [!NOTE]  
> Stenciler は Aivis Project の公式サポート対象の製品ではありません。

## Development

### Client

```bash
cd stenciler-client

# 依存関係をインストール
yarn install

# 開発サーバーを起動（自動リロード）
yarn dev
yarn lint       # リンター&フォーマッター実行（自動修正）
yarn typecheck  # 型チェック実行

# OpenAPI スキーマを生成
yarn openapi:generate

# ビルド
# Python 依存関係のみインストールすれば動くよう、ビルド成果物を Git 管理に含めている
yarn build
```

### Server

```bash
# 依存関係をインストール
uv venv
uv sync

# 開発サーバーを起動（自動リロード）
uv run task dev
uv run task lint    # リンター&型チェック実行（自動修正）
uv run task format  # フォーマッター実行

# 本番サーバーを起動
uv run task serve
```

## License

[MIT License](License.txt)
