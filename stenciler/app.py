import mimetypes
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from stenciler.constants import CLIENT_DIR, VERSION
from stenciler.routers import audio


@asynccontextmanager
async def Lifespan(app: FastAPI):
    """
    FastAPI アプリケーションのライフサイクル管理。
    アプリケーション起動時にスケジューラーを初期化し、終了時にクリーンアップを行う。
    """

    # TODO: 事前初期化が必要な処理があればここに書く

    # FastAPI アプリケーションを実行
    yield

    # TODO: クリーンアップが必要な処理があればここに書く


# FastAPI を初期化
app = FastAPI(
    lifespan=Lifespan,
    title='Stenciler',
    description='Stenciler API Server',
    version=VERSION,
    # Redoc と Swagger UI は独自のルートで提供する
    openapi_url='/api/openapi.json',
    docs_url=None,
    redoc_url=None,
    # OpenAPI クライアント自動生成時の ID をルート名にして綺麗にする
    # ref: https://fastapi.tiangolo.com/advanced/generate-clients/#custom-generate-unique-id-function
    generate_unique_id_function=lambda route: route.name,
)

# ルーターを登録
app.include_router(audio.router)

# 拡張子と MIME タイプの対照表を上書きする
## StaticFiles の内部動作は mimetypes.guess_type() の挙動に応じて変化する
## 一部 Windows 環境では mimetypes.guess_type() が正しく機能しないため、明示的に指定しておく
for suffix, mime_type in [
    ('.css', 'text/css'),
    ('.html', 'text/html'),
    ('.ico', 'image/x-icon'),
    ('.js', 'application/javascript'),
    ('.json', 'application/json'),
    ('.map', 'application/json'),
]:
    guess = mimetypes.guess_type(f'foo{suffix}')[0]
    if guess != mime_type:
        mimetypes.add_type(mime_type, suffix)


# Swagger UI のスタイリング上書き用 CSS
SWAGGER_UI_OVERRIDE_CSS = """
ul {
    padding-inline-start: 20px;
}
.swagger-ui .markdown code, .swagger-ui .renderedMarkdown code {
    padding: 2.5px 5px;
    color: rgb(229, 57, 53);
    background: rgba(38, 50, 56, 0.05);
    font-family: Consolas, monaco, monospace;
    font-size: 1em;
}
.swagger-ui .markdown pre > code, .swagger-ui .renderedMarkdown pre > code {
    max-height: 250px;
    overflow-y: auto;
    padding: 20px;
    color: #ffffff;
    background: rgb(51, 51, 51);
    font-size: 12px;
    font-weight: 600;
}
.swagger-ui .opblock-description-wrapper, .swagger-ui .opblock-external-docs-wrapper, .swagger-ui .opblock-title_normal {
    font-size: 13.5px;
}
"""


# API ドキュメント (Swagger UI) を提供するルーティング
@app.get('/api/docs', include_in_schema=False)  # このルート自体はドキュメントに含めない
async def InternalSwaggerUIAPI():
    response = get_swagger_ui_html(
        openapi_url='/api/openapi.json',
        title='Stenciler - Swagger UI',
        # API レスポンスで返された音声データの再生に対応した Swagger UI フォークを利用する
        swagger_js_url='https://cdn.jsdelivr.net/gh/tsukumijima/swagger-ui@master/dist/swagger-ui-bundle.js',
        swagger_css_url='https://cdn.jsdelivr.net/gh/tsukumijima/swagger-ui@master/dist/swagger-ui.css',
        swagger_favicon_url='https://hub.aivis-project.com/favicon.svg',
    )
    # 一度レンダリングされた HTMLResponse から body を取得し、CSS を注入して自前で HTMLResponse を生成する
    response_body = bytes(response.body).decode('utf-8')
    return HTMLResponse(
        content=response_body.replace('</head>', f'<style>{SWAGGER_UI_OVERRIDE_CSS}</style></head>'),
    )


# API ドキュメント (Redoc) を提供するルーティング
@app.get('/api/redoc', include_in_schema=False)  # このルート自体はドキュメントに含めない
async def InternalRedocAPI():
    return get_redoc_html(
        openapi_url='/api/openapi.json',
        title='Stenciler - ReDoc',
        redoc_favicon_url='https://hub.aivis-project.com/favicon.svg',
    )


# Internal Server Error のハンドリング
@app.exception_handler(Exception)
async def ExceptionHandler(request: Request, exc: Exception):
    return JSONResponse(
        {'detail': f'Oops! {type(exc).__name__} did something. There goes a rainbow...'},
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


# ビルド済みフロントエンドの静的ファイルを配信する
## `/api` 以外は Remix の CSR ルートへ任せるため、最後に catch-all を登録する
assets_dir = CLIENT_DIR / 'assets'
if assets_dir.exists() is True:
    app.mount('/assets', StaticFiles(directory=assets_dir), name='assets')


@app.get('/{path:path}', include_in_schema=False)
async def ClientAppAPI(path: str):
    """
    ビルド済みフロントエンドを配信する。

    Args:
        path (str): リクエストされたパス

    Returns:
        FileResponse | JSONResponse: フロントエンド HTML または未ビルド時のエラー
    """

    index_path = CLIENT_DIR / 'index.html'

    # 未定義 API はフロントエンドへ流さず、API クライアントが扱いやすい JSON 404 を返す
    if path.startswith('api') is True:
        return JSONResponse(
            {'detail': 'API endpoint was not found.'},
            status_code=status.HTTP_404_NOT_FOUND,
        )

    # 本番配信時は Remix CSR の入口である index.html を返す
    if index_path.exists() is True:
        return FileResponse(index_path)

    return JSONResponse(
        {'detail': 'Client build was not found. Run yarn build in stenciler-client first.'},
        status_code=status.HTTP_404_NOT_FOUND,
    )
