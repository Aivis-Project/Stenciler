import typer
import uvicorn
from uvicorn.supervisors.watchfilesreload import WatchFilesReload

from stenciler import logging
from stenciler.constants import (
    BASE_DIR,
    LOGGING_CONFIG,
    VERSION,
)


cli = typer.Typer()


def version(value: bool):
    if value is True:
        typer.echo(f'Stenciler version {VERSION}')
        raise typer.Exit()


@cli.command(help='Stenciler: Stenciler API Server')
def main(
    port: int = typer.Option(10401, '--port', help='Server port number.'),
    reload: bool = typer.Option(False, '--reload', help='Start Uvicorn in auto-reload mode.'),
    version: bool = typer.Option(None, '--version', callback=version, is_eager=True, help='Show version information.'),
):
    # バージョン情報をログに出力
    logging.info(f'Stenciler version {VERSION}')

    # Uvicorn の設定
    server_config = uvicorn.Config(
        # 起動するアプリケーション
        app='stenciler.app:app',
        # リッスンするアドレス
        host='0.0.0.0',
        # リッスンするポート番号
        port=port,
        # 自動リロードモードモードで起動するか
        reload=reload,
        # リロードするフォルダ
        reload_dirs=str(BASE_DIR / 'stenciler') if reload else None,
        # ロギングの設定
        log_config=LOGGING_CONFIG,
        # インターフェイスとして ASGI3 を選択
        interface='asgi3',
        # HTTP プロトコルの実装として httptools を選択
        http='httptools',
        # 利用可能な環境では uvloop を使い、Windows では asyncio を使う
        loop='auto',
        # ストリーミング配信中にサーバーシャットダウンを要求された際、強制的に接続を切断するまでの秒数
        timeout_graceful_shutdown=1,
    )

    # Uvicorn のサーバーインスタンスを初期化
    server = uvicorn.Server(server_config)

    try:
        # Uvicorn を起動
        ## 自動リロードモードと通常時で呼び方が異なる
        ## ここで終了までブロッキングされる（非同期 I/O のエントリーポイント）
        ## ref: https://github.com/encode/uvicorn/blob/0.18.2/uvicorn/main.py#L568-L575
        if server_config.should_reload:
            # 自動リロードモード
            sock = server_config.bind_socket()
            WatchFilesReload(server_config, target=server.run, sockets=[sock]).run()
        else:
            # 通常時
            server.run()
    except KeyboardInterrupt:
        logging.info('Server shutdown requested by user.')


if __name__ == '__main__':
    cli()
