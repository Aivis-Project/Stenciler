from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


# バージョン
VERSION = '0.1.0'

# 日本標準時 (JST, UTC+9) の ZoneInfo
JST = ZoneInfo('Asia/Tokyo')

# ベースディレクトリ
BASE_DIR = Path(__file__).resolve().parent.parent

# クライアントの静的ファイルがあるディレクトリ
CLIENT_DIR = BASE_DIR / 'stenciler-client/dist'

# ロギング設定
## Uvicorn のもとの dictConfig を参考にして作成した
## ref: https://github.com/encode/uvicorn/blob/0.18.2/uvicorn/config.py#L95-L126
LOGGING_CONFIG: dict[str, Any] = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        # 通常ログ用のフォーマッター
        'default': {
            '()': 'uvicorn.logging.DefaultFormatter',
            'datefmt': '%Y/%m/%d %H:%M:%S',
            'format': '[%(asctime)s.%(msecs)03d] %(levelprefix)s %(message)s',
        },
        # デバッグログ用のフォーマッター
        'debug': {
            '()': 'uvicorn.logging.DefaultFormatter',
            'datefmt': '%Y/%m/%d %H:%M:%S',
            'format': '[%(asctime)s.%(msecs)03d] %(levelprefix)s %(pathname)s:%(lineno)s:\n'
            '                                %(message)s',
        },
    },
    'handlers': {
        ## 通常ログは標準エラー出力のみに出力する
        'default': {
            'formatter': 'default',
            'class': 'logging.StreamHandler',
            'stream': 'ext://sys.stderr',
        },
        ## デバッグログは標準エラー出力のみに出力する
        'debug': {
            'formatter': 'debug',
            'class': 'logging.StreamHandler',
            'stream': 'ext://sys.stderr',
        },
    },
    'loggers': {
        'uvicorn': {'level': 'INFO', 'handlers': ['default']},
        'uvicorn.debug': {
            'level': 'DEBUG',
            'handlers': ['debug'],
            'propagate': False,
        },
        'uvicorn.error': {'level': 'INFO'},
    },
}
