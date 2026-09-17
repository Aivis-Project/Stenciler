"""
公開 API が WebUI (FastAPI) を読み込まずに使えることを固定する。
他のプログラム (学習データの採掘など) からライブラリとして呼ぶ前提を、import の依存で守る。
"""

import subprocess
import sys

import pytest


@pytest.mark.parametrize('module_name', ['fastapi', 'stenciler.app', 'stenciler.routers'])
def test_public_api_does_not_import_server_modules(module_name: str) -> None:
    # 別プロセスで import して、テスト実行環境の import 状態に影響されないようにする
    script = (
        'import sys\n'
        'import stenciler\n'
        f"assert {module_name!r} not in sys.modules, '{module_name} が公開 API の import で読み込まれている'\n"
        'print(sorted(stenciler.__all__))\n'
    )
    completed = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
    assert 'SpeakerAssignment' in completed.stdout
