"""
公開 API が WebUI (FastAPI) を読み込まずに使えることを固定する。
他のプログラム (学習データの採掘など) からライブラリとして呼ぶ前提を、import の依存で守る。
あわせて、import しただけでは呼び出し側のプロセス全体の PyTorch の設定 (TF32) を変えないことを固定する。
"""

import os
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


# 旧 API (allow_tf32・float32_matmul_precision) と新 API (fp32_precision) は混ぜて読み書きすると例外になるので、設定した側の API で読む
LEGACY_TF32_READ_EXPRESSION = (
    '(torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision())'
)
NEW_TF32_READ_EXPRESSION = '(torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision)'


def run_import_script(setup_statement: str, read_expression: str, environment: dict[str, str]) -> str:
    """
    まだ speechbrain を読み込んでいない別プロセスで、TF32 の設定をしてから公開 API を import し、設定が変わらないことを検査する。

    Args:
        setup_statement (str): import の前に TF32 の設定を行う文
        read_expression (str): TF32 の設定を読み出す式
        environment (dict[str, str]): 子プロセスの環境変数

    Returns:
        str: 子プロセスが標準出力へ書いた、import 後の SB_DISABLE_QUIRKS (未設定なら <unset>) と speechbrain が適用した調整
    """

    script = (
        'import os\n'
        'import torch\n'
        f'{setup_statement}\n'
        f'before = {read_expression}\n'
        'import stenciler\n'
        'import stenciler.speakers.voices\n'
        'import speechbrain.utils.quirks\n'
        f'after = {read_expression}\n'
        "assert after == before, f'TF32 の設定が変わった: {before} -> {after}'\n"
        "print(os.environ.get('SB_DISABLE_QUIRKS', '<unset>'))\n"
        'print(sorted(speechbrain.utils.quirks.applied_quirks))\n'
    )
    completed = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout


@pytest.mark.parametrize(
    ('setup_statement', 'read_expression'),
    [
        ('torch.backends.cuda.matmul.allow_tf32 = False', LEGACY_TF32_READ_EXPRESSION),
        (
            'torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = False',
            LEGACY_TF32_READ_EXPRESSION,
        ),
        ("torch.set_float32_matmul_precision('medium')", LEGACY_TF32_READ_EXPRESSION),
        (
            "torch.backends.cuda.matmul.fp32_precision = 'ieee'; torch.backends.cudnn.conv.fp32_precision = 'ieee'",
            NEW_TF32_READ_EXPRESSION,
        ),
        ("torch.backends.cuda.matmul.fp32_precision = 'tf32'", NEW_TF32_READ_EXPRESSION),
    ],
)
def test_public_api_import_keeps_tf32_settings(setup_statement: str, read_expression: str) -> None:
    # speechbrain は最初の import 時に TF32 を有効にするので、まだ speechbrain を読み込んでいない別プロセスで検証する
    # 呼び出し側の環境変数で speechbrain の調整を止めた状態では検証にならないので、SB_DISABLE_QUIRKS を外して起動する
    environment = {key: value for key, value in os.environ.items() if key != 'SB_DISABLE_QUIRKS'}

    stdout_lines = run_import_script(setup_statement, read_expression, environment).splitlines()

    # speechbrain の TF32 の調整は止まり、import の後は環境変数が未設定に戻る
    assert stdout_lines[0] == '<unset>'
    assert 'allow_tf32' not in stdout_lines[1]


def test_public_api_import_keeps_existing_disabled_quirks() -> None:
    # 呼び出し側が SB_DISABLE_QUIRKS で止めた調整は残したまま allow_tf32 も止め、import の後は呼び出し側の値に戻す
    environment = {**os.environ, 'SB_DISABLE_QUIRKS': 'disable_jit_profiling'}

    stdout_lines = run_import_script('pass', LEGACY_TF32_READ_EXPRESSION, environment).splitlines()

    assert stdout_lines[0] == 'disable_jit_profiling'
    assert stdout_lines[1] == '[]'


@pytest.mark.parametrize('initial_value', [None, 'disable_jit_profiling'])
def test_public_api_import_failure_restores_disabled_quirks(initial_value: str | None) -> None:
    # 話者埋め込みの依存の import が失敗しても、SB_DISABLE_QUIRKS は import の前の状態へ戻す
    # sys.modules に None を置くと、その名前の import は ImportError になる
    script = (
        'import os\n'
        'import sys\n'
        "sys.modules['anime_speaker_embedding'] = None\n"
        'try:\n'
        '    import stenciler\n'
        'except ImportError:\n'
        "    print(os.environ.get('SB_DISABLE_QUIRKS', '<unset>'))\n"
        'else:\n'
        "    raise AssertionError('依存の import が失敗していない')\n"
    )
    environment = {key: value for key, value in os.environ.items() if key != 'SB_DISABLE_QUIRKS'}
    if initial_value is not None:
        environment['SB_DISABLE_QUIRKS'] = initial_value
    completed = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == (initial_value if initial_value is not None else '<unset>')
