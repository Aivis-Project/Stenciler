from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from fireredvad import FireRedVad, FireRedVadConfig
from huggingface_hub import snapshot_download
from numpy.typing import NDArray

from stenciler import logging
from stenciler.schemas import VADSegment
from stenciler.utils.audio_io import AudioIO


class VoiceActivityDetection:
    """
    FireRedVAD による発話区間検出を担う。
    """

    @staticmethod
    def detect_segments(audio: NDArray[np.float32], sample_rate: int) -> list[VADSegment]:
        """
        FireRedVAD で発話区間を検出する。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): 入力サンプリング周波数

        Returns:
            list[VADSegment]: 発話区間一覧
        """

        decision_audio = AudioIO.resample_for_model(audio, sample_rate)

        # FireRedVAD の研究実装に合わせ、16kHz float32 を int16 PCM 相当に変換して渡す
        int16_audio = np.clip(decision_audio, -1.0, 1.0)
        int16_audio = (int16_audio * 32767.0).astype(np.int16)

        vad = VoiceActivityDetection._create_firered_vad()
        result, _probs = vad.detect(int16_audio)
        payload = cast(dict[str, Any], result)
        timestamps = cast(list[tuple[float, float]], payload['timestamps'])

        segments = [
            VADSegment(
                start_sec=float(start_sec),
                end_sec=float(end_sec),
                confidence=1.0,
            )
            for start_sec, end_sec in timestamps
            if float(end_sec) > float(start_sec)
        ]
        logging.info(f'VAD completed. backend: fireredvad, segments: {len(segments)}')
        return segments

    @staticmethod
    @lru_cache(maxsize=1)
    def _resolve_firered_vad_model_dir() -> Path:
        """
        Hugging Face から FireRedVAD の VAD 重みディレクトリを取得する。

        Returns:
            Path: `cmvn.ark` と `model.pth.tar` を含む VAD ディレクトリ

        Raises:
            FileNotFoundError: 必要な重みファイルが見つからない場合
        """

        # FireRedVAD の PyPI パッケージは推論コードのみなので、公式 HF リポジトリから重みを取得する
        ## 失敗時に別の VAD へ切り替えるとアノテーション基準が変わるため、取得エラーはそのまま API エラーにする
        snapshot_path = Path(
            snapshot_download(
                repo_id='FireRedTeam/FireRedVAD',
                allow_patterns=['VAD/*', 'config.yaml', 'README.md'],
            )
        )
        model_dir = snapshot_path / 'VAD'

        # `from_pretrained()` が必要とするファイルを明示確認し、欠損時は原因を隠さず落とす
        if (model_dir / 'cmvn.ark').exists() is False or (model_dir / 'model.pth.tar').exists() is False:
            raise FileNotFoundError(f'FireRedVAD model files were not found. model_dir: {model_dir}')

        return model_dir

    @staticmethod
    @lru_cache(maxsize=1)
    def _create_firered_vad() -> FireRedVad:
        """
        FireRedVAD の推論器を初期化する。

        Returns:
            FireRedVad: 初期化済みの FireRedVAD 推論器
        """

        model_dir = VoiceActivityDetection._resolve_firered_vad_model_dir()

        # GPU が利用可能な環境では FireRedVAD の公式実装にそのまま任せる
        ## CPU 環境でも同じモデルを使い、軽量な代替 VAD へ切り替えない
        config = FireRedVadConfig(
            use_gpu=torch.cuda.is_available(),
            speech_threshold=0.4,
            min_speech_frame=12,
            min_silence_frame=10,
            merge_silence_frame=0,
        )
        return FireRedVad.from_pretrained(str(model_dir), config)
