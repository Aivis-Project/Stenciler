from __future__ import annotations

from io import BytesIO

import librosa
import numpy as np
import soundfile as sf
from numpy.typing import NDArray


class AudioIO:
    """
    mono float32 音声の読み込み・リサンプリング・FLAC エンコードを担う。
    """

    # FireRedVAD と anime-speaker-embedding が前提とするサンプリングレート (Hz)
    # 推論系ユーティリティへ渡す前に、このレートへリサンプリングしておく必要がある
    MODEL_SAMPLE_RATE_HZ = 16000

    @staticmethod
    def read_mono_from_bytes(audio_bytes: bytes) -> tuple[NDArray[np.float32], int]:
        """
        バイト列から mono float32 音声を読み込む。

        Args:
            audio_bytes (bytes): 音声ファイルの生バイト列

        Returns:
            tuple[NDArray[np.float32], int]: mono 音声波形とサンプリング周波数

        Raises:
            ValueError: 空ファイル、または libsndfile がデコードできない入力
        """

        if len(audio_bytes) == 0:
            raise ValueError('音声ファイルが空です。')

        try:
            audio_data, sample_rate = sf.read(BytesIO(audio_bytes), dtype='float32', always_2d=True)
        except Exception as ex:
            raise ValueError(
                '音声ファイルを読み込めませんでした。FLAC / WAV / MP3 の音声ファイルを選択してください。',
            ) from ex

        # Stenciler は話者区間マスクが目的なので、複数チャンネル入力は平均して同じ時間軸へ落とす
        ## チャンネル別編集を許すとマスクの意味が曖昧になるため、サーバー API は常に mono を返す
        mono_audio = np.mean(audio_data, axis=1).astype(np.float32)
        return mono_audio, int(sample_rate)

    @staticmethod
    def resample_for_model(audio: NDArray[np.float32], sample_rate: int) -> NDArray[np.float32]:
        """
        推論モデル用に 16kHz mono float32 へ変換する。

        Args:
            audio (NDArray[np.float32]): 入力音声
            sample_rate (int): 入力サンプリング周波数

        Returns:
            NDArray[np.float32]: 16kHz 音声
        """

        if sample_rate == AudioIO.MODEL_SAMPLE_RATE_HZ:
            return audio.astype(np.float32)

        resampled_audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=AudioIO.MODEL_SAMPLE_RATE_HZ,
        )
        return resampled_audio.astype(np.float32)

    @staticmethod
    def encode_flac(audio: NDArray[np.float32], sample_rate: int) -> bytes:
        """
        mono float32 音声を 16bit FLAC の最大圧縮でエンコードする。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): サンプリング周波数

        Returns:
            bytes: FLAC バイト列
        """

        output = BytesIO()
        sf.write(output, audio, sample_rate, format='FLAC', subtype='PCM_16', compression_level=1.0)
        return output.getvalue()
