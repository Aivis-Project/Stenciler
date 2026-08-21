from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
from numpy.typing import NDArray

from stenciler.schemas import VADSegment


class AudioPreprocessing:
    """
    LUFS ノーマライズと、VAD 結果に基づく長い無音の短縮を担う。
    """

    TARGET_LOUDNESS_LUFS = -23.0
    # VAD で検出した無音 (発話と発話の間) が以下以上なら短縮対象にする
    ## 設計意図: 2.5秒以上の無音は冗長で、エディタ上で再生やシークを繰り返す際の作業負荷が高いため短縮する
    LONG_SILENCE_THRESHOLD_SECONDS = 2.5
    # 短縮後に残す無音の合計秒数 (中間から削り、左右にバランスして残す)
    ## 設計意図: 完全に0秒に詰めると話者交代の間が突然になり聞き取りづらいので2.0秒残す
    TRIMMED_SILENCE_SECONDS = 2.0

    @staticmethod
    def normalize_loudness(audio: NDArray[np.float32], sample_rate: int) -> NDArray[np.float32]:
        """
        pyln で LUFS ベースのラウドネスノーマライズを行う。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): サンプリング周波数

        Returns:
            NDArray[np.float32]: ノーマライズ済み音声

        Raises:
            ValueError: 入力がほぼ無音で LUFS が非有限値になる場合
        """

        meter = pyln.Meter(sample_rate)
        loudness = meter.integrated_loudness(audio)

        # 完全無音に近い入力は LUFS が非有限値になりうるため、前処理不能な入力として明示的に拒否する
        if np.isfinite(loudness) is False:
            raise ValueError('音声がほぼ無音のため処理できません。')

        normalized_audio = pyln.normalize.loudness(audio, loudness, AudioPreprocessing.TARGET_LOUDNESS_LUFS)
        return np.clip(normalized_audio, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def trim_long_silences(
        audio: NDArray[np.float32],
        sample_rate: int,
        segments: list[VADSegment],
    ) -> NDArray[np.float32]:
        """
        2.5秒以上の無音を2.0秒へ短縮する。中間からのみ削り、左右の余韻は必ず残す。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): サンプリング周波数
            segments (list[VADSegment]): FireRedVAD の発話区間

        Returns:
            NDArray[np.float32]: 長い無音を短縮した音声
        """

        # 発話区間がない場合は切り詰め基準がないため、ノーマライズだけ行った音声を返す
        if len(segments) == 0:
            return audio

        keep_ranges: list[tuple[float, float]] = []
        cursor_sec = 0.0
        duration_sec = len(audio) / sample_rate

        def append_gap(gap_start_sec: float, gap_end_sec: float) -> None:
            """
            VAD で検出された無音区間 (発話間ギャップ) を、ルールに従って keep_ranges に追加する。
            """

            gap_duration_sec = gap_end_sec - gap_start_sec
            # 閾値未満ならそのまま全部残す (短い間は文脈として重要)
            if gap_duration_sec < AudioPreprocessing.LONG_SILENCE_THRESHOLD_SECONDS:
                keep_ranges.append((gap_start_sec, gap_end_sec))
                return

            # 長い無音は「中間から」だけ削って2.0秒に縮める
            ## 設計意図: VAD で検出されきれてない余韻があるかもしれないので、
            ## 境界をバッサリ切って人工無音を挟むのは NG。中間から削れば左右の余韻が必ず温存される
            # 例: 10秒無音 → 中間から 8秒削る → 左 1.0秒 + 右 1.0秒 =2.0秒残る
            # 残したい合計は TRIMMED_SILENCE_SECONDS (2.0秒) なので、左右にそれぞれ 1.0秒ずつ残す
            keep_each_side_sec = AudioPreprocessing.TRIMMED_SILENCE_SECONDS / 2.0
            keep_ranges.append((gap_start_sec, gap_start_sec + keep_each_side_sec))
            keep_ranges.append((gap_end_sec - keep_each_side_sec, gap_end_sec))

        for segment in sorted(segments, key=lambda item: item.start_sec):
            # ひとつ前の発話末尾 (cursor) から今回の発話頭までを「無音区間」として扱う
            gap_start_sec = cursor_sec
            gap_end_sec = max(min(segment.start_sec, duration_sec), gap_start_sec)
            append_gap(gap_start_sec, gap_end_sec)

            # 発話本体は無条件にそのまま残す
            keep_ranges.append((max(segment.start_sec, 0.0), min(segment.end_sec, duration_sec)))
            cursor_sec = max(cursor_sec, segment.end_sec)

        # 最終発話以降の末尾余白も同じ規則で扱う
        if cursor_sec < duration_sec:
            append_gap(cursor_sec, duration_sec)

        chunks: list[NDArray[np.float32]] = []
        for start_sec, end_sec in keep_ranges:
            start_index = max(0, round(start_sec * sample_rate))
            end_index = min(len(audio), round(end_sec * sample_rate))
            if end_index > start_index:
                chunks.append(audio[start_index:end_index])

        if len(chunks) == 0:
            return audio

        return np.concatenate(chunks).astype(np.float32)
