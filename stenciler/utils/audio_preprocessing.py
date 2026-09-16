from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import signal as scipy_signal

from stenciler.schemas import AudioEventSegment


@dataclass(frozen=True)
class ContinuousSpeechRange:
    """
    1つのゲインへ揃える連続発話区間。
    """

    # 発話が含まれる範囲 (ラウドネスの測定に使う)
    speech_start_sec: float
    speech_end_sec: float
    # ゲインを適用する範囲 (前後の無音を隣の区間と中央で分けたもの)
    apply_start_sec: float
    apply_end_sec: float


class AudioToolsLoudness:
    """
    Irodori-TTS の AudioToolsLoudness (AudioTools 0.7.2) と同じ測定とゲインを、numpy で行う。

    正本は Irodori-TTS 側にあり、ここの係数・ゲート・ピーク処理はその実装を移植したもので、pyloudnorm の Meter ではない。
    """

    # 積分ラウドネスの下限 (LUFS)
    MIN_LOUDNESS = -70.0
    # LUFS 差を線形ゲインへ直す係数。10 ** (db / 20) と同じ
    GAIN_FACTOR = math.log(10.0) / 20.0

    @staticmethod
    def _filter_coefficients(
        gain_db: float,
        quality_factor: float,
        frequency: float,
        sample_rate: int,
        filter_type: str,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """
        AudioTools の K-weighting に使うバイカッド係数を返す。

        Args:
            gain_db (float): フィルタのゲイン (dB)
            quality_factor (float): フィルタの Q
            frequency (float): 中心周波数 (Hz)
            sample_rate (int): サンプリングレート
            filter_type (str): `high_shelf` または `high_pass`

        Returns:
            tuple[NDArray[np.float32], NDArray[np.float32]]: 分母係数と分子係数

        Raises:
            ValueError: 未対応のフィルタ種別
        """

        amplitude = 10.0 ** (gain_db / 40.0)
        angular_frequency = 2.0 * np.pi * (frequency / sample_rate)
        alpha = np.sin(angular_frequency) / (2.0 * quality_factor)
        cosine = np.cos(angular_frequency)

        if filter_type == 'high_shelf':
            square_root_amplitude = np.sqrt(amplitude)
            numerator = np.array(
                [
                    amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine + 2.0 * square_root_amplitude * alpha),
                    -2.0 * amplitude * ((amplitude - 1.0) + (amplitude + 1.0) * cosine),
                    amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine - 2.0 * square_root_amplitude * alpha),
                ],
                dtype=np.float64,
            )
            denominator = np.array(
                [
                    (amplitude + 1.0) - (amplitude - 1.0) * cosine + 2.0 * square_root_amplitude * alpha,
                    2.0 * ((amplitude - 1.0) - (amplitude + 1.0) * cosine),
                    (amplitude + 1.0) - (amplitude - 1.0) * cosine - 2.0 * square_root_amplitude * alpha,
                ],
                dtype=np.float64,
            )
        elif filter_type == 'high_pass':
            numerator = np.array(
                [
                    (1.0 + cosine) / 2.0,
                    -(1.0 + cosine),
                    (1.0 + cosine) / 2.0,
                ],
                dtype=np.float64,
            )
            denominator = np.array(
                [1.0 + alpha, -2.0 * cosine, 1.0 - alpha],
                dtype=np.float64,
            )
        else:
            raise ValueError(f'Unsupported AudioTools filter type: {filter_type}')

        numerator /= denominator[0]
        denominator /= denominator[0]
        return denominator.astype(np.float32), numerator.astype(np.float32)

    @classmethod
    def measure(cls, audio: NDArray[np.float32], sample_rate: int) -> float:
        """
        AudioTools 0.7.2 と同じゲート付き積分ラウドネスを測定する。

        Args:
            audio (NDArray[np.float32]): 1次元の mono 音声
            sample_rate (int): サンプリング周波数

        Returns:
            float: 積分ラウドネス (LUFS)。測定不能なら下限値

        Raises:
            ValueError: 1次元の mono 音声でない場合
        """

        if audio.ndim != 1:
            raise ValueError(f'AudioTools loudness expects a mono waveform, got {tuple(audio.shape)}')

        measured_audio = audio.astype(np.float32, copy=True)
        # AudioTools は 0.5 秒未満を末尾無音で埋めてから 400ms ゲートを掛ける
        minimum_samples = int(sample_rate * 0.5)
        if measured_audio.shape[-1] < minimum_samples:
            measured_audio = np.pad(measured_audio, (0, minimum_samples - measured_audio.shape[-1]))

        for gain_db, quality_factor, frequency, filter_type in (
            (4.0, 1.0 / np.sqrt(2.0), 1500.0, 'high_shelf'),
            (0.0, 0.5, 38.0, 'high_pass'),
        ):
            denominator, numerator = cls._filter_coefficients(
                gain_db=gain_db,
                quality_factor=quality_factor,
                frequency=frequency,
                sample_rate=sample_rate,
                filter_type=filter_type,
            )
            measured_audio = np.asarray(
                scipy_signal.lfilter(numerator, denominator, measured_audio),
                dtype=np.float32,
            )

        block_samples = int(0.4 * sample_rate)
        step_samples = int(block_samples * 0.25)
        frame_count = math.ceil((max(measured_audio.shape[0], block_samples) - block_samples) / step_samples) + 1
        target_samples = (frame_count - 1) * step_samples + block_samples
        padded_audio = np.pad(measured_audio, (0, target_samples - measured_audio.shape[0]))
        window_view = np.lib.stride_tricks.as_strided(
            padded_audio,
            shape=(frame_count, block_samples),
            strides=(padded_audio.strides[0] * step_samples, padded_audio.strides[0]),
        )
        energy = np.square(np.array(window_view, dtype=np.float32, copy=True)).sum(axis=1) / float(block_samples)

        block_loudness = -0.691 + 10.0 * np.log10(energy)
        absolute_mask = block_loudness > cls.MIN_LOUDNESS
        if bool(absolute_mask.any()) is False:
            return cls.MIN_LOUDNESS

        absolute_energy = np.where(absolute_mask, energy, 0.0)
        absolute_average = absolute_energy.sum() / absolute_mask.sum()
        relative_threshold = -0.691 + 10.0 * np.log10(absolute_average) - 10.0
        relative_mask = block_loudness > relative_threshold
        combined_mask = absolute_mask & relative_mask
        if bool(combined_mask.any()) is False:
            return cls.MIN_LOUDNESS

        gated_energy = np.where(combined_mask, energy, 0.0).sum() / combined_mask.sum()
        loudness = float(-0.691 + 10.0 * np.log10(gated_energy))
        if math.isfinite(loudness) is False:
            return cls.MIN_LOUDNESS
        return max(loudness, cls.MIN_LOUDNESS)


class AudioPreprocessing:
    """
    連続発話区間ごとのラウドネス正規化と、検出結果に基づく長い無音の短縮を担う。
    """

    # 目標ラウドネス (LUFS)
    ## Irodori-TTS の学習・推論が音声を揃える値と同じで、書き出したクリップをそのまま参照や学習に使ったときに音量感が合う
    TARGET_LOUDNESS_LUFS = -16.0
    # ラウドネスの下限値 (LUFS)
    ## 完全無音のように測定値が定義できない入力でも、-inf を後段へ流さずこの値として扱う
    LOUDNESS_FLOOR_LUFS = -70.0
    # 個別にゲインを掛ける対象とみなす最小ラウドネス (LUFS)
    ## これを下回る範囲は発話を含まないと判断し、ノイズだけの範囲が極端に増幅されるのを避ける
    MEASURABLE_LOUDNESS_LUFS = -60.0
    # 連続発話区間を区切る無音の長さ (秒)
    ## これ以上の無音があれば場面が変わったと見なし、ゲインを測り直す
    CONTINUOUS_SPEECH_MAX_GAP_SECONDS = 1.0
    # 検出された無音 (発話や音響イベントの間) が以下以上なら短縮対象にする
    ## 設計意図: 2.5秒以上の無音は冗長で、エディタ上で再生やシークを繰り返す際の作業負荷が高いため短縮する
    LONG_SILENCE_THRESHOLD_SECONDS = 2.5
    # 短縮後に残す無音の合計秒数 (中間から削り、左右にバランスして残す)
    ## 設計意図: 完全に0秒に詰めると話者交代の間が突然になり聞き取りづらいので2.0秒残す
    TRIMMED_SILENCE_SECONDS = 2.0

    @staticmethod
    def measure_loudness(audio: NDArray[np.float32], sample_rate: int) -> float:
        """
        ゲート付きの積分ラウドネスを測定する。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): サンプリング周波数

        Returns:
            float: 積分ラウドネス (LUFS)。測定値が定義できない場合は下限値を返す
        """

        return AudioToolsLoudness.measure(audio.astype(np.float32), sample_rate)

    @staticmethod
    def is_measurable_loudness(loudness: float) -> bool:
        """
        ゲインを掛ける根拠になるだけの内容があるラウドネスかを判定する。

        Args:
            loudness (float): 測定したラウドネス (LUFS)

        Returns:
            bool: 個別にゲインを掛けてよいなら True
        """

        return loudness >= AudioPreprocessing.MEASURABLE_LOUDNESS_LUFS

    @staticmethod
    def apply_target_loudness(audio: NDArray[np.float32], loudness: float) -> NDArray[np.float32]:
        """
        測定済みのラウドネスから、目標ラウドネスへ揃えるゲインを掛ける。

        ピークの調整はここでは行わない。区間ごとに異なるゲインを掛けた後、最後に一度だけ全体を縮めるためである。

        Args:
            audio (NDArray[np.float32]): mono 音声
            loudness (float): audio の測定済みラウドネス (LUFS)

        Returns:
            NDArray[np.float32]: ゲインを掛けた音声
        """

        gain = math.exp((AudioPreprocessing.TARGET_LOUDNESS_LUFS - loudness) * AudioToolsLoudness.GAIN_FACTOR)
        return (audio * gain).astype(np.float32)

    @staticmethod
    def normalize_loudness(audio: NDArray[np.float32], sample_rate: int) -> NDArray[np.float32]:
        """
        音声全体を目標ラウドネスへ揃える。

        発話検出器へ渡す波形を揃える用途で使う。測定できるだけの内容がない入力はそのまま返す。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): サンプリング周波数

        Returns:
            NDArray[np.float32]: 目標ラウドネスへ揃えた音声
        """

        loudness = AudioPreprocessing.measure_loudness(audio, sample_rate)
        if AudioPreprocessing.is_measurable_loudness(loudness) is False:
            return audio.astype(np.float32)
        return AudioPreprocessing._scale_peak(AudioPreprocessing.apply_target_loudness(audio, loudness))

    @staticmethod
    def normalize_continuous_speech(
        audio: NDArray[np.float32],
        sample_rate: int,
        segments: list[AudioEventSegment],
    ) -> NDArray[np.float32]:
        """
        連続発話区間ごとにラウドネスを測り直し、区間単位のゲインへ揃える。

        長尺音声全体に一律のゲインを掛けると、局所的に大きな声があるファイルで小さな発話が十分に持ち上がらない。
        区間の前後に残した無音は隣の区間と中央で分け合うので、ゲインの切り替わりは必ず最も静かな位置に来る。

        Args:
            audio (NDArray[np.float32]): mono 音声 (呼び出し側でファイル全体のゲインを掛けたもの)
            sample_rate (int): サンプリング周波数
            segments (list[AudioEventSegment]): 発話検出器が返した音響イベント区間

        Returns:
            NDArray[np.float32]: 区間ごとにラウドネスを揃えた音声
        """

        duration_sec = len(audio) / sample_rate
        speech_ranges = AudioPreprocessing.build_continuous_speech_ranges(segments, duration_sec)

        # 発話が1つも検出されなかった場合は、呼び出し側が掛けた全体のゲインをそのまま採用する
        if len(speech_ranges) == 0:
            return AudioPreprocessing._scale_peak(audio)

        normalized_audio = audio.astype(np.float32).copy()
        normalized_range_count = 0
        for speech_range in speech_ranges:
            speech_start_index = max(0, round(speech_range.speech_start_sec * sample_rate))
            speech_end_index = min(len(audio), round(speech_range.speech_end_sec * sample_rate))
            if speech_end_index <= speech_start_index:
                continue

            # ゲインは発話部分だけを測って決め、前後に残した余韻へも同じ倍率を掛ける
            loudness = AudioPreprocessing.measure_loudness(audio[speech_start_index:speech_end_index], sample_rate)
            if AudioPreprocessing.is_measurable_loudness(loudness) is False:
                continue

            apply_start_index = max(0, round(speech_range.apply_start_sec * sample_rate))
            apply_end_index = min(len(audio), round(speech_range.apply_end_sec * sample_rate))
            normalized_audio[apply_start_index:apply_end_index] = AudioPreprocessing.apply_target_loudness(
                audio[apply_start_index:apply_end_index], loudness
            )
            normalized_range_count += 1

        # 区間ごとのゲインで 1.0 を超えた場合も、波形を潰さずに全体を縮めて収める
        return AudioPreprocessing._scale_peak(normalized_audio)

    @staticmethod
    def build_continuous_speech_ranges(
        segments: list[AudioEventSegment],
        duration_sec: float,
    ) -> list[ContinuousSpeechRange]:
        """
        音響イベント区間から、ゲインを1つに揃える連続発話区間を組み立てる。

        1秒以上の無音があれば区間を切る。無音が1秒未満でも、その間に歌唱や音楽があれば別の場面なので切る。
        区間の前後の無音は隣の区間と中央で分け合い、音声のすべての位置がいずれかの区間へ属するようにする。

        Args:
            segments (list[AudioEventSegment]): 発話検出器が返した音響イベント区間
            duration_sec (float): 音声全体の長さ (秒)

        Returns:
            list[ContinuousSpeechRange]: 時系列順の連続発話区間
        """

        speech_ranges = AudioPreprocessing._merge_ranges(
            [(segment.start_sec, segment.end_sec) for segment in segments if segment.event == 'speech']
        )
        if len(speech_ranges) == 0:
            return []

        # 発話以外のイベントは、無音が短くても区間を分ける根拠になるので別に持つ
        blocking_ranges = AudioPreprocessing._merge_ranges(
            [(segment.start_sec, segment.end_sec) for segment in segments if segment.event != 'speech']
        )

        # 休止が1秒未満で、かつその間に発話以外のイベントがない発話同士を1つのまとまりへ束ねる
        speech_groups: list[tuple[float, float]] = []
        for start_sec, end_sec in speech_ranges:
            if len(speech_groups) > 0:
                previous_start_sec, previous_end_sec = speech_groups[-1]
                gap_sec = start_sec - previous_end_sec
                is_blocked = AudioPreprocessing._has_overlap(blocking_ranges, previous_end_sec, start_sec)
                if gap_sec < AudioPreprocessing.CONTINUOUS_SPEECH_MAX_GAP_SECONDS and is_blocked is False:
                    speech_groups[-1] = (previous_start_sec, max(previous_end_sec, end_sec))
                    continue
            speech_groups.append((start_sec, end_sec))

        continuous_speech_ranges: list[ContinuousSpeechRange] = []
        for group_index, (speech_start_sec, speech_end_sec) in enumerate(speech_groups):
            # 先頭と末尾は音声の端まで、間は隣のまとまりとの中央までを自分の担当範囲にする
            if group_index == 0:
                apply_start_sec = 0.0
            else:
                apply_start_sec = (speech_groups[group_index - 1][1] + speech_start_sec) / 2.0
            if group_index == len(speech_groups) - 1:
                apply_end_sec = duration_sec
            else:
                apply_end_sec = (speech_end_sec + speech_groups[group_index + 1][0]) / 2.0
            continuous_speech_ranges.append(
                ContinuousSpeechRange(
                    speech_start_sec=speech_start_sec,
                    speech_end_sec=speech_end_sec,
                    apply_start_sec=apply_start_sec,
                    apply_end_sec=apply_end_sec,
                )
            )
        return continuous_speech_ranges

    @staticmethod
    def trim_long_silences(
        audio: NDArray[np.float32],
        sample_rate: int,
        segments: list[AudioEventSegment],
    ) -> NDArray[np.float32]:
        """
        2.5秒以上の無音を2.0秒へ短縮する。中間からのみ削り、左右の余韻は必ず残す。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): サンプリング周波数
            segments (list[AudioEventSegment]): 発話検出器が返した音響イベント区間

        Returns:
            NDArray[np.float32]: 長い無音を短縮した音声
        """

        # 発話だけでなく歌唱や音楽も音のある範囲なので、短縮対象の無音はすべてのイベントの隙間として求める
        sound_ranges = AudioPreprocessing._merge_ranges([(segment.start_sec, segment.end_sec) for segment in segments])

        # 音のある範囲がない場合は切り詰め基準がないため、渡された音声をそのまま返す
        if len(sound_ranges) == 0:
            return audio

        keep_ranges: list[tuple[float, float]] = []
        cursor_sec = 0.0
        duration_sec = len(audio) / sample_rate

        def append_gap(gap_start_sec: float, gap_end_sec: float) -> None:
            """
            検出されたイベントの間の無音区間を、ルールに従って keep_ranges に追加する。
            """

            gap_duration_sec = gap_end_sec - gap_start_sec
            # 閾値未満ならそのまま全部残す (短い間は文脈として重要)
            if gap_duration_sec < AudioPreprocessing.LONG_SILENCE_THRESHOLD_SECONDS:
                keep_ranges.append((gap_start_sec, gap_end_sec))
                return

            # 長い無音は「中間から」だけ削って2.0秒に縮める
            ## 設計意図: 検出されきれてない余韻があるかもしれないので、
            ## 境界をバッサリ切って人工無音を挟むのは NG。中間から削れば左右の余韻が必ず温存される
            # 例: 10秒無音 → 中間から 8秒削る → 左 1.0秒 + 右 1.0秒 =2.0秒残る
            # 残したい合計は TRIMMED_SILENCE_SECONDS (2.0秒) なので、左右にそれぞれ 1.0秒ずつ残す
            keep_each_side_sec = AudioPreprocessing.TRIMMED_SILENCE_SECONDS / 2.0
            keep_ranges.append((gap_start_sec, gap_start_sec + keep_each_side_sec))
            keep_ranges.append((gap_end_sec - keep_each_side_sec, gap_end_sec))

        for start_sec, end_sec in sound_ranges:
            # ひとつ前の音の末尾 (cursor) から今回の音の頭までを「無音区間」として扱う
            gap_start_sec = cursor_sec
            gap_end_sec = max(min(start_sec, duration_sec), gap_start_sec)
            append_gap(gap_start_sec, gap_end_sec)

            # 音のある範囲は無条件にそのまま残す
            keep_ranges.append((max(start_sec, 0.0), min(end_sec, duration_sec)))
            cursor_sec = max(cursor_sec, end_sec)

        # 最終イベント以降の末尾余白も同じ規則で扱う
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

    @staticmethod
    def _scale_peak(audio: NDArray[np.float32]) -> NDArray[np.float32]:
        """
        ピークが 1.0 を超える場合だけ、波形を潰さずに全体を縮める。

        Args:
            audio (NDArray[np.float32]): mono 音声

        Returns:
            NDArray[np.float32]: ピークが 1.0 に収まる音声
        """

        peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
        # クリッピングによる波形の変形を避けるため、超過分を切り落とさずに全体を同じ倍率で縮める
        if math.isfinite(peak) is True and peak > 1.0:
            return (audio / peak).astype(np.float32)
        return audio.astype(np.float32)

    @staticmethod
    def _merge_ranges(ranges: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """
        時間範囲の一覧を時系列順に並べ、重なりや連続を1つの範囲へまとめる。

        Args:
            ranges (list[tuple[float, float]]): (開始秒, 終了秒) の一覧

        Returns:
            list[tuple[float, float]]: 重なりのない時系列順の範囲
        """

        merged_ranges: list[tuple[float, float]] = []
        for start_sec, end_sec in sorted(ranges, key=lambda item: item[0]):
            # 長さのない範囲は境界の判定を狂わせるだけなので落とす
            if end_sec <= start_sec:
                continue
            if len(merged_ranges) > 0 and start_sec <= merged_ranges[-1][1]:
                merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], end_sec))
                continue
            merged_ranges.append((start_sec, end_sec))
        return merged_ranges

    @staticmethod
    def _has_overlap(ranges: list[tuple[float, float]], start_sec: float, end_sec: float) -> bool:
        """
        指定区間と重なる範囲があるかを判定する。

        Args:
            ranges (list[tuple[float, float]]): 判定対象の範囲一覧
            start_sec (float): 区間の開始秒
            end_sec (float): 区間の終了秒

        Returns:
            bool: 少しでも重なる範囲があれば True
        """

        return any(range_start_sec < end_sec and range_end_sec > start_sec for range_start_sec, range_end_sec in ranges)
