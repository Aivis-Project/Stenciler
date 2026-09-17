from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from stenciler.schemas import AudioEventSegment
from stenciler.utils.audiotools_loudness import AudioToolsLoudness


@dataclass(frozen=True)
class ContinuousSpeechRange:
    """
    1つのゲインへ揃える連続発話区間。
    """

    # 発話が含まれる範囲 (ラウドネスの測定に使う)
    speech_start_sec: float
    speech_end_sec: float
    # ゲインを適用する範囲 (前後の無音を含み、発話の外にある歌唱や音楽の手前まで)
    apply_start_sec: float
    apply_end_sec: float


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

        if bool(np.all(np.isfinite(audio))) is False:
            raise ValueError('Audio contains non-finite samples.')
        return float(AudioToolsLoudness.measure(torch.from_numpy(np.array(audio, dtype=np.float32)), sample_rate))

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

        発話部分から求めたゲインを前後の余韻にも適用する。
        ピークを適用範囲に収める処理は、呼び出し側で行う。

        Args:
            audio (NDArray[np.float32]): mono 音声
            loudness (float): audio の測定済みラウドネス (LUFS)

        Returns:
            NDArray[np.float32]: ゲインを掛けた音声
        """

        gain = torch.exp(
            (torch.tensor(AudioPreprocessing.TARGET_LOUDNESS_LUFS) - loudness) * AudioToolsLoudness.GAIN_FACTOR
        )
        return (torch.from_numpy(np.array(audio, dtype=np.float32)) * gain).numpy()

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
        return AudioToolsLoudness.normalize(
            torch.from_numpy(np.array(audio, dtype=np.float32)), sample_rate, AudioPreprocessing.TARGET_LOUDNESS_LUFS
        ).numpy()

    @staticmethod
    def normalize_continuous_speech(
        audio: NDArray[np.float32],
        sample_rate: int,
        segments: list[AudioEventSegment],
    ) -> NDArray[np.float32]:
        """
        連続発話区間ごとにラウドネスを測り直し、区間単位のゲインへ揃える。

        長尺音声全体に一律のゲインを掛けると、局所的に大きな声があるファイルで小さな発話が十分に持ち上がらない。
        区間の前後に残した無音は隣の区間と中央で分け合い、ゲインの切り替わりが耳に付きにくいようにする。
        発話の外にある歌唱や音楽は適用範囲から外し、隣の発話のゲインやピーク調整で音量が変わることを防ぐ。

        Args:
            audio (NDArray[np.float32]): 全体のゲインを掛ける前の mono 音声
            sample_rate (int): サンプリング周波数
            segments (list[AudioEventSegment]): 発話検出器が返した音響イベント区間

        Returns:
            NDArray[np.float32]: 区間ごとにラウドネスを揃えた音声
        """

        duration_sec = len(audio) / sample_rate
        speech_ranges = AudioPreprocessing.build_continuous_speech_ranges(segments, duration_sec)

        # 発話が1つも検出されなかった音源では、区切りの根拠がないため全体を1つの音声として揃える
        if len(speech_ranges) == 0:
            return AudioPreprocessing.normalize_loudness(audio, sample_rate)

        normalized_audio = audio.astype(np.float32).copy()
        for speech_range in speech_ranges:
            speech_start_index = max(0, round(speech_range.speech_start_sec * sample_rate))
            speech_end_index = min(len(audio), round(speech_range.speech_end_sec * sample_rate))
            if speech_end_index <= speech_start_index:
                continue

            apply_start_index = max(0, round(speech_range.apply_start_sec * sample_rate))
            apply_end_index = min(len(audio), round(speech_range.apply_end_sec * sample_rate))
            # ゲインは未調整の発話部分だけを測って決め、前後に残した余韻へも同じ倍率を掛ける
            loudness = AudioPreprocessing.measure_loudness(audio[speech_start_index:speech_end_index], sample_rate)
            range_audio = audio[apply_start_index:apply_end_index]
            if AudioPreprocessing.is_measurable_loudness(loudness) is True:
                range_audio = AudioPreprocessing.apply_target_loudness(range_audio, loudness)
            # 大きなピークの影響はこの区間に留め、離れた区間の発話の音量を保持する
            normalized_audio[apply_start_index:apply_end_index] = AudioPreprocessing._scale_peak(range_audio)

        return normalized_audio

    @staticmethod
    def build_continuous_speech_ranges(
        segments: list[AudioEventSegment],
        duration_sec: float,
    ) -> list[ContinuousSpeechRange]:
        """
        音響イベント区間から、ゲインを1つに揃える連続発話区間を組み立てる。

        1秒以上の無音があれば区間を切る。無音が1秒未満でも、その間に歌唱や音楽があれば別の場面なので切る。
        区間の前後の無音は隣の区間と中央で分け合い、歌唱や音楽に達したらそこでゲインの適用範囲を止める。
        発話に重なる BGM は発話と分けてゲインを掛けられないため、発話の範囲を優先する。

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

            # 発話の前後に歌唱や音楽があれば、その境界までに適用範囲を縮めて原音を残す
            ## 発話に重なるイベントでも、発話自体の音量調整を維持するため発話の内側までは縮めない
            for blocking_start_sec, blocking_end_sec in blocking_ranges:
                # 発話より前のイベントの終端で、適用開始を区切る
                if blocking_start_sec < speech_start_sec:
                    apply_start_sec = max(apply_start_sec, min(blocking_end_sec, speech_start_sec))
                # 発話より後のイベントの始端で、適用終了を区切る
                if blocking_end_sec > speech_end_sec:
                    apply_end_sec = min(apply_end_sec, max(blocking_start_sec, speech_end_sec))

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
