from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from stenciler.audio.loudness import AudioToolsLoudness
from stenciler.schemas import AudioEventSegment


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
    # 個別にゲインを掛ける対象とみなす最小ラウドネス (LUFS)
    ## これを下回る範囲は発話を含まないと判断し、ノイズだけの範囲が極端に増幅されるのを避ける
    MEASURABLE_LOUDNESS_LUFS = -60.0
    # 連続発話区間を区切る無音の長さ (秒)
    ## これ以上の無音があれば場面が変わったと見なし、ゲインを測り直す
    CONTINUOUS_SPEECH_MAX_GAP_SECONDS = 1.0

    # ゲインの切り替え位置を探すときに音量を測る窓の長さ (秒)
    # 隣り合う範囲の間で最も静かな窓の位置に切り替えを置き、倍率の変化を耳に付かせない
    GAIN_SWITCH_WINDOW_SECONDS = 0.010
    # 無音 (発話や音響イベントの間で、実際にレベルが落ちている連続部分) が以下以上なら短縮対象にする
    ## 設計意図: 2.5秒以上の無音は冗長で、エディタ上で再生やシークを繰り返す際の作業負荷が高いため短縮する
    LONG_SILENCE_THRESHOLD_SECONDS = 2.5
    # 短縮後に残す無音の合計秒数 (中間から削り、左右にバランスして残す)
    ## 設計意図: 完全に0秒に詰めると話者交代の間が突然になり聞き取りづらいので2.0秒残す
    TRIMMED_SILENCE_SECONDS = 2.0
    # 短縮してよい「無音」とみなす窓の上限レベル (dBFS)
    ## 検出器の隙間にも、検出器が拾えなかった発話や、短い歌唱と誤判定して除外した喋りが残ることがある
    ## そこで隙間の中でも実際に静かな窓だけを削る対象にし、この上限を超える窓は音があるものとして必ず残す
    ## 通常の発話より十分に低い -50 dBFS を上限にし、発話区間が誤って無音とみなされるのを防ぐ
    TRIM_SILENCE_MAX_LEVEL_DBFS = -50.0
    # 隙間の中で観測した最小レベルからの余裕 (dB)。この幅までは無音の揺らぎとみなして削る対象に含める
    TRIM_SILENCE_FLOOR_MARGIN_DB = 10.0
    # 無音レベルの判定に使う絶対値の下限 (dBFS)。デジタル無音の音源で最小レベルが極端に低くても、この値までは無音として扱う
    TRIM_SILENCE_ABSOLUTE_FLOOR_DBFS = -60.0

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
        # 測定器は入力を書き換えないので、float32 の入力は複製せずにそのまま渡す
        return float(AudioToolsLoudness.measure(torch.from_numpy(np.asarray(audio, dtype=np.float32)), sample_rate))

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

        # AudioToolsLoudness.normalize() と同じ計算を、上で測った値を使い回して行う
        # normalize() は内部でもう一度全体を測るので、長い音声では測定のメモリと時間が倍になる
        gain = torch.exp(
            (torch.tensor(AudioPreprocessing.TARGET_LOUDNESS_LUFS) - loudness) * AudioToolsLoudness.GAIN_FACTOR
        )
        normalized = torch.from_numpy(np.asarray(audio, dtype=np.float32)) * gain
        # ピークが 1.0 を超える場合だけ全体を縮める。絶対値の最大は最小値と最大値から求め、全長の絶対値の配列を作らない
        minimum, maximum = torch.aminmax(normalized)
        peak = torch.maximum(-minimum, maximum)
        if bool(torch.isfinite(peak)) is True and bool(peak > 1.0) is True:
            normalized /= peak
        return normalized.numpy()

    @staticmethod
    def normalize_continuous_speech(
        audio: NDArray[np.float32],
        sample_rate: int,
        segments: list[AudioEventSegment],
    ) -> NDArray[np.float32]:
        """
        連続発話区間ごとにラウドネスを測り直し、区間単位のゲインへ揃える。

        長尺音声全体に一律のゲインを掛けると、局所的に大きな声があるファイルで小さな発話が十分に持ち上がらない。
        ゲインの切り替えは隣の区間との間で最も静かな位置に置き、倍率の変化が耳に付きにくいようにする。
        発話の外にある歌唱や音楽は適用範囲から外し、隣の発話のゲインやピーク調整で音量が変わることを防ぐ。
        歌唱や音楽との切り替え位置も、その間で最も静かな位置に置く。

        Args:
            audio (NDArray[np.float32]): 全体のゲインを掛ける前の mono 音声
            sample_rate (int): サンプリング周波数
            segments (list[AudioEventSegment]): 発話検出器が返した音響イベント区間

        Returns:
            NDArray[np.float32]: 区間ごとにラウドネスを揃えた音声
        """

        speech_ranges = AudioPreprocessing.build_continuous_speech_ranges(segments, audio, sample_rate)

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
        audio: NDArray[np.float32],
        sample_rate: int,
    ) -> list[ContinuousSpeechRange]:
        """
        音響イベント区間から、ゲインを1つに揃える連続発話区間を組み立てる。

        1秒以上の無音があれば区間を切る。無音が1秒未満でも、その間に歌唱や音楽があれば別の場面なので切る。
        ゲインの切り替え位置は、隣の区間 (発話同士、または発話と歌唱・音楽) の間で最も静かな位置に置く。
        歌唱や音楽の内側にはゲインを掛けず、発話に重なる BGM は発話と分けてゲインを掛けられないため発話の範囲を優先する。

        Args:
            segments (list[AudioEventSegment]): 発話検出器が返した音響イベント区間
            audio (NDArray[np.float32]): ゲインを掛ける前の mono 音声 (切り替え位置の探索に使う)
            sample_rate (int): サンプリング周波数

        Returns:
            list[ContinuousSpeechRange]: 時系列順の連続発話区間
        """

        duration_sec = len(audio) / sample_rate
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

        # 切り替え位置の探索に使う窓ごとの音量 (dBFS) を先に求めておく
        window_rms_db = AudioPreprocessing._compute_window_rms_db(audio, sample_rate)

        continuous_speech_ranges: list[ContinuousSpeechRange] = []
        for group_index, (speech_start_sec, speech_end_sec) in enumerate(speech_groups):
            # 切り替え位置を探す範囲は、隣のまとまりの発話まで (先頭と末尾は音声の端まで)
            search_start_sec = 0.0 if group_index == 0 else speech_groups[group_index - 1][1]
            search_end_sec = (
                duration_sec if group_index == len(speech_groups) - 1 else speech_groups[group_index + 1][0]
            )

            # 発話の前後に歌唱や音楽があれば、探す範囲をその境界までに縮めて原音を残す
            ## 発話に重なるイベントでも、発話自体の音量調整を維持するため発話の内側までは縮めない
            for blocking_start_sec, blocking_end_sec in blocking_ranges:
                # 発話より前のイベントの終端で、探す範囲の始まりを区切る
                if blocking_start_sec < speech_start_sec:
                    search_start_sec = max(search_start_sec, min(blocking_end_sec, speech_start_sec))
                # 発話より後のイベントの始端で、探す範囲の終わりを区切る
                if blocking_end_sec > speech_end_sec:
                    search_end_sec = min(search_end_sec, max(blocking_start_sec, speech_end_sec))

            # 隣のまとまりも同じ範囲を同じ手順で探すので、発話同士の切り替え位置は両側で一致する
            apply_start_sec = AudioPreprocessing._find_quietest_position(
                window_rms_db, search_start_sec, speech_start_sec, duration_sec
            )
            apply_end_sec = AudioPreprocessing._find_quietest_position(
                window_rms_db, speech_end_sec, search_end_sec, duration_sec
            )
            # 手前や後ろに他の範囲がなければ、音声の端まで自分の担当範囲にする
            if search_start_sec <= 0.0:
                apply_start_sec = 0.0
            if search_end_sec >= duration_sec:
                apply_end_sec = duration_sec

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
    def _compute_window_rms_db(audio: NDArray[np.float32], sample_rate: int) -> NDArray[np.float64]:
        """
        GAIN_SWITCH_WINDOW_SECONDS ごとの RMS を dBFS で求める。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): サンプリング周波数

        Returns:
            NDArray[np.float64]: 窓ごとの RMS (dBFS)。窓が1つも取れない音声では空配列
        """

        window_samples = max(1, round(sample_rate * AudioPreprocessing.GAIN_SWITCH_WINDOW_SECONDS))
        window_count = len(audio) // window_samples
        if window_count == 0:
            return np.zeros(0, dtype=np.float64)
        windowed_audio = audio[: window_count * window_samples].reshape(window_count, window_samples)
        # 無音の窓で log が発散しないよう微小値を足す
        return 20.0 * np.log10(np.sqrt(np.mean(windowed_audio.astype(np.float64) ** 2, axis=1)) + 1e-9)

    @staticmethod
    def _find_quietest_position(
        window_rms_db: NDArray[np.float64],
        range_start_sec: float,
        range_end_sec: float,
        duration_sec: float,
    ) -> float:
        """
        指定した範囲の中で最も静かな位置 (秒) を返す。

        最も静かな音量が同じ窓が続く場合 (デジタル無音など) は、その最も長い並びの中央を選ぶ。
        範囲が窓1つ分に満たない場合は範囲の中央を返す。

        Args:
            window_rms_db (NDArray[np.float64]): 窓ごとの RMS (dBFS)
            range_start_sec (float): 探す範囲の開始秒
            range_end_sec (float): 探す範囲の終了秒
            duration_sec (float): 音声全体の長さ (秒)

        Returns:
            float: 最も静かな位置 (秒)
        """

        window_seconds = AudioPreprocessing.GAIN_SWITCH_WINDOW_SECONDS
        range_start_sec = max(0.0, range_start_sec)
        range_end_sec = min(duration_sec, range_end_sec)
        start_window = int(np.ceil(range_start_sec / window_seconds))
        end_window = min(len(window_rms_db), int(range_end_sec / window_seconds))
        if end_window <= start_window:
            return (range_start_sec + range_end_sec) / 2.0

        # 最小値との差が 1dB 以内の窓を「最も静か」とみなし、その最も長い並びの中央を切り替え位置にする
        range_rms_db = window_rms_db[start_window:end_window]
        is_quietest = range_rms_db <= float(np.min(range_rms_db)) + 1.0
        best_run_start = 0
        best_run_length = 0
        run_start = 0
        for offset in range(len(is_quietest) + 1):
            if offset < len(is_quietest) and bool(is_quietest[offset]) is True:
                continue
            run_length = offset - run_start
            if run_length > best_run_length:
                best_run_start = run_start
                best_run_length = run_length
            run_start = offset + 1
        center_window = start_window + best_run_start + best_run_length / 2.0
        return float(center_window * window_seconds)

    @staticmethod
    def trim_long_silences(
        audio: NDArray[np.float32],
        sample_rate: int,
        segments: list[AudioEventSegment],
    ) -> NDArray[np.float32]:
        """
        検出イベントの隙間にある 2.5秒以上の無音を 2.0秒へ短縮する。中間からのみ削り、左右の余韻は必ず残す。

        隙間のすべてを無音とは決めつけず、窓ごとの RMS が実際に無音レベルへ落ちている連続部分だけを短縮の対象にする。
        検出器が拾えなかった発話や、短い歌唱と誤判定して除外した喋りが隙間に残ることがあり、それを削ると発話の途中が飛ぶためである。
        無音レベルは「隙間で観測した最小 RMS + TRIM_SILENCE_FLOOR_MARGIN_DB」と TRIM_SILENCE_ABSOLUTE_FLOOR_DBFS の大きい方とし、
        さらに TRIM_SILENCE_MAX_LEVEL_DBFS を超える窓は音があるものとして必ず残す。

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

        # 隙間の中で無音の連続部分を探すため、窓ごとの RMS を先に求めておく
        window_seconds = AudioPreprocessing.GAIN_SWITCH_WINDOW_SECONDS
        window_rms_db = AudioPreprocessing._compute_window_rms_db(audio, sample_rate)
        duration_sec = len(audio) / sample_rate

        # 削除する範囲 (秒) の一覧。隙間ごとに無音の連続部分を見つけ、その中央部分だけを積む
        removed_ranges: list[tuple[float, float]] = []

        def collect_removals(gap_start_sec: float, gap_end_sec: float) -> None:
            """
            検出されたイベントの間の隙間から、実際に無音で LONG_SILENCE_THRESHOLD_SECONDS 以上続く部分の中央を削除範囲に加える。
            """

            # 閾値未満の隙間は、無音であっても文脈として重要なのでそのまま全部残す
            if gap_end_sec - gap_start_sec < AudioPreprocessing.LONG_SILENCE_THRESHOLD_SECONDS:
                return
            first_window = int(gap_start_sec / window_seconds)
            last_window = min(len(window_rms_db), int(gap_end_sec / window_seconds))
            if last_window <= first_window:
                return

            # 無音レベルは隙間ごとに決める。ノイズフロアが高い音源でも上限レベルを超える窓は削らない
            gap_rms_db = window_rms_db[first_window:last_window]
            silence_level_db = min(
                max(
                    float(np.min(gap_rms_db)) + AudioPreprocessing.TRIM_SILENCE_FLOOR_MARGIN_DB,
                    AudioPreprocessing.TRIM_SILENCE_ABSOLUTE_FLOOR_DBFS,
                ),
                AudioPreprocessing.TRIM_SILENCE_MAX_LEVEL_DBFS,
            )
            is_silent = gap_rms_db <= silence_level_db

            # 無音の窓が連続する部分を走査し、十分長い部分だけ「中間から」削って 2.0秒に縮める
            ## 設計意図: 検出されきれてない余韻があるかもしれないので、境界をバッサリ切って人工無音を挟むのは NG
            ## 中間から削れば左右の余韻が必ず温存される。例: 10秒無音 → 中間から 8秒削る → 左 1.0秒 + 右 1.0秒 = 2.0秒残る
            keep_each_side_sec = AudioPreprocessing.TRIMMED_SILENCE_SECONDS / 2.0
            run_start: int | None = None
            for offset in range(len(is_silent) + 1):
                # 無音の窓が続いている間は連続部分の開始位置だけ覚えておく
                if offset < len(is_silent) and bool(is_silent[offset]) is True:
                    if run_start is None:
                        run_start = offset
                    continue
                if run_start is None:
                    continue
                run_start_sec = (first_window + run_start) * window_seconds
                run_end_sec = (first_window + offset) * window_seconds
                run_start = None
                if run_end_sec - run_start_sec < AudioPreprocessing.LONG_SILENCE_THRESHOLD_SECONDS:
                    continue
                removed_ranges.append((run_start_sec + keep_each_side_sec, run_end_sec - keep_each_side_sec))

        cursor_sec = 0.0
        for start_sec, end_sec in sound_ranges:
            # ひとつ前の音の末尾 (cursor) から今回の音の頭までを「隙間」として扱う
            collect_removals(cursor_sec, max(min(start_sec, duration_sec), cursor_sec))
            cursor_sec = max(cursor_sec, end_sec)

        # 最終イベント以降の末尾余白も同じ規則で扱う
        if cursor_sec < duration_sec:
            collect_removals(cursor_sec, duration_sec)

        # 削除範囲以外をそのままつなぐ
        chunks: list[NDArray[np.float32]] = []
        keep_start_sec = 0.0
        for removed_start_sec, removed_end_sec in removed_ranges:
            start_index = max(0, round(keep_start_sec * sample_rate))
            end_index = min(len(audio), round(removed_start_sec * sample_rate))
            if end_index > start_index:
                chunks.append(audio[start_index:end_index])
            keep_start_sec = removed_end_sec
        start_index = max(0, round(keep_start_sec * sample_rate))
        if len(audio) > start_index:
            chunks.append(audio[start_index:])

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
