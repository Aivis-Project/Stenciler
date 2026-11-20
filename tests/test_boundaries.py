"""
音量の谷の検出と、谷での話者分割を検証する。
谷の検出は合成波形で規則を固定し、分割は話者埋め込みモデルを偽の関数に差し替えて判定の流れだけを固定する。
"""

import itertools
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from stenciler.speakers import boundaries
from stenciler.speakers.assignment import CLUSTERING_SAMPLE_RATE_HZ, AnchorPool, SpeakerAssignment
from stenciler.speakers.boundaries import SpeechBoundaries
from stenciler.speakers.judgement import SpeakerRegionJudgement, SpeakerVote
from tests.conftest import unit


Tone = Callable[[float, float], NDArray[np.float32]]


class TestFindValleys:
    """`SpeechBoundaries.find_valleys()` の谷の候補の選び方。"""

    def test_locates_the_quiet_gap(self, tone: Tone) -> None:
        # 無音の両側に音を置き、休止内に代表の谷が出ることを確認する
        silence = np.zeros(round(0.3 * CLUSTERING_SAMPLE_RATE_HZ), dtype=np.float32)
        audio = np.concatenate([tone(2.0, 0.5), silence, tone(2.0, 0.5)])

        valleys = SpeechBoundaries.find_valleys(audio, 0.0, len(audio) / CLUSTERING_SAMPLE_RATE_HZ)

        assert len(valleys) == 1
        assert 2.0 < valleys[0] < 2.3

    @pytest.mark.parametrize(
        'audio_seconds',
        [pytest.param(0.4, id='shorter-than-two-pieces'), pytest.param(0.9, id='just-below-two-pieces')],
    )
    def test_skips_segments_too_short_for_two_pieces(self, tone: Tone, audio_seconds: float) -> None:
        audio = tone(audio_seconds, 0.5)

        assert SpeechBoundaries.find_valleys(audio, 0.0, audio_seconds) == []

    def test_ignores_flat_loud_audio(self, tone: Tone) -> None:
        audio = tone(5.0, 0.5)

        assert SpeechBoundaries.find_valleys(audio, 0.0, 5.0) == []

    def test_keeps_valleys_apart(self, tone: Tone) -> None:
        # 0.1 秒おきに 2 つの休止があっても、間隔の下限 (0.3 秒) より近い谷は 1 つにまとめる
        audio = np.concatenate([tone(2.0, 0.5), tone(0.1, 0.005), tone(0.1, 0.5), tone(0.1, 0.005), tone(2.0, 0.5)])

        valleys = SpeechBoundaries.find_valleys(audio, 0.0, len(audio) / CLUSTERING_SAMPLE_RATE_HZ)

        assert len(valleys) == 1

    @pytest.mark.parametrize('attenuation_db', [4, 8, 12])
    def test_preserves_both_noisy_gaps_around_a_quiet_speaker(self, tone: Tone, attenuation_db: int) -> None:
        # 小さな声の発話を挟んだ2つの休止は発話全体の中央値より低いが、それぞれに話者交代の候補が必要
        gap = np.random.default_rng(0).normal(0, 1e-3, round(0.15 * CLUSTERING_SAMPLE_RATE_HZ)).astype(np.float32)
        quiet_amplitude = 0.5 * 10 ** (-attenuation_db / 20)
        audio = np.concatenate([tone(2.0, 0.5), gap, tone(1.2, quiet_amplitude), gap, tone(2.0, 0.5)])

        valleys = SpeechBoundaries.find_valleys(audio, 0.0, len(audio) / CLUSTERING_SAMPLE_RATE_HZ)

        assert len(valleys) == 2
        assert 2.0 < valleys[0] < 2.15
        assert 3.35 < valleys[1] < 3.5

    @pytest.mark.parametrize('should_reverse', [False, True], ids=['start', 'end'])
    def test_finds_a_usable_valley_when_the_gap_overlaps_the_minimum_piece(
        self, tone: Tone, should_reverse: bool
    ) -> None:
        # 休止は端からの最小片長をまたぎ、そのうち左右とも最小片長を満たす範囲に候補が出る
        audio = np.concatenate([tone(0.30, 0.5), tone(0.55, 0.005), tone(2.15, 0.5)])
        earliest, latest = 0.50, 0.85
        if should_reverse is True:
            audio = audio[::-1]
            earliest, latest = 3.0 - latest, 3.0 - earliest

        valleys = SpeechBoundaries.find_valleys(audio, 0.0, 3.0)

        assert len(valleys) == 1
        assert earliest <= valleys[0] <= latest

    def test_rejects_a_gap_that_cannot_leave_a_minimum_piece(self, tone: Tone) -> None:
        # 休止全体が端からの最小片長の内側にあるときは候補を使えない
        audio = np.concatenate([tone(0.15, 0.5), tone(0.20, 0.005), tone(2.65, 0.5)])

        assert SpeechBoundaries.find_valleys(audio, 0.0, 3.0) == []

    @pytest.mark.parametrize(
        ('levels', 'gap_start', 'gap_end'),
        [
            pytest.param(
                [(1.80, 0), (0.20, -3.2), (0.05, -5.5), (0.15, -0.5), (1.80, 0)], 2.0, 2.05, id='shallow-valley'
            ),
            pytest.param([(2.00, 0), (0.25, -6), (0.20, -31), (2.00, 0)], 2.25, 2.45, id='deep-pause'),
            pytest.param([(2.00, 0), (0.25, -23), (0.20, -31), (2.00, 0)], 2.25, 2.45, id='deep-pause-with-quiet-tail'),
        ],
    )
    def test_locates_the_quietest_part_after_a_fading_voice(
        self, tone: Tone, levels: list[tuple[float, float]], gap_start: float, gap_end: float
    ) -> None:
        # 語尾の弱音に続く、最も音量の低い部分に代表の谷が出る
        audio = np.concatenate([tone(duration, 0.5 * 10 ** (level / 20)) for duration, level in levels])

        valleys = SpeechBoundaries.find_valleys(audio, 0.0, len(audio) / CLUSTERING_SAMPLE_RATE_HZ)

        assert len(valleys) == 1
        assert gap_start <= valleys[0] <= gap_end


class TestSplitAtValleys:
    """`SpeechBoundaries.split_at_valleys()` の分割判定。埋め込みは時刻から決まる偽の関数に差し替える。"""

    def test_retries_a_shallow_valley_after_a_deep_valley_fails_the_vote(self, tone: Tone) -> None:
        # 発話の末尾に、前後の山との差を両端の局所最小だけが満たす浅い底を置き、その直後に深い谷を置く
        end = 3.4
        carrier = tone(end, 1.0)
        seconds = np.arange(len(carrier)) / CLUSTERING_SAMPLE_RATE_HZ
        envelope_points = [
            (0.0, -18),
            (1.00, -18),
            (1.18, -19),
            (1.26, -20.3),
            (1.30, -24.4),
            (1.34, -24.4),
            (1.37, -22.5),
            (1.41, -22.5),
            (1.45, -24.4),
            (1.49, -24.4),
            (1.54, -20.4),
            (1.57, -20.4),
            (1.59, -35),
            (1.65, -35),
            (1.73, -25),
            (1.79, -20),
            (1.85, -18),
            (end, -18),
        ]
        times, levels = zip(*envelope_points, strict=True)
        audio = (carrier * 10 ** (np.interp(seconds, times, levels) / 20)).astype(np.float32)
        voice_a, voice_b = np.eye(2, dtype=np.float32)
        pool = AnchorPool(np.zeros((0, 2), dtype=np.float32), {'a': [voice_a], 'b': [voice_b]}, {})
        probed_positions: list[float] = []

        def EmbedRanges(_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            """
            深い谷の前後では同じ話者が優勢になり、浅い谷でのみ話者が交代する埋め込みを返す。

            Args:
                _audio (NDArray[np.float32]): 照合する音声
                ranges (list[tuple[float, float]]): 照合する区間の開始秒と終了秒

            Returns:
                NDArray[np.float32]: B の声が十分に入る区間なら B、それ以外は A の埋め込み
            """

            probed_positions.append(ranges[0][1])
            return np.stack([voice_a if range_end < 1.50 else voice_b for _, range_end in ranges])

        valleys = SpeechBoundaries.find_valleys(audio, 0.0, end)
        assert len(valleys) == 1
        assert 1.59 <= valleys[0] <= 1.69
        fragments = SpeechBoundaries.split_at_valleys(audio, 0.0, end, pool, embed_ranges=EmbedRanges)

        assert [fragment[2] for fragment in fragments] == ['a', 'b']
        assert 1.30 <= fragments[1][0] <= 1.49
        assert probed_positions[0] == valleys[0]
        assert fragments[1][0] in probed_positions[1:]

    @pytest.mark.parametrize(
        'gap_level_dbfs',
        [
            pytest.param(None, id='quiet-tone'),
            pytest.param(float('-inf'), id='silence'),
            pytest.param(-80, id='noise-minus-80-dbfs'),
            pytest.param(-60, id='noise-minus-60-dbfs'),
        ],
    )
    def test_reuses_votes_but_checks_each_cut_position_in_a_gap(self, tone: Tone, gap_level_dbfs: float | None) -> None:
        gap = tone(0.3, 0.005)
        if gap_level_dbfs is not None:
            noise = np.random.default_rng(0).standard_normal(len(gap))
            gap = (noise / np.sqrt(np.mean(noise**2)) * 10 ** (gap_level_dbfs / 20)).astype(np.float32)
        audio = np.concatenate([tone(2.0, 0.5), gap, tone(2.0, 0.5)])
        vectors = np.eye(2, dtype=np.float32)
        pool = AnchorPool(np.zeros((0, 2), dtype=np.float32), {'a': [vectors[0]], 'b': [vectors[1]]}, {})
        probed_positions: list[float] = []
        checked_positions: list[float] = []

        def EmbedRanges(_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            """
            休止の中央を挟んで話者が交代する音声の埋め込みを返す。

            Args:
                _audio (NDArray[np.float32]): 照合する音声
                ranges (list[tuple[float, float]]): 照合する区間の開始秒と終了秒

            Returns:
                NDArray[np.float32]: 各区間の中央にいる話者の埋め込み
            """

            probed_positions.append(ranges[0][1])
            return np.stack([vectors[0 if (start + end) / 2 < 2.15 else 1] for start, end in ranges])

        def CanCut(position: float) -> bool:
            """
            照合した位置を記録し、近くの候補があればすべて試すよう分割を拒否する。

            Args:
                position (float): 谷の時刻

            Returns:
                bool: 常に False
            """

            checked_positions.append(position)
            return False

        # 休止内は交代ありの判定が続くため、分割可否の照合を候補ごとに実行し、埋め込みだけを再利用する
        assert SpeechBoundaries.split_at_valleys(audio, 0.0, 4.3, pool, embed_ranges=EmbedRanges, can_cut=CanCut) == []
        assert set(probed_positions) < set(checked_positions)
        assert 1 <= len(probed_positions) <= 5
        probe_windows = sorted(round(position / boundaries.VALLEY_WINDOW_SECONDS) for position in probed_positions)
        assert all(2.0 < position < 2.3 for position in probed_positions)
        assert all(
            right - left > boundaries.VALLEY_SMOOTHING_WINDOWS for left, right in itertools.pairwise(probe_windows)
        )

    def test_tries_nearby_valley_when_the_previous_cut_makes_the_piece_too_short(self, tone: Tone) -> None:
        # 1.40 秒の深い谷に 1.65 秒の交代の谷が集約される。1.00 秒で分割した後は、後者だけが最小片長を満たす
        end = 3.2
        audio = tone(end, 0.5)
        seconds = np.arange(len(audio)) / CLUSTERING_SAMPLE_RATE_HZ
        for center, attenuation in [(1.00, 0.85), (1.40, 0.99), (1.65, 0.85)]:
            audio *= (1 - attenuation * np.exp(-(((seconds - center) / 0.035) ** 2))).astype(np.float32)
        vectors = np.eye(3, dtype=np.float32)
        pool = AnchorPool(
            np.zeros((0, 3), dtype=np.float32), {'a': [vectors[0]], 'b': [vectors[1]], 'c': [vectors[2]]}, {}
        )
        checked_positions: list[float] = []

        def EmbedRanges(_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            """
            各区間の中央にいる話者の埋め込みを返す。

            Args:
                _audio (NDArray[np.float32]): 照合する音声
                ranges (list[tuple[float, float]]): 照合する区間の開始秒と終了秒

            Returns:
                NDArray[np.float32]: 各区間の話者の埋め込み
            """

            return np.stack([vectors[np.searchsorted([1.00, 1.65], (start + end) / 2)] for start, end in ranges])

        def CanCut(position: float) -> bool:
            """
            分割可否を照合した時刻を記録する。

            Args:
                position (float): 谷の時刻

            Returns:
                bool: 常に True
            """

            checked_positions.append(position)
            return True

        assert SpeechBoundaries.find_valleys(audio, 0.0, end) == pytest.approx([1.00, 1.40], abs=0.02)
        fragments = SpeechBoundaries.split_at_valleys(audio, 0.0, end, pool, embed_ranges=EmbedRanges, can_cut=CanCut)

        assert [fragment[2] for fragment in fragments] == ['a', 'b', 'c']
        assert [fragment[0] for fragment in fragments[1:]] == pytest.approx([1.00, 1.65], abs=0.02)
        assert checked_positions == [fragment[0] for fragment in fragments[1:]]

    def test_votes_again_after_a_cut_changes_the_left_probe(self, tone: Tone) -> None:
        # 深い代表の谷の再試行で、2つ目の交代の40ms手前を先に調べてから、1つ目の交代を確定する
        first_change, second_change, end = 1.0, 1.57, 3.4
        audio = tone(end, 0.5)
        seconds = np.arange(len(audio)) / CLUSTERING_SAMPLE_RATE_HZ
        audio *= (1 - 0.82 * np.exp(-(((seconds - first_change) / 0.025) ** 2))).astype(np.float32)
        audio[(seconds >= 1.25) & (seconds < 1.31)] = 0
        audio[(seconds >= 1.51) & (seconds < 1.60)] = 0
        voice_a, voice_b, voice_c = np.eye(3, dtype=np.float32)
        mixed_ab = (voice_a + voice_b) / np.sqrt(np.float32(2.0))
        pool = AnchorPool(np.zeros((0, 3), dtype=np.float32), {'a': [voice_a], 'b': [voice_b], 'c': [voice_c]}, {})
        left_ranges: list[tuple[float, float]] = []

        def EmbedRanges(_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            """
            最初の交代をまたぐ照合範囲では、A と B の特徴が混ざった埋め込みを返す。

            Args:
                _audio (NDArray[np.float32]): 照合する音声
                ranges (list[tuple[float, float]]): 照合する区間の開始秒と終了秒

            Returns:
                NDArray[np.float32]: 各区間の話者の埋め込み
            """

            left_ranges.append(ranges[0])
            embeddings: list[NDArray[np.float32]] = []
            for start, stop in ranges:
                if stop <= first_change + 0.03:
                    embeddings.append(voice_a)
                elif start < first_change - 0.03:
                    embeddings.append(mixed_ab)
                else:
                    embeddings.append(voice_b if start < 1.53 else voice_c)
            return np.stack(embeddings)

        fragments = SpeechBoundaries.split_at_valleys(audio, 0.0, end, pool, embed_ranges=EmbedRanges)

        assert [fragment[2] for fragment in fragments] == ['a', 'b', 'c']
        assert [fragment[0] for fragment in fragments[1:]] == pytest.approx([first_change, second_change])
        assert left_ranges[1][0] < first_change
        assert left_ranges[1][1] == pytest.approx(second_change - 0.04)
        assert left_ranges[3] == pytest.approx((first_change, second_change))

    def test_checks_a_nearby_phrase_boundary_without_repeating_the_vote(self, tone: Tone) -> None:
        # 無音の底の最初の候補は文節の途中で、40ms先に文節の切れ目がある
        audio = np.concatenate([tone(2.0, 0.5), np.zeros(4800, dtype=np.float32), tone(2.0, 0.5)])
        phrase_boundary = 2.06
        voice_a, voice_b = np.eye(2, dtype=np.float32)
        pool = AnchorPool(np.zeros((0, 2), dtype=np.float32), {'a': [voice_a], 'b': [voice_b]}, {})
        left_ranges: list[tuple[float, float]] = []
        checked_positions: list[float] = []

        def EmbedRanges(_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            """
            休止を挟んで異なる話者の埋め込みを返す。

            Args:
                _audio (NDArray[np.float32]): 照合する音声
                ranges (list[tuple[float, float]]): 照合する区間の開始秒と終了秒

            Returns:
                NDArray[np.float32]: 各区間の中央にいる話者の埋め込み
            """

            left_ranges.append(ranges[0])
            return np.stack([voice_a if (start + stop) / 2 < 2.15 else voice_b for start, stop in ranges])

        def CanCut(position: float) -> bool:
            """
            照合した位置を記録し、文節の切れ目でのみ分割を許可する。

            Args:
                position (float): 谷の時刻

            Returns:
                bool: 文節の切れ目に当たるなら True
            """

            checked_positions.append(position)
            return abs(position - phrase_boundary) < 0.005

        fragments = SpeechBoundaries.split_at_valleys(audio, 0.0, 4.3, pool, embed_ranges=EmbedRanges, can_cut=CanCut)

        assert [fragment[2] for fragment in fragments] == ['a', 'b']
        assert fragments[1][0] == pytest.approx(phrase_boundary)
        assert checked_positions[-1] - checked_positions[0] == pytest.approx(0.04)
        assert len(left_ranges) == 2  # 最初の投票と、分割を確定した後の断片の割当

    def test_splits_at_speaker_change_near_a_disallowed_valley(self, tone: Tone) -> None:
        """平らな語中の谷を見送り、直後の浅い谷で話者を分ける。"""

        end = 3.4
        speaker_change = 1.70
        audio = tone(end, 0.5)
        seconds = np.arange(len(audio)) / CLUSTERING_SAMPLE_RATE_HZ
        # 平らな語中の閉鎖を深い谷にし、近くに別の話者交代の谷を置く
        audio[(seconds >= 1.41) & (seconds < 1.56)] = 0
        audio *= (1 - 0.85 * np.exp(-(((seconds - speaker_change) / 0.04) ** 2))).astype(np.float32)
        vectors = np.eye(2, dtype=np.float32)
        pool = AnchorPool(np.zeros((0, 2), dtype=np.float32), {'a': [vectors[0]], 'b': [vectors[1]]}, {})
        checked_positions: list[float] = []

        def embed_ranges(_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            """
            各区間の中央にいる話者の埋め込みを返す。

            Args:
                _audio (NDArray[np.float32]): 照合する音声
                ranges (list[tuple[float, float]]): 照合する区間の開始秒と終了秒

            Returns:
                NDArray[np.float32]: 各区間の話者の埋め込み
            """

            return np.stack([vectors[0 if (start + end) / 2 < speaker_change else 1] for start, end in ranges])

        def can_cut(position: float) -> bool:
            """
            話者が交代する谷の近くだけ分割を許可する。

            Args:
                position (float): 候補の時刻

            Returns:
                bool: 交代位置から 0.03 秒以内なら True
            """

            checked_positions.append(position)
            return abs(position - speaker_change) < 0.03

        ranges = [(0.0, end, -1, SpeakerVote('a', 1.0, 1.0))]
        unfiltered, _ = SpeakerRegionJudgement.judge(
            audio, ranges, pool, frozenset(), [], 0.4, 0.3, embed_ranges=embed_ranges
        )
        filtered, split_count = SpeakerRegionJudgement.judge(
            audio,
            ranges,
            pool,
            frozenset(),
            [],
            0.4,
            0.3,
            embed_ranges=embed_ranges,
            can_cut=can_cut,
        )

        # 制限がなければ深い谷で分け、制限があれば浅い谷で同じ2話者に分ける
        assert 1.41 <= unfiltered[0][1] <= 1.56
        assert split_count == 1
        assert [region.vote.speaker_id for _, _, region in filtered] == ['a', 'b']
        assert filtered[0][0] == 0.0
        assert filtered[0][1] == pytest.approx(speaker_change, abs=0.02)
        assert filtered[1][0] == filtered[0][1]
        assert filtered[1][1] == end
        assert checked_positions[0] == unfiltered[0][1]
        assert all(1.41 <= position <= 1.56 for position in checked_positions[:-1])
        assert checked_positions[-1] == filtered[0][1]

    def test_preserves_the_tail_before_a_speaker_change(self, tone: Tone) -> None:
        # A の発話中の深い谷と本当の交代の谷を離して置く。手前の谷の右側には B の声も入る
        speaker_change, end = 2.175, 3.6
        audio = tone(end, 0.5)
        seconds = np.arange(len(audio)) / CLUSTERING_SAMPLE_RATE_HZ
        audio[(seconds >= 1.45) & (seconds < 1.52)] = 0
        audio *= (1 - 0.85 * np.exp(-(((seconds - speaker_change) / 0.035) ** 2))).astype(np.float32)
        voice_a, voice_b = np.eye(2, dtype=np.float32)
        pool = AnchorPool(np.zeros((0, 2), dtype=np.float32), {'a': [voice_a], 'b': [voice_b]}, {})

        def EmbedRanges(_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            """
            B の声が十分に含まれる照合範囲では B を優勢にする。

            Args:
                _audio (NDArray[np.float32]): 照合する音声
                ranges (list[tuple[float, float]]): 照合する区間の開始秒と終了秒

            Returns:
                NDArray[np.float32]: B の声が 0.8 秒以上含まれる区間では B、それ以外では A の埋め込み
            """

            return np.stack(
                [voice_b if stop - max(start, speaker_change) >= 0.8 else voice_a for start, stop in ranges]
            )

        fragments = SpeechBoundaries.split_at_valleys(audio, 0.0, end, pool, embed_ranges=EmbedRanges)

        assert [fragment[2] for fragment in fragments] == ['a', 'b']
        assert fragments[0][1] == pytest.approx(speaker_change, abs=0.02)
        assert fragments[1][0] == fragments[0][1]

    @pytest.mark.parametrize('should_check_cut', [False, True], ids=['without-callback', 'with-callback'])
    def test_splits_at_nearby_speaker_change_when_the_deep_valley_fails_the_vote(
        self, tone: Tone, should_check_cut: bool
    ) -> None:
        """前後に同じ声が混ざる深い谷を見送り、話者が交代する浅い谷を採用する。"""

        end = 3.2
        speaker_change = 1.62
        audio = tone(end, 0.5)
        seconds = np.arange(len(audio)) / CLUSTERING_SAMPLE_RATE_HZ
        # 語中の閉鎖を話者の交代より深くし、交代の谷が集約で外れる配置にする
        audio *= (1 - 0.99 * np.exp(-(((seconds - 1.37) / 0.035) ** 2))).astype(np.float32)
        audio *= (1 - 0.85 * np.exp(-(((seconds - speaker_change) / 0.035) ** 2))).astype(np.float32)
        voice_a, voice_b = np.eye(2, dtype=np.float32)
        pool = AnchorPool(np.zeros((0, 2), dtype=np.float32), {'a': [voice_a], 'b': [voice_b]}, {})
        checked_positions: list[float] = []

        def embed_ranges(_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            """
            話者交代をまたぐ片では、両話者の特徴が混ざった埋め込みを返す。

            Args:
                _audio (NDArray[np.float32]): 照合する音声
                ranges (list[tuple[float, float]]): 照合する区間の開始秒と終了秒

            Returns:
                NDArray[np.float32]: 各区間の話者の埋め込み
            """

            return np.stack(
                [
                    np.array([0.5, np.sqrt(0.75)], dtype=np.float32)
                    if start < speaker_change - 0.1 and end > speaker_change + 0.1
                    else voice_a
                    if (start + end) / 2 < speaker_change
                    else voice_b
                    for start, end in ranges
                ]
            )

        def can_cut(position: float) -> bool:
            """
            分割可否の照合が呼ばれた位置を記録する。

            Args:
                position (float): 話者が交代すると判定された谷の時刻

            Returns:
                bool: 常に True
            """

            checked_positions.append(position)
            return True

        assert SpeechBoundaries.find_valleys(audio, 0.0, end) == pytest.approx([1.37], abs=0.02)
        regions, split_count = SpeakerRegionJudgement.judge(
            audio,
            [(0.0, end, -1, SpeakerVote('a', 1.0, 1.0))],
            pool,
            frozenset(),
            [],
            0.4,
            0.3,
            embed_ranges=embed_ranges,
            can_cut=can_cut if should_check_cut is True else None,
        )

        assert split_count == 1
        assert [region.vote.speaker_id for _, _, region in regions] == ['a', 'b']
        assert regions[0][1] == pytest.approx(speaker_change, abs=0.02)
        assert regions[1][0] == regions[0][1]
        assert checked_positions == ([regions[0][1]] if should_check_cut else [])

    def test_does_not_check_cut_permission_when_the_speaker_stays_the_same(
        self, tone: Tone, fake_embedding: Callable[[bool], None]
    ) -> None:
        """同じ話者の発話内に谷があっても、分割可否の判定は呼ばない。"""

        duration = 6.0
        audio = tone(duration, 0.5)
        seconds = np.arange(len(audio)) / CLUSTERING_SAMPLE_RATE_HZ
        # 同じ声の途中に間隔の離れた谷を置き、音量の条件だけでは分割可否を判定できない場面を作る
        for center in 0.75 + 0.6 * np.arange(8):
            audio *= (1 - 0.9 * np.exp(-(((seconds - center) / 0.04) ** 2))).astype(np.float32)
        fake_embedding(True)
        vectors = fake_embedding.vectors  # type: ignore[attr-defined]
        pool = AnchorPool(np.zeros((0, 32), dtype=np.float32), {'a': [vectors['a']], 'b': [vectors['b']]}, {})
        checked_positions: list[float] = []

        def can_cut(position: float) -> bool:
            """
            呼び出された時刻を記録し、分割を許可する。

            Args:
                position (float): 谷の時刻

            Returns:
                bool: 常に True
            """

            checked_positions.append(position)
            return True

        assert len(SpeechBoundaries.find_valleys(audio, 0.0, duration)) == 8
        assert SpeechBoundaries.split_at_valleys(audio, 0.0, duration, pool, can_cut=can_cut) == []
        assert checked_positions == []

    def test_judgement_uses_supplied_embeddings_with_current_anchors(
        self, two_speaker_audio: NDArray[np.float32]
    ) -> None:
        vectors = np.eye(2, dtype=np.float32)
        end = len(two_speaker_audio) / CLUSTERING_SAMPLE_RATE_HZ

        def embed_ranges(audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            assert audio is two_speaker_audio
            return np.stack([vectors[0 if (start + end) / 2 < 2.15 else 1] for start, end in ranges])

        for names in (('a', 'b'), ('b', 'a')):
            pool = AnchorPool(np.zeros((0, 2), dtype=np.float32), dict(zip(names, ([vectors[0]], [vectors[1]]))), {})
            regions, split_count = SpeakerRegionJudgement.judge(
                two_speaker_audio,
                [(0.0, end, -1, SpeakerVote(None, 0.0, 0.0))],
                pool,
                frozenset(),
                [],
                0.4,
                0.3,
                embed_ranges=embed_ranges,
            )
            assert split_count == 1
            assert [region.vote.speaker_id for _, _, region in regions] == list(names)

    @pytest.fixture
    def two_speaker_audio(self, tone: Tone) -> NDArray[np.float32]:
        # 前半 2 秒と後半 2 秒の間に 0.3 秒の休止がある区間
        return np.concatenate([tone(2.0, 0.5), tone(0.3, 0.005), tone(2.0, 0.5)])

    @pytest.fixture
    def fake_embedding(self, monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
        """
        `extract_embedding()` と `embed_ranges()` を「2.15 秒より前は話者 a、後は話者 b」のベクトルを返す偽物に差し替える。
        引数で「前後とも同じ話者」にも切り替えられる。
        """

        rng = np.random.default_rng(0)
        vectors = {'a': unit(rng.normal(size=32)), 'b': unit(rng.normal(size=32))}

        def install(same_speaker: bool) -> None:
            def fake(
                decision_audio: NDArray[np.float32], start_sec: float, end_sec: float, window_seconds: float = 4.0
            ) -> NDArray[np.float32]:
                center = (start_sec + end_sec) / 2
                return vectors['a'] if same_speaker or center < 2.15 else vectors['b']

            def fake_ranges(
                decision_audio: NDArray[np.float32], ranges: list[tuple[float, float]]
            ) -> NDArray[np.float32]:
                return np.stack([fake(decision_audio, start_sec, end_sec) for start_sec, end_sec in ranges], axis=0)

            # 1 件ずつの抽出と範囲の一括抽出の両方を同じ偽物にし、実装がどちらを呼んでも同じベクトルになるようにする
            monkeypatch.setattr(SpeakerAssignment, 'extract_embedding', staticmethod(fake))
            monkeypatch.setattr(SpeakerAssignment, 'embed_ranges', staticmethod(fake_ranges))

        # テスト側からも同じ話者ベクトルでアンカー集合を作れるように、fixture の属性で公開する
        install.vectors = vectors  # type: ignore[attr-defined]
        return install

    def test_splits_where_speakers_change(
        self, two_speaker_audio: NDArray[np.float32], fake_embedding: Callable[[bool], None]
    ) -> None:
        fake_embedding(False)
        vectors = fake_embedding.vectors  # type: ignore[attr-defined]
        pool = AnchorPool(np.zeros((0, 32), dtype=np.float32), {'a': [vectors['a']], 'b': [vectors['b']]}, {})

        fragments = SpeechBoundaries.split_at_valleys(
            two_speaker_audio, 0.0, len(two_speaker_audio) / CLUSTERING_SAMPLE_RATE_HZ, pool
        )

        assert [fragment[2] for fragment in fragments] == ['a', 'b']
        assert fragments[0][1] == pytest.approx(2.15, abs=0.25)
        assert fragments[1][0] == fragments[0][1]

    def test_does_not_split_when_both_sides_are_the_same_speaker(
        self, two_speaker_audio: NDArray[np.float32], fake_embedding: Callable[[bool], None]
    ) -> None:
        fake_embedding(True)
        vectors = fake_embedding.vectors  # type: ignore[attr-defined]
        pool = AnchorPool(np.zeros((0, 32), dtype=np.float32), {'a': [vectors['a']], 'b': [vectors['b']]}, {})

        fragments = SpeechBoundaries.split_at_valleys(
            two_speaker_audio, 0.0, len(two_speaker_audio) / CLUSTERING_SAMPLE_RATE_HZ, pool
        )

        assert fragments == []

    def test_excludes_the_parent_segment_from_the_vote(
        self, two_speaker_audio: NDArray[np.float32], fake_embedding: Callable[[bool], None]
    ) -> None:
        fake_embedding(False)
        vectors = fake_embedding.vectors  # type: ignore[attr-defined]
        # 分割元の区間 (index 0) が話者 a の擬似アンカーになっているが、その埋め込みは話者 b のベクトル (誤った自己追認の元)
        pool = AnchorPool(np.stack([vectors['b']]), {'a': [vectors['a']], 'b': [vectors['b']]}, {'a': [0]})
        end_sec = len(two_speaker_audio) / CLUSTERING_SAMPLE_RATE_HZ

        # 元区間を除外しないと、後半の片は a の擬似アンカーと b の手動アンカーで票が割れて分割されない
        assert SpeechBoundaries.split_at_valleys(two_speaker_audio, 0.0, end_sec, pool) == []
        fragments = SpeechBoundaries.split_at_valleys(two_speaker_audio, 0.0, end_sec, pool, exclude_segment_index=0)
        assert [fragment[2] for fragment in fragments] == ['a', 'b']

    def test_does_not_split_without_valley(self, tone: Tone, fake_embedding: Callable[[bool], None]) -> None:
        fake_embedding(False)
        vectors = fake_embedding.vectors  # type: ignore[attr-defined]
        pool = AnchorPool(np.zeros((0, 32), dtype=np.float32), {'a': [vectors['a']], 'b': [vectors['b']]}, {})
        audio = tone(4.3, 0.5)

        assert SpeechBoundaries.split_at_valleys(audio, 0.0, 4.3, pool) == []

    def test_constants_are_consistent(self) -> None:
        # 片の最小長は照合に使う片の長さより短く、谷の間隔は片の最小長以下でなければ候補が成立しない
        assert boundaries.VALLEY_MIN_PIECE_SECONDS <= boundaries.VALLEY_PROBE_SECONDS
        assert boundaries.VALLEY_MIN_SPACING_SECONDS <= boundaries.VALLEY_MIN_PIECE_SECONDS


class TestShortLowMarginPiece:
    """
    谷で分けた 1 秒未満の断片の票の差が小さければ、境目を置かずに隣の長い断片へ含める。
    文末の短い言葉が票の差の小さいまま別の話者の断片に分けられ、その話者の隣の発話へつながってしまう誤りを防ぐ。
    """

    @staticmethod
    def install(monkeypatch: pytest.MonkeyPatch, tail_vector: NDArray[np.float32]) -> None:
        # 3.15 秒より前は話者 a、後は tail_vector を返す偽の埋め込み
        def fake(
            decision_audio: NDArray[np.float32], start_sec: float, end_sec: float, window_seconds: float = 4.0
        ) -> NDArray[np.float32]:
            return np.eye(32, dtype=np.float32)[0] if (start_sec + end_sec) / 2 < 3.15 else tail_vector

        def fake_ranges(decision_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            return np.stack([fake(decision_audio, start_sec, end_sec) for start_sec, end_sec in ranges], axis=0)

        monkeypatch.setattr(SpeakerAssignment, 'extract_embedding', staticmethod(fake))
        monkeypatch.setattr(SpeakerAssignment, 'embed_ranges', staticmethod(fake_ranges))

    @staticmethod
    def split(tone: Tone) -> list[tuple[float, float, str | None, float, float]]:
        # 話者 a の 3 秒の後に 0.3 秒の休止を挟み、0.7 秒の短い断片が続く区間
        audio = np.concatenate([tone(3.0, 0.5), tone(0.3, 0.005), tone(0.7, 0.5)])
        identity = np.eye(32, dtype=np.float32)
        pool = AnchorPool(np.zeros((0, 32), dtype=np.float32), {'a': [identity[0]], 'b': [identity[1]]}, {})
        return SpeechBoundaries.split_at_valleys(audio, 0.0, len(audio) / CLUSTERING_SAMPLE_RATE_HZ, pool)

    def test_absorbs_short_piece_with_small_margin(self, tone: Tone, monkeypatch: pytest.MonkeyPatch) -> None:
        # 断片は b に 0.5・a に 0.3 似ていて、票の差は 0.4 (分割の下限 0.30 以上・確信度 high の 0.50 未満)
        self.install(monkeypatch, unit(np.array([0.3, 0.5, 0.81, *([0.0] * 29)])))

        assert self.split(tone) == []

    def test_keeps_short_piece_with_large_margin(self, tone: Tone, monkeypatch: pytest.MonkeyPatch) -> None:
        # 票の差が大きい短い断片は、短い相槌の交代として分けたまま残す
        self.install(monkeypatch, unit(np.array([0.1, 0.6, 0.79, *([0.0] * 29)])))

        assert [fragment[2] for fragment in self.split(tone)] == ['a', 'b']
