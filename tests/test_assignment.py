"""
近傍投票 + 擬似アンカー反復による話者割当を、合成した埋め込みで検証する。
モデルや音声には依存せず、割当の規則 (投票・margin・類似度下限・競合種・反復) だけを固定する。
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from stenciler.schemas import AudioEventSegment, RegionPayload
from stenciler.speakers.assignment import CLUSTERING_SAMPLE_RATE_HZ, COMPETITOR_SPEAKER_PREFIX, SpeakerAssignment
from tests.conftest import unit


Sampler = Callable[[NDArray[np.float32], int, int, float], NDArray[np.float32]]


class TestAssign:
    """`SpeakerAssignment.assign()` の割当規則。"""

    def test_recovers_speakers_from_two_anchors_each(
        self, speaker_centers: dict[str, NDArray[np.float32]], sample_around: Sampler
    ) -> None:
        segments = np.concatenate(
            [sample_around(speaker_centers[name], 40, seed, 0.35) for seed, name in enumerate(('a', 'b', 'c'), start=1)]
        )
        truth = ['a'] * 40 + ['b'] * 40 + ['c'] * 40
        anchors = {
            name: list(sample_around(speaker_centers[name], 2, 10 + index, 0.35))
            for index, name in enumerate(('a', 'b', 'c'))
        }

        result = SpeakerAssignment.assign(segments, anchors)

        assigned = [assignment for assignment in result.assignments if assignment.speaker_id is not None]
        correct = sum(1 for assignment in assigned if assignment.speaker_id == truth[assignment.segment_index])
        # 各話者 2 件のアンカーから大半の区間を正しく割り当てられる (合成データは話者同士がわずかに重なるので満点は求めない)
        assert len(assigned) >= 100
        assert correct / len(assigned) >= 0.97
        # 反復で擬似アンカーが増えている
        assert sum(len(indices) for indices in result.pseudo_anchor_indices.values()) > 6

    @pytest.mark.parametrize(
        ('similarity_floor', 'expected_unknown_reason'),
        [
            pytest.param(0.0, 'assigned', id='floor-0.0-pulls-unknown-in'),
            pytest.param(0.5, 'below_floor', id='floor-0.5-rejects-unknown'),
        ],
    )
    def test_similarity_floor_controls_unknown_speaker(
        self,
        speaker_centers: dict[str, NDArray[np.float32]],
        sample_around: Sampler,
        similarity_floor: float,
        expected_unknown_reason: str,
    ) -> None:
        # 雑音を小さくして、既知話者はアンカーと cosine 0.5 以上、未知話者はほぼ 0 になるようにする
        known = sample_around(speaker_centers['a'], 30, 1, 0.15)
        unknown = sample_around(speaker_centers['c'], 30, 3, 0.15)
        anchors = {'a': list(sample_around(speaker_centers['a'], 3, 10, 0.15))}

        result = SpeakerAssignment.assign(np.concatenate([known, unknown]), anchors, similarity_floor=similarity_floor)

        # 話者が 1 人だけだと margin は常に最大なので、未知話者の扱いは類似度の下限だけで決まる
        assert all(assignment.speaker_id == 'a' for assignment in result.assignments[:30])
        assert all(assignment.reason == expected_unknown_reason for assignment in result.assignments[30:])

    def test_competitor_seeds_absorb_unknown_speaker(
        self, speaker_centers: dict[str, NDArray[np.float32]], sample_around: Sampler
    ) -> None:
        segments = np.concatenate(
            [sample_around(speaker_centers['a'], 30, 1, 0.35), sample_around(speaker_centers['c'], 30, 3, 0.35)]
        )
        anchors = {'a': list(sample_around(speaker_centers['a'], 3, 10, 0.35))}

        result = SpeakerAssignment.assign(segments, anchors, competitor_seed_count=2)

        # 競合種は未知話者の区間から選ばれ、その話者の区間は a ではなく競合種 (提案しない) へ流れる
        assert len(result.competitor_seed_indices) >= 1
        assert all(index >= 30 for index in result.competitor_seed_indices)
        assert sum(1 for assignment in result.assignments[30:] if assignment.speaker_id == 'a') <= 3
        assert any(assignment.speaker_id in result.competitor_speaker_ids for assignment in result.assignments[30:])
        # 競合種の区間は競合種の代表のままで、既知の話者 a の擬似アンカーには昇格しない
        assert all(index not in result.pseudo_anchor_indices.get('a', []) for index in result.competitor_seed_indices)

    def test_single_segment_without_anchors_becomes_its_own_competitor(
        self, speaker_centers: dict[str, NDArray[np.float32]]
    ) -> None:
        # 手動アンカーが無く区間が 1 件だけでも、その区間は競合種として自分に投票でき、no_anchor で捨てられない
        result = SpeakerAssignment.assign(np.stack([speaker_centers['a']]), {}, competitor_seed_count=1)

        assert result.competitor_seed_indices == [0]
        assert result.assignments[0].reason == 'assigned'
        assert result.assignments[0].speaker_id in result.competitor_speaker_ids

    def test_competitor_ids_avoid_exact_collision_with_real_speaker_ids(
        self, speaker_centers: dict[str, NDArray[np.float32]], sample_around: Sampler
    ) -> None:
        # 実在の話者 ID が生成される競合種の ID と完全に一致しても、手動アンカーと競合種が同じキーへ混ざらない
        real_speaker_id = f'{COMPETITOR_SPEAKER_PREFIX}0'
        segments = np.concatenate(
            [sample_around(speaker_centers['a'], 10, 1, 0.2), sample_around(speaker_centers['c'], 10, 3, 0.2)]
        )

        result = SpeakerAssignment.assign(segments, {real_speaker_id: [speaker_centers['a']]}, competitor_seed_count=1)

        assert real_speaker_id not in result.competitor_speaker_ids
        assert all(assignment.speaker_id == real_speaker_id for assignment in result.assignments[:10])
        assert all(assignment.speaker_id in result.competitor_speaker_ids for assignment in result.assignments[10:])

    def test_competitor_ids_are_reported_as_a_set_not_a_prefix(
        self, speaker_centers: dict[str, NDArray[np.float32]], sample_around: Sampler
    ) -> None:
        # 実在の話者 ID が競合種の接頭辞で始まっていても、競合種の集合には入らない
        real_speaker_id = f'{COMPETITOR_SPEAKER_PREFIX}real'
        segments = sample_around(speaker_centers['a'], 5, 1, 0.2)

        result = SpeakerAssignment.assign(segments, {real_speaker_id: [speaker_centers['a']]})

        assert all(assignment.speaker_id == real_speaker_id for assignment in result.assignments)
        assert real_speaker_id not in result.competitor_speaker_ids

    def test_segment_between_two_speakers_is_low_margin(self, speaker_centers: dict[str, NDArray[np.float32]]) -> None:
        # a と b のちょうど中間にある区間は、どちらの票も同程度になり margin が低い
        middle = unit((speaker_centers['a'] + speaker_centers['b']).astype(np.float64))

        result = SpeakerAssignment.assign(
            np.stack([middle]), {'a': [speaker_centers['a']], 'b': [speaker_centers['b']]}
        )

        assert result.assignments[0].speaker_id is None
        assert result.assignments[0].reason == 'low_margin'

    def test_no_segments_returns_empty_result(self) -> None:
        result = SpeakerAssignment.assign(np.zeros((0, 8), dtype=np.float32), {'a': [np.ones(8, dtype=np.float32)]})

        assert result.assignments == []
        assert result.pseudo_anchor_indices == {}


class TestSeedCompetitors:
    """`SpeakerAssignment.seed_competitors()` の種の選び方。"""

    def test_picks_far_and_mutually_separated_segments(
        self, speaker_centers: dict[str, NDArray[np.float32]], sample_around: Sampler
    ) -> None:
        segments = np.concatenate(
            [
                sample_around(speaker_centers['a'], 20, 1, 0.2),
                sample_around(speaker_centers['b'], 20, 2, 0.2),
                sample_around(speaker_centers['c'], 20, 3, 0.2),
            ]
        )
        anchors = {'a': [speaker_centers['a']]}

        seeds = SpeakerAssignment.seed_competitors(segments, anchors, count=2)

        # a から遠い b・c の区間から、互いに離れた 2 つ (b と c から 1 つずつ) が選ばれる
        assert len(seeds) == 2
        assert all(index >= 20 for index in seeds)
        assert {index // 20 for index in seeds} == {1, 2}

    def test_returns_empty_when_count_is_zero(self, speaker_centers: dict[str, NDArray[np.float32]]) -> None:
        assert SpeakerAssignment.seed_competitors(np.stack([speaker_centers['a']]), {}, count=0) == []


class TestMergeAdjacentRegions:
    """`SpeakerAssignment.merge_adjacent_regions()` の結合規則。"""

    def test_merges_within_gap_and_keeps_lowest_trust(self) -> None:
        regions = {
            'a': [
                RegionPayload(speaker_id='a', start_sec=0.0, end_sec=1.0, trust='high'),
                RegionPayload(speaker_id='a', start_sec=1.5, end_sec=2.0, trust='mid'),
                RegionPayload(speaker_id='a', start_sec=4.0, end_sec=5.0, trust='high'),
            ]
        }

        merged = SpeakerAssignment.merge_adjacent_regions(regions, blocking_ranges=[])

        assert [(region.start_sec, region.end_sec, region.trust) for region in merged['a']] == [
            (0.0, 2.0, 'mid'),
            (4.0, 5.0, 'high'),
        ]

    def test_does_not_merge_across_blocking_range_or_other_speaker(self) -> None:
        regions = {
            'a': [
                RegionPayload(speaker_id='a', start_sec=0.0, end_sec=1.0),
                RegionPayload(speaker_id='a', start_sec=1.5, end_sec=2.0),
                RegionPayload(speaker_id='a', start_sec=2.5, end_sec=3.0),
            ],
            'b': [RegionPayload(speaker_id='b', start_sec=2.1, end_sec=2.4)],
        }

        merged = SpeakerAssignment.merge_adjacent_regions(regions, blocking_ranges=[(1.1, 1.4)])

        # 0〜1 と 1.5〜2 の間には打ち切り範囲、2〜2.5 の間には b のリージョンがあるので、どれも結合しない
        assert [(region.start_sec, region.end_sec) for region in merged['a']] == [(0.0, 1.0), (1.5, 2.0), (2.5, 3.0)]

    def test_keeps_low_trust_region_separate(self) -> None:
        regions = {
            'a': [
                RegionPayload(speaker_id='a', start_sec=0.0, end_sec=1.0, trust='high'),
                RegionPayload(speaker_id='a', start_sec=1.2, end_sec=2.0, trust='low'),
                RegionPayload(speaker_id='a', start_sec=2.2, end_sec=3.0, trust='low'),
                RegionPayload(speaker_id='a', start_sec=3.2, end_sec=4.0, trust='mid'),
            ]
        }

        merged = SpeakerAssignment.merge_adjacent_regions(regions, blocking_ranges=[])

        # 要確認 (low) の範囲が隣のリージョンへ広がらないよう、low 同士だけを結合する
        assert [(region.start_sec, region.end_sec, region.trust) for region in merged['a']] == [
            (0.0, 1.0, 'high'),
            (1.2, 3.0, 'low'),
            (3.2, 4.0, 'mid'),
        ]


class TestProposeRegionsWithOtherTrack:
    """「その他」トラック (複数の声をまとめた区分) の範囲を、`SpeakerAssignment.propose_regions()` が1人の話者の手本にしないこと。"""

    def test_other_track_is_not_an_anchor_and_masks_its_segments(
        self, monkeypatch: pytest.MonkeyPatch, speaker_centers: dict[str, NDArray[np.float32]]
    ) -> None:
        # ガヤや単独で話すモブをまとめた「その他」トラックが自動検出の要求で種別を失い、1人の話者のアンカーとして投票に入って話者分けを汚していた
        # 0〜7.5 秒は話者 a、8〜9.5 秒と 10〜11.5 秒は「その他」トラックで囲った別々の声 (b と c)
        def voice_at(start_sec: float) -> NDArray[np.float32]:
            if start_sec < 7.9:
                return speaker_centers['a']
            return speaker_centers['b'] if start_sec < 9.9 else speaker_centers['c']

        def fake(
            decision_audio: NDArray[np.float32], start_sec: float, end_sec: float, window_seconds: float = 4.0
        ) -> NDArray[np.float32]:
            return voice_at(start_sec)

        def fake_ranges(decision_audio: NDArray[np.float32], ranges: list[tuple[float, float]]) -> NDArray[np.float32]:
            return np.stack([voice_at(start_sec) for start_sec, _end_sec in ranges], axis=0)

        monkeypatch.setattr(SpeakerAssignment, 'extract_embedding', staticmethod(fake))
        monkeypatch.setattr(SpeakerAssignment, 'embed_ranges', staticmethod(fake_ranges))

        def fake_segments(
            decision_audio: NDArray[np.float32], segments: list[AudioEventSegment]
        ) -> NDArray[np.float32]:
            return np.stack([voice_at(segment.start_sec) for segment in segments], axis=0)

        monkeypatch.setattr(SpeakerAssignment, 'embed_segments', staticmethod(fake_segments))

        segments = [
            AudioEventSegment(event='speech', start_sec=index * 2.0, end_sec=index * 2.0 + 1.5, confidence=1.0)
            for index in range(6)
        ]
        anchors = [
            RegionPayload(speaker_id='a', start_sec=0.0, end_sec=1.5),
            RegionPayload(speaker_id='a', start_sec=2.0, end_sec=3.5),
            RegionPayload(speaker_id='other', start_sec=8.0, end_sec=9.5, speaker_kind='other'),
            RegionPayload(speaker_id='other', start_sec=10.0, end_sec=11.5, speaker_kind='other'),
        ]

        proposal = SpeakerAssignment.propose_regions(
            np.zeros(CLUSTERING_SAMPLE_RATE_HZ * 12, dtype=np.float32), anchors, segments
        )

        # 「その他」トラックには提案せず、その範囲の発話も既知の話者へ提案しない
        assert 'other' not in proposal.regions_by_speaker
        assert [(region.start_sec, region.end_sec) for region in proposal.regions_by_speaker['a']] == [(0.0, 7.5)]

    def test_request_with_only_other_track_has_no_usable_anchor(self) -> None:
        with pytest.raises(ValueError, match='「その他」以外'):
            SpeakerAssignment.propose_regions(
                np.zeros(CLUSTERING_SAMPLE_RATE_HZ * 2, dtype=np.float32),
                [RegionPayload(speaker_id='other', start_sec=0.0, end_sec=1.5, speaker_kind='other')],
                [],
            )
