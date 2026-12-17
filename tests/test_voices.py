"""
話者ダイアライゼーションの塊単位で未知の声を見つける規則を、合成した確率と埋め込みで検証する。
モデルや音声には依存せず、区間を塊へ振り分ける規則と、塊の平均埋め込みをアンカーと照合する規則だけを固定する。
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from stenciler.speakers.assignment import AudioSamples
from stenciler.speakers.voices import UnknownVoiceDetection, UnknownVoiceMap


Sampler = Callable[[NDArray[np.float32], int, int, float], NDArray[np.float32]]


class TestAssignVoiceClusters:
    """`UnknownVoiceDetection.assign_voice_clusters()` の振り分け規則。"""

    def test_uses_strongest_channel_and_skips_silence(self) -> None:
        # 0〜1 秒はチャンネル 2、1〜2 秒は誰も鳴っていない、2〜3 秒は窓 1 のチャンネル 0
        activity = np.zeros((300, 8), dtype=np.float32)
        activity[0:100, 2] = 0.9
        activity[200:300, 0] = 0.8
        window_indices = np.array([0] * 200 + [1] * 100, dtype=np.int32)

        keys = UnknownVoiceDetection.assign_voice_clusters(
            activity, window_indices, [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
        )

        assert keys == [(0, 2), None, (1, 0)]

    def test_boundary_crossing_range_uses_only_starting_window(self) -> None:
        # 窓 0 ではチャンネル 1 の声が 0.5 秒、窓 1 ではチャンネル 3 の別の声が 2 秒鳴っている
        # 窓をまたいで平均するとチャンネル 3 が勝つが、窓 1 のチャンネル番号は窓 0 とは別の声なので混ぜてはいけない
        activity = np.zeros((300, 8), dtype=np.float32)
        activity[50:100, 1] = 0.9
        activity[100:300, 3] = 0.9
        window_indices = np.array([0] * 100 + [1] * 200, dtype=np.int32)

        assert UnknownVoiceDetection.voice_cluster_of(activity, window_indices, 0.5, 3.0) == (0, 1)


class TestPlanWindows:
    """`UnknownVoiceDetection.plan_windows()` の窓の区切り方。"""

    def test_cuts_at_nearest_silence_so_no_range_crosses_windows(self) -> None:
        # 598〜603 秒の発話が 600 秒の目標位置をまたぐので、その前後の無音のうち目標に近い側で区切る
        ranges = [(590.0, 597.0), (598.0, 603.0), (610.0, 615.0), (1195.0, 1205.0), (1210.0, 1215.0)]

        window_starts = UnknownVoiceDetection.plan_windows(ranges, 1300.0)

        assert window_starts == [0.0, 597.5, 1207.5]
        for start_sec, end_sec in ranges:
            assert all(not (start_sec < cut < end_sec) for cut in window_starts)

    def test_keeps_rest_in_current_window_when_no_silence_follows(self) -> None:
        # 30 秒以降は切れ目なく話し続けているので、最後の無音 (25 秒) で区切ったあとは目標位置の 600 秒でも切らず、残りを 1 つの窓にする
        assert UnknownVoiceDetection.plan_windows([(10.0, 20.0), (30.0, 1300.0)], 1300.0) == [0.0, 25.0]


class TestUnknownVoiceMap:
    """`UnknownVoiceMap.is_unknown()` の判定規則。"""

    def test_supplied_activity_is_judged_with_current_similarity_floor(self) -> None:
        audio = np.zeros(16_000, dtype=np.float32)

        def infer_activity(
            decision_audio: AudioSamples, window_starts: list[float]
        ) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
            assert decision_audio is audio
            assert window_starts == [0.0]
            return np.ones((100, 1), dtype=np.float32), np.zeros(100, dtype=np.int32)

        embeddings = np.array([[0.6, 0.8]], dtype=np.float32)
        anchors = {'a': [np.array([1.0, 0.0], dtype=np.float32)]}
        for floor, is_unknown in [(0.5, False), (0.7, True)]:
            voice_map = UnknownVoiceDetection.detect_unknown_voices(
                audio, [(0.0, 1.0)], embeddings, anchors, floor, infer_speaker_activity=infer_activity
            )
            assert voice_map.is_unknown(0.0, 1.0) is is_unknown

    def test_judges_voice_without_segments_by_its_own_similarity(self) -> None:
        # 0〜1 秒はチャンネル 0 (発話区間を持つ既知の塊)、1〜2 秒はチャンネル 1 (区間の途中で交代しただけで発話区間を持たない声)
        activity = np.zeros((200, 8), dtype=np.float32)
        activity[0:100, 0] = 0.9
        activity[100:200, 1] = 0.9
        voice_map = UnknownVoiceMap(
            activity=activity,
            window_indices=np.zeros(200, dtype=np.int32),
            unknown_clusters=frozenset(),
            clustered_keys=frozenset({(0, 0)}),
            similarity_floor=0.4,
        )

        # 既知の塊に入る範囲は、範囲自身の類似度が低くても塊の判定に従う
        assert voice_map.is_unknown(0.0, 1.0, own_similarity=0.1) is False
        # 発話区間を持たない声は、範囲 1 件だけの塊として範囲自身の類似度で判定する
        assert voice_map.is_unknown(1.0, 2.0, own_similarity=0.1) is True
        assert voice_map.is_unknown(1.0, 2.0, own_similarity=0.6) is False
        # 類似度が分からなければ判定しない
        assert voice_map.is_unknown(1.0, 2.0) is False


class TestFindUnknownClusters:
    """`UnknownVoiceDetection.find_unknown_clusters()` の照合規則。"""

    def test_flags_cluster_unlike_any_anchor_even_when_members_are_noisy(
        self, speaker_centers: dict[str, NDArray[np.float32]], sample_around: Sampler
    ) -> None:
        # 既知の話者 a の塊と、アンカーのない話者 c の塊。1 区間ずつでは雑音が大きいが、塊で平均すると向きがはっきりする
        known = sample_around(speaker_centers['a'], 12, 1, 0.9)
        unknown = sample_around(speaker_centers['c'], 12, 2, 0.9)
        embeddings = np.concatenate([known, unknown])
        keys: list[tuple[int, int] | None] = [(0, 0) if index < 12 else (0, 1) for index in range(24)]
        anchors = {
            'a': list(sample_around(speaker_centers['a'], 3, 3, 0.15)),
            'b': list(sample_around(speaker_centers['b'], 3, 4, 0.15)),
        }

        unknown_clusters = UnknownVoiceDetection.find_unknown_clusters(keys, embeddings, anchors)

        assert unknown_clusters == {(0, 1)}

    def test_ignores_segments_outside_clusters(
        self, speaker_centers: dict[str, NDArray[np.float32]], sample_around: Sampler
    ) -> None:
        # 塊に入らなかった区間 (None) は、どれだけアンカーから遠くても未知の声として数えない
        embeddings = sample_around(speaker_centers['c'], 3, 5, 0.1)
        anchors = {'a': list(sample_around(speaker_centers['a'], 3, 6, 0.1))}

        assert UnknownVoiceDetection.find_unknown_clusters([None, None, None], embeddings, anchors) == set()
