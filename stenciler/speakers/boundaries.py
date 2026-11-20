from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from stenciler.speakers.assignment import (
    ASSIGN_TRUST_HIGH_MARGIN,
    CLUSTERING_SAMPLE_RATE_HZ,
    AnchorPool,
    SpeakerAssignment,
)


type RangeEmbeddingProvider = Callable[[NDArray[np.float32], list[tuple[float, float]]], NDArray[np.float32]]
# 秒を受け取り、その位置で発話を分けてよいかを返す関数。呼び出し側が言語の境界などの知識で、音量の谷だけでは見分けられない切り方を除く
type CutPositionFilter = Callable[[float], bool]

# 音量の谷を探すときの窓の長さ (秒)。検出器のフレーム間隔と同じ 10ms
VALLEY_WINDOW_SECONDS = 0.010
# 窓ごとの RMS を平滑化する幅 (窓数)。50ms の移動平均で残響の揺らぎによる偽の谷を減らす
VALLEY_SMOOTHING_WINDOWS = 5
# 谷とみなす深さ (dB)。局所最小と区間の中央値・前後の山との差、および隣り合う谷を分ける山の高さに使う
# 話者交代の休止は必ずしも深くない (6dB で絞ると交代点の 3 割が候補から漏れた) ので浅めにし、平坦な音量の揺らぎは前後との差で除く
VALLEY_DEPTH_DB = 3.0
# 代表の谷同士の最小間隔 (秒)。最も深い谷を優先し、近くの谷はその谷で分割できないときに試す
VALLEY_MIN_SPACING_SECONDS = 0.3
# 谷の両側に確保する断片の最小長 (秒)。これより短い片は埋め込みが安定しないので分割候補にしない
# 交代点の 4 分の 1〜3 分の 1 は区間の端から 1 秒以内にあるので、1.0 秒にするとそれらを候補から外してしまう
VALLEY_MIN_PIECE_SECONDS = 0.5
# 谷の前後で話者を照合する片の長さ (秒)。1.5 秒は 4 秒窓へのゼロ詰めでも話者を当てられる下限
VALLEY_PROBE_SECONDS = 1.5
# 谷の前後の片の埋め込み同士の cosine がこれ未満なら別話者の可能性がある
# 交代点での前後の片の cosine は中央値 0.15・上位 4 分の 1 で 0.24 なので、0.15 で切ると半分を捨てる
VALLEY_MAX_SAME_SPEAKER_COSINE = 0.35
# 谷の前後の片それぞれの投票 margin がこれ以上のときだけ分割する (区間の割当と同じ基準)
VALLEY_MIN_PIECE_MARGIN = 0.30
# これより短い断片は、票の差が小さければ境目を置かずに隣の長い断片へ含める (秒)
# 谷で分けた 1 秒未満の断片で票の差が小さいものは、断片自身の話者より隣の長い断片の話者であることのほうがずっと多い
VALLEY_SHORT_PIECE_SECONDS = 1.0
# 1つの区間で選ぶ代表の谷の上限。長い区間で谷が多すぎるときは深い順にこの数まで残す
VALLEY_MAX_CANDIDATES = 12


class SpeechBoundaries:
    """
    無音を挟まず話者が切り替わる発話区間を、音量の谷を候補にして話者境界で分割する。

    人が置く境界は RMS の谷にほぼ一致する (ゴールドとの差の中央値 0.04 秒) ので、境界の候補は埋め込みではなく音量から取る。
    谷の前後の片をそれぞれ話者に投票させ、話者が違い・片同士が似ておらず・両方の確信度が十分なときだけ分割する。
    """

    @staticmethod
    def find_valleys(decision_audio: NDArray[np.float32], start_sec: float, end_sec: float) -> list[float]:
        """
        区間内の音量の谷 (話者境界の候補) を秒で返す。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            start_sec (float): 区間の開始秒
            end_sec (float): 区間の終了秒

        Returns:
            list[float]: 谷の時刻 (深い順に最大 VALLEY_MAX_CANDIDATES 件、その後時系列順)
        """

        # 近すぎる谷は、深い順に採った代表の谷に集約する
        spacing_windows = round(VALLEY_MIN_SPACING_SECONDS / VALLEY_WINDOW_SECONDS)
        chosen: list[int] = []
        for _, index in SpeechBoundaries._find_valley_candidates(decision_audio, start_sec, end_sec):
            if all(abs(index - other) >= spacing_windows for other in chosen):
                chosen.append(index)
            if len(chosen) >= VALLEY_MAX_CANDIDATES:
                break
        return sorted(start_sec + index * VALLEY_WINDOW_SECONDS for index in chosen)

    @staticmethod
    def _find_valley_candidates(
        decision_audio: NDArray[np.float32], start_sec: float, end_sec: float
    ) -> list[tuple[float, int]]:
        """
        音量の条件を満たす局所最小を集め、間に十分な山がない谷を1つの底にまとめて深い順に返す。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            start_sec (float): 区間の開始秒
            end_sec (float): 区間の終了秒

        Returns:
            list[tuple[float, int]]: 底の最小音量 (dB) と区間の先頭から数えた候補窓の添字
        """

        window_samples = max(1, round(CLUSTERING_SAMPLE_RATE_HZ * VALLEY_WINDOW_SECONDS))
        start_index = max(0, round(start_sec * CLUSTERING_SAMPLE_RATE_HZ))
        end_index = min(len(decision_audio), round(end_sec * CLUSTERING_SAMPLE_RATE_HZ))
        segment = decision_audio[start_index:end_index]
        window_count = len(segment) // window_samples
        # 両側に最小の片を確保できない短い区間は分割候補を持たない
        min_piece_windows = round(VALLEY_MIN_PIECE_SECONDS / VALLEY_WINDOW_SECONDS)
        if window_count < 2 * min_piece_windows:
            return []

        windowed = segment[: window_count * window_samples].reshape(window_count, window_samples).astype(np.float64)
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(windowed**2, axis=1)) + 1e-9)
        kernel = np.ones(VALLEY_SMOOTHING_WINDOWS) / VALLEY_SMOOTHING_WINDOWS
        smoothed = np.convolve(rms_db, kernel, mode='same')

        # 中央値と前後の山より十分に低い局所最小を時系列順に集める
        threshold = float(np.median(smoothed)) - VALLEY_DEPTH_DB
        spacing_windows = round(VALLEY_MIN_SPACING_SECONDS / VALLEY_WINDOW_SECONDS)
        bottoms: list[tuple[int, int, float, float]] = []
        for index in range(1, window_count - 1):
            level = float(smoothed[index])
            if level > threshold or level > smoothed[index - 1] or level > smoothed[index + 1]:
                continue
            left_peak = float(np.max(smoothed[max(0, index - spacing_windows) : index]))
            right_peak = float(np.max(smoothed[index + 1 : index + 1 + spacing_windows]))
            prominence = min(left_peak, right_peak) - level
            if prominence < VALLEY_DEPTH_DB:
                continue

            # 小さな声の発話も、隣り合う谷の高いほうから十分に上がる山があれば別々の底として残す
            if len(bottoms) > 0:
                bottom_start, previous_index, depth, bottom_prominence = bottoms[-1]
                peak = float(np.max(smoothed[previous_index : index + 1]))
                if peak - max(smoothed[previous_index], level) < VALLEY_DEPTH_DB:
                    # 同じ最小値が並ぶ場合は、前後の山との差がより大きい窓の値を使う
                    if level < depth or (level == depth and prominence > bottom_prominence):
                        depth, bottom_prominence = level, prominence
                    bottoms[-1] = (bottom_start, index, depth, bottom_prominence)
                    continue
            bottoms.append((index, index, level, prominence))

        # 底を残す音量の判定は局所最小で済ませ、分割位置は谷の深さの基準内で中央に寄せる
        candidates: list[tuple[float, int]] = []
        for first_index, last_index, depth, bottom_prominence in bottoms:
            # 最小片長で切り詰めず、端の候補から許容する音量差を超えるまでの低い窓も底に含める
            # 山との差が採用条件をわずかに満たす浅い谷では、余裕の半分だけ中央への移動を許す
            band_width = min(VALLEY_DEPTH_DB, (bottom_prominence - VALLEY_DEPTH_DB) / 2)
            bottom_ceiling = depth + band_width
            bottom_start = max(0, first_index - spacing_windows)
            bottom_end = min(window_count, last_index + spacing_windows + 1)
            left_rises = np.flatnonzero(smoothed[bottom_start:first_index] > bottom_ceiling)
            right_rises = np.flatnonzero(smoothed[last_index + 1 : bottom_end] > bottom_ceiling)
            if len(left_rises) > 0:
                bottom_start += int(left_rises[-1]) + 1
            if len(right_rises) > 0:
                bottom_end = last_index + 1 + int(right_rises[0])

            bottom = smoothed[bottom_start:bottom_end]
            near_minimum = np.flatnonzero(np.abs(bottom - depth) <= band_width)
            # 語尾や残響が片側に伸びても、低い窓の範囲の中央から平滑化幅の半分までに位置を寄せる
            bottom_center = (len(bottom) - 1) / 2
            quiet_center = (near_minimum[0] + near_minimum[-1]) / 2
            half_smoothing = VALLEY_SMOOTHING_WINDOWS / 2
            center = max(quiet_center - half_smoothing, min(bottom_center, quiet_center + half_smoothing))
            index = int(bottom_start + near_minimum[np.argmin(np.abs(near_minimum - center))])
            # 底の中央を端から押し戻さず、選んだ位置で左右とも最小片長を満たす谷だけを返す
            if min(index, window_count - index) >= min_piece_windows:
                candidates.append((depth, index))
        return sorted(candidates)

    @staticmethod
    def _find_nearby_valleys(
        decision_audio: NDArray[np.float32], start_sec: float, end_sec: float, valleys: list[float]
    ) -> dict[float, list[float]]:
        """
        間引かれた谷を、間引く原因となった最も深い谷ごとに求める。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            start_sec (float): 区間の開始秒
            end_sec (float): 区間の終了秒
            valleys (list[float]): 間引き後に残った谷の時刻

        Returns:
            dict[float, list[float]]: 残った谷ごとに、間引かれた近くの谷の時刻を深い順に並べたもの
        """

        spacing_windows = round(VALLEY_MIN_SPACING_SECONDS / VALLEY_WINDOW_SECONDS)
        nearby = {valley_sec: [] for valley_sec in valleys}
        chosen: list[tuple[int, float]] = []
        # 深い順にたどり、先に選ばれた近くの谷へ所属させる。複数の谷の近くにある場合も所属先は1つにする
        for _, index in SpeechBoundaries._find_valley_candidates(decision_audio, start_sec, end_sec):
            valley_sec = start_sec + index * VALLEY_WINDOW_SECONDS
            if valley_sec in nearby:
                chosen.append((index, valley_sec))
                continue
            for chosen_index, chosen_sec in chosen:
                if abs(index - chosen_index) < spacing_windows:
                    nearby[chosen_sec].append(valley_sec)
                    break
        return nearby

    @staticmethod
    def split_at_valleys(
        decision_audio: NDArray[np.float32],
        start_sec: float,
        end_sec: float,
        pool: AnchorPool,
        exclude_segment_index: int = -1,
        *,
        embed_ranges: RangeEmbeddingProvider | None = None,
        can_cut: CutPositionFilter | None = None,
    ) -> list[tuple[float, float, str | None, float, float]]:
        """
        発話区間を、話者が切り替わる谷で分割する。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            start_sec (float): 区間の開始秒
            end_sec (float): 区間の終了秒
            pool (AnchorPool): 話者の投票に使うアンカー集合
            exclude_segment_index (int): この区間自身が擬似アンカーになっている場合に投票から除外する区間の index
            embed_ranges (RangeEmbeddingProvider | None): 区間の埋め込みを取得する関数 (省略時は話者埋め込みモデルで推論)
            can_cut (CutPositionFilter | None): 話者交代の谷で分けてよいかを返す関数 (省略時は投票だけで決める)

        Returns:
            list[tuple[float, float, str | None, float, float]]: 分割後の断片 (開始秒、終了秒、話者 ID または None、margin、上位アンカーとの cosine の平均)。分割しない場合は空
        """

        if embed_ranges is None:
            embed_ranges = SpeakerAssignment.embed_ranges
        valleys = SpeechBoundaries.find_valleys(decision_audio, start_sec, end_sec)
        if len(valleys) == 0:
            return []

        def CanSplit(valley_sec: float, last_cut_sec: float) -> bool:
            """
            片の長さと話者交代を確認し、呼び出し側もこの谷での分割を許可するかを返す。

            Args:
                valley_sec (float): 調べる谷の時刻
                last_cut_sec (float): 直前に確定した分割位置 (最初の谷では区間の開始時刻)

            Returns:
                bool: この谷で分割できるなら True
            """

            # 直前の分割位置から最小の片の長さを確保できない谷は飛ばす
            if valley_sec - last_cut_sec < VALLEY_MIN_PIECE_SECONDS or end_sec - valley_sec < VALLEY_MIN_PIECE_SECONDS:
                return False
            # 前後の片は直前の分割位置に依存するので谷ごとに順に決めるが、片の対は 1 回の推論にまとめる
            left, right = embed_ranges(
                decision_audio,
                [
                    (max(last_cut_sec, valley_sec - VALLEY_PROBE_SECONDS), valley_sec),
                    (valley_sec, min(end_sec, valley_sec + VALLEY_PROBE_SECONDS)),
                ],
            )
            left_speaker, left_margin, _ = pool.vote(left, exclude_segment_index)
            right_speaker, right_margin, _ = pool.vote(right, exclude_segment_index)
            # 前後の片で話者が違い、片同士も似ておらず、両方の確信度が十分なときだけ交代とみなす
            has_speaker_change = (
                left_speaker is not None
                and right_speaker is not None
                and left_speaker != right_speaker
                and float(left @ right) < VALLEY_MAX_SAME_SPEAKER_COSINE
                and left_margin >= VALLEY_MIN_PIECE_MARGIN
                and right_margin >= VALLEY_MIN_PIECE_MARGIN
            )
            # 語の境界の照合には書き起こしが必要なことがあるので、投票で交代した谷だけを渡す
            return has_speaker_change and (can_cut is None or can_cut(valley_sec))

        cut_points: list[float] = []
        last_cut_sec = start_sec
        nearby_valleys: dict[float, list[float]] | None = None
        for valley_sec in valleys:
            # 片の長さ・話者の投票・呼び出し側の判定のどれで見送っても、近くの谷を同じ条件で試す
            if CanSplit(valley_sec, last_cut_sec) is False:
                # 近くの谷は必要になったときに復元し、同じ区間内で再利用する
                if nearby_valleys is None:
                    nearby_valleys = SpeechBoundaries._find_nearby_valleys(decision_audio, start_sec, end_sec, valleys)
                for nearby_sec in nearby_valleys[valley_sec]:
                    if CanSplit(nearby_sec, last_cut_sec) is True:
                        valley_sec = nearby_sec
                        break
                else:
                    continue
            cut_points.append(valley_sec)
            last_cut_sec = valley_sec
        if len(cut_points) == 0:
            return []

        # 分割後の各断片を改めて投票にかけ、断片ごとの話者と確信度を決める
        # 類似度の絶対値も返し、呼び出し側が区間単位の割当と同じ下限を断片にも課せるようにする
        fragments: list[tuple[float, float, str | None, float, float]] = []
        bounds = [start_sec, *cut_points, end_sec]
        fragment_ranges = list(itertools.pairwise(bounds))
        fragment_embeddings = embed_ranges(decision_audio, fragment_ranges)
        for (fragment_start_sec, fragment_end_sec), embedding in zip(fragment_ranges, fragment_embeddings, strict=True):
            speaker_id, margin, top_similarity = pool.vote(embedding, exclude_segment_index)
            fragments.append((fragment_start_sec, fragment_end_sec, speaker_id, margin, top_similarity))

        # 短い断片で票の差が小さいものは、境目を置かずに隣の長い断片へ含め、含めた断片を改めて投票にかける
        # 短い断片は埋め込みが安定せず、語尾や語頭の息で別の話者の票を集めやすい。票の差が大きい (確信度 high の) 断片は、短い相槌の交代として残す
        while len(fragments) > 1:
            candidates: list[tuple[float, int, int]] = []
            for index, (fragment_start_sec, fragment_end_sec, speaker_id, margin, _similarity) in enumerate(fragments):
                duration_sec = fragment_end_sec - fragment_start_sec
                if duration_sec >= VALLEY_SHORT_PIECE_SECONDS or margin >= ASSIGN_TRUST_HIGH_MARGIN:
                    continue
                neighbor_indexes = [neighbor for neighbor in (index - 1, index + 1) if 0 <= neighbor < len(fragments)]
                # 隣のどちらかが同じ話者なら、その話者の文の続きなので、別の話者の断片へは含めない
                if any(fragments[neighbor][2] == speaker_id for neighbor in neighbor_indexes):
                    continue
                neighbor_index = max(
                    neighbor_indexes, key=lambda neighbor: fragments[neighbor][1] - fragments[neighbor][0]
                )
                neighbor = fragments[neighbor_index]
                if neighbor[1] - neighbor[0] <= duration_sec:
                    continue
                candidates.append((margin, index, neighbor_index))
            if len(candidates) == 0:
                break
            # 最も票の差が小さい断片から1つずつ含める (含めた結果で隣の断片の話者と票が変わるため)
            _margin, index, neighbor_index = min(candidates)
            merged_start_sec = min(fragments[index][0], fragments[neighbor_index][0])
            merged_end_sec = max(fragments[index][1], fragments[neighbor_index][1])
            merged_embedding = embed_ranges(decision_audio, [(merged_start_sec, merged_end_sec)])[0]
            speaker_id, margin, top_similarity = pool.vote(merged_embedding, exclude_segment_index)
            first_index = min(index, neighbor_index)
            fragments[first_index : first_index + 2] = [
                (merged_start_sec, merged_end_sec, speaker_id, margin, top_similarity)
            ]
        if len(fragments) < 2:
            return []
        return fragments
