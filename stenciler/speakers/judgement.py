from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from stenciler.speakers.assignment import AnchorPool, SegmentAssignment, SpeakerAssignment
from stenciler.speakers.boundaries import CutPositionFilter, RangeEmbeddingProvider, SpeechBoundaries


if TYPE_CHECKING:
    from stenciler.speakers.voices import UnknownVoiceMap


@dataclass(frozen=True, slots=True)
class SpeakerVote:
    """区間への最多得票の話者 (投票相手がいなければ None) と、票の差・類似度。"""

    speaker_id: str | None
    margin: float
    similarity: float

    @staticmethod
    def from_assignment(assignment: SegmentAssignment, pool: AnchorPool) -> SpeakerVote:
        """
        全体の投票結果から、採用されなかった区間も最多得票の候補を取得する。

        Args:
            assignment (SegmentAssignment): 区間への全体投票の結果
            pool (AnchorPool): 全体投票で最後に使ったアンカー集合

        Returns:
            SpeakerVote: 区間への投票の候補・票の差・類似度
        """

        if assignment.reason in ('low_margin', 'below_floor'):
            index = assignment.segment_index
            return SpeakerVote(*pool.vote(pool.segment_embeddings[index], index))
        return SpeakerVote(assignment.speaker_id, assignment.margin, assignment.top_similarity)

    def judge(
        self, competitor_ids: frozenset[str], similarity_floor: float, margin_threshold: float
    ) -> JudgedSpeakerVote:
        """
        手本と競合種に同じ下限を課し、票差と類似度の条件をそれぞれ記録する。

        Args:
            competitor_ids (frozenset[str]): 未登録の話者を代表する競合種の ID
            similarity_floor (float): 類似度の下限
            margin_threshold (float): 票の差の下限

        Returns:
            JudgedSpeakerVote: 投票結果と各条件の判定
        """

        return JudgedSpeakerVote(
            vote=self,
            is_competitor=self.speaker_id in competitor_ids,
            is_low_margin=self.margin < margin_threshold,
            is_below_floor=self.similarity < similarity_floor,
        )


@dataclass(frozen=True, slots=True)
class JudgedSpeakerVote:
    """投票の条件と文脈判定の結果。候補の扱いは呼び出し側が決める。"""

    vote: SpeakerVote
    is_competitor: bool
    is_low_margin: bool
    is_below_floor: bool
    is_unknown_voice: bool = False
    is_resolved_by_continuity: bool = False


class SpeakerRegionJudgement:
    """全体の投票後に、1つの音声の中で話者の交代と前後の文脈を判定する。"""

    @staticmethod
    def judge(
        decision_audio: NDArray[np.float32],
        ranges: list[tuple[float, float, int, SpeakerVote]],
        pool: AnchorPool | None,
        competitor_ids: frozenset[str],
        blocking_ranges: list[tuple[float, float]],
        similarity_floor: float,
        margin_threshold: float,
        unknown_voice_map: UnknownVoiceMap | None = None,
        *,
        should_split_at_valleys: bool = True,
        embed_ranges: RangeEmbeddingProvider | None = None,
        can_cut: CutPositionFilter | None = None,
    ) -> tuple[list[tuple[float, float, JudgedSpeakerVote]], int]:
        """
        谷で分けた区間にも全体の投票と同じ条件を課し、前後が同じ話者の短い発話を文脈から決める。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            ranges (list[tuple[float, float, int, SpeakerVote]]): 開始秒・終了秒・全体投票での index・投票結果
            pool (AnchorPool | None): 断片の投票に使うアンカー集合
            competitor_ids (frozenset[str]): 未登録の話者を代表する競合種の ID
            blocking_ranges (list[tuple[float, float]]): 音響イベントなど、文脈の判定を打ち切る範囲
            similarity_floor (float): 類似度の下限
            margin_threshold (float): 票の差の下限
            unknown_voice_map (UnknownVoiceMap | None): 未知の声の判定結果
            should_split_at_valleys (bool): 音量の谷で話者の交代を探すか
            embed_ranges (RangeEmbeddingProvider | None): 谷の分割に使う埋め込みを取得する関数 (省略時は話者埋め込みモデルで推論)
            can_cut (CutPositionFilter | None): 谷で分けてよいかを返す関数 (省略時は投票だけで決める)

        Returns:
            tuple[list[tuple[float, float, JudgedSpeakerVote]], int]: 区間ごとの開始秒・終了秒・判定と、谷で分けた元区間の件数
        """

        judged: list[tuple[float, float, JudgedSpeakerVote]] = []
        split_count = 0
        assigned_ranges: list[tuple[float, float, str]] = []
        tied_indexes: list[int] = []
        continuity_blockers = list(blocking_ranges)
        for start_sec, end_sec, segment_index, whole_vote in ranges:
            # 分割元の区間が擬似アンカーになっていると断片が自己追認するので、全体投票での index を使って除外する
            fragments = (
                SpeechBoundaries.split_at_valleys(
                    decision_audio, start_sec, end_sec, pool, segment_index, embed_ranges=embed_ranges, can_cut=can_cut
                )
                if should_split_at_valleys is True and pool is not None
                else []
            )
            is_split = len(fragments) > 1
            if is_split is True:
                split_count += 1
                pieces = [
                    (start, end, SpeakerVote(speaker_id, margin, similarity))
                    for start, end, speaker_id, margin, similarity in fragments
                ]
            else:
                pieces = [(start_sec, end_sec, whole_vote)]
            for start, end, vote in pieces:
                decision = vote.judge(competitor_ids, similarity_floor, margin_threshold)
                # 区間に現れなかった声の塊は、谷で分けた断片や未割当の区間自身の類似度を補助に判定する
                if unknown_voice_map is not None and vote.speaker_id is not None and decision.is_competitor is False:
                    own_similarity = (
                        vote.similarity if is_split or decision.is_low_margin or decision.is_below_floor else None
                    )
                    decision = replace(
                        decision, is_unknown_voice=unknown_voice_map.is_unknown(start, end, own_similarity)
                    )
                # 文脈の根拠にできるのは、手本に似た既知の声だけ。似ていて票が拮抗した区間だけを拾う
                if (
                    vote.speaker_id is None
                    or decision.is_competitor
                    or decision.is_below_floor
                    or decision.is_unknown_voice
                ):
                    continuity_blockers.append((start, end))
                elif decision.is_low_margin:
                    tied_indexes.append(len(judged))
                else:
                    assigned_ranges.append((start, end, vote.speaker_id))
                judged.append((start, end, decision))

        resolved_ids = SpeakerAssignment.resolve_by_continuity(
            assigned_ranges,
            [(judged[index][0], judged[index][1]) for index in tied_indexes],
            continuity_blockers,
        )
        for index, speaker_id in zip(tied_indexes, resolved_ids, strict=True):
            start, end, decision = judged[index]
            # 両隣と最多得票の候補が同じ場合だけ、同じ話者の文の続きとして扱う
            if speaker_id is not None and speaker_id == decision.vote.speaker_id:
                judged[index] = (start, end, replace(decision, is_resolved_by_continuity=True))
        return judged, split_count
