from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
import torch
from anime_speaker_embedding import AnimeSpeakerEmbedding
from numpy.typing import NDArray

from stenciler import logging
from stenciler.schemas import AudioEventSegment, RegionPayload, RegionTrust


# anime-speaker-embedding が前提とするサンプリングレート (Hz)
# 呼び出し側は音声をこのレートへリサンプリングしてから `SpeakerAssignment` へ渡す必要がある
CLUSTERING_SAMPLE_RATE_HZ = 16000

# anime-speaker-embedding の入力窓 (秒)
# 4秒窓は事前のチューニングで確認された安定値 (短窓は埋め込み精度低下、長窓は窓内に複数話者を含むリスクが上がる)
# 4秒に満たない区間はゼロ詰めして同じ経路に通す。可変長で通すより短い区間の識別が安定する
CLUSTER_WINDOW_SECONDS = 4.0
# 埋め込みをまとめて推論するときの 1 回あたりの件数。4 秒窓 × この件数が GPU / CPU に載る作業量の上限になる
EMBEDDING_BATCH_SIZE = 32

# 同一話者の隣接リージョンを1つへ結合する最大の休止 (秒)
# ユーザーがアノテーションし、学習や参照用データとして書き出す単位は「ひとまとまりの発話」なので、
# 検出器が残響やブレス、語尾の子音で細かく割った区間はこの段階で束ね直す
# 休止がこれ以上あれば別の発話として扱う
REGION_MERGE_MAX_GAP_SECONDS = 1.0

# 話者を決めきれなかった発話区間を、前後の文脈から同じ話者の発話の続きとして引き取る最大の長さ (秒)
# 文頭や文末の短い断片は声の埋め込みが安定せず票が拮抗しやすいが、両隣が同じ話者の発話なら、その話者の文の一部であることが多い
# 長い区間は、まだアンカーのない話者やモブの声である可能性が高いので、文脈だけで既知の話者へ寄せない
CONTINUITY_MAX_FRAGMENT_SECONDS = 2.0

# 人が「その他」トラックで囲った範囲がこの割合以上を占める発話区間は、自動検出の提案の対象から外す
# 半分以上が「その他」の声なら、人がその声を個別の話者に分けないと決めた区間であり、既知の話者へ提案すると人の判断を覆す
OTHER_TRACK_MASK_RATIO = 0.5

# 確信度の低い順を数値で表した対応表
# 断片を結合したリージョンの確信度は、含まれる断片のうち最も低いものへ合わせる
REGION_TRUST_RANK: dict[RegionTrust, int] = {'low': 0, 'mid': 1, 'high': 2}

# ***** 近傍投票による話者割当 *****

# 各区間の話者を決めるときに参照する、アンカーとの cosine 類似度の上位件数
# 話者ごとの平均ベクトル (単一の重心) では同じ話者の演技の振れ幅を潰してしまうため、アンカーを個別に保持し、
# 上位 K 件の類似度を話者ごとに集計して票にする。K は 7 で、アンカーの多い話者が上位を独占しても他話者の票が残る大きさ
ASSIGN_TOP_K = 7

# 割当を採用する最小の margin (1位の票と2位の票の差を1位の票で割った値)
# margin が小さい区間は、別話者の可能性が残る (同時発話・演技の振れ・短すぎる区間) ので提案せず、人の判断に残す
ASSIGN_MARGIN_THRESHOLD = 0.30

# 擬似アンカーの反復回数の上限と、1回の反復で話者ごとに追加する擬似アンカー数の規則
# 手動アンカーが各話者数件しかない状態から、確信度の高い区間を擬似アンカーとして取り込み、演技の幅を段階的に広げる
# 追加数は現アンカー数の ASSIGN_GROWTH_FACTOR 倍 (最低 ASSIGN_MIN_GROWTH 件) までに抑え、誤った区間が一気に自己強化されないようにする
ASSIGN_MAX_ROUNDS = 8
ASSIGN_GROWTH_FACTOR = 2
ASSIGN_MIN_GROWTH = 4

# 割当先アンカーの上位 3 件との cosine の平均に課す絶対下限
# 投票の margin は相対値なので、どの話者にも似ていない区間 (まだアンカーのない話者・モブ) でも既知の話者へ押し込まれる
# 下限を設けると未登場話者の区間を未割当に落とせる。Stenciler の既定は 0.0 (人が確認するので再現率を優先し、未登場話者は人がアンカーを足すことで解消する)
# 学習データの採掘のように純度を優先する用途では 0.4 程度を渡す
ASSIGN_SIMILARITY_FLOOR = 0.0

# 割当の確信度 (trust) を margin から決める閾値
# high は margin が十分大きく安心して採用できる区間、mid は採用したが要確認の区間
ASSIGN_TRUST_HIGH_MARGIN = 0.50

# ***** 競合種 (手動アンカーのない話者の代わりに置く自動の種) *****

# 手動アンカーから遠い (cosine がこの値未満) 区間だけを競合種の候補にする
COMPETITOR_FAR_COSINE = 0.30
# 密度 (半径内の近傍数) を数えるときの cosine の半径
COMPETITOR_DENSITY_RADIUS = 0.50
# 競合種同士は互いにこの cosine 未満まで離す (同じ話者の種を重複して選ばない)
COMPETITOR_MIN_SEPARATION_COSINE = 0.30

# 競合種に付ける話者 ID の接頭辞。提案には出さず、投票の相手としてだけ使う
COMPETITOR_SPEAKER_PREFIX = '__competitor__'

AssignmentReason = Literal['assigned', 'low_margin', 'below_floor', 'no_anchor']


@dataclass(frozen=True)
class SegmentAssignment:
    """
    1つの発話区間に対する話者割当の結果。
    """

    segment_index: int
    # None は未割当 (提案しない)
    speaker_id: str | None
    # 1位の票と2位の票の差を1位の票で割った値。話者が1人しか登録されていないときは 1.0
    margin: float
    # 割当先話者のアンカー上位 3 件との cosine の平均。どの話者にも似ていない区間を見分ける絶対値
    top_similarity: float
    # 未割当の理由。UI やログで「なぜ提案されなかったか」を区別するために持つ
    reason: AssignmentReason


@dataclass(frozen=True)
class SpeakerProposal:
    """
    自動提案の結果一式 (話者ごとの提案区間と、提案しなかった区間の理由ごとの件数)。
    """

    regions_by_speaker: dict[str, list[RegionPayload]]
    # 提案しなかった発話区間 (断片を含む) の理由ごとの件数。理由は AssignmentReason に 'competitor' (未登録の話者の塊に入った) を加えたもの
    unassigned_counts: dict[str, int] = field(default_factory=dict)
    # 提案したが確信度を low に下げて要確認にした発話区間 (断片を含む) の理由ごとの件数
    # 理由は 'unknown_voice' (アンカーのどの話者にも似ていない声の塊に入った) のみ
    review_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class AssignmentResult:
    """
    話者割当の結果一式。
    """

    assignments: list[SegmentAssignment]
    # 擬似アンカーの反復を終えた後の、話者ごとの擬似アンカー (発話区間の index)
    pseudo_anchor_indices: dict[str, list[int]] = field(default_factory=dict)
    # 自動で置いた競合種の発話区間の index
    competitor_seed_indices: list[int] = field(default_factory=list)
    # 競合種として投票に参加した擬似的な話者の ID。手動アンカーの話者 ID と区別して、提案から外す判定に使う
    competitor_speaker_ids: frozenset[str] = field(default_factory=frozenset)


class AnchorPool:
    """
    投票に使うアンカー集合 (手動アンカーの埋め込みと、発話区間の index で表す擬似アンカー) を保持し、1区間ぶんの投票を行う。
    """

    def __init__(
        self,
        segment_embeddings: NDArray[np.float32],
        manual_anchors: dict[str, list[NDArray[np.float32]]],
        pseudo_anchor_indices: dict[str, list[int]],
        fixed_segment_indices: frozenset[int] = frozenset(),
    ) -> None:
        """
        Args:
            segment_embeddings (NDArray[np.float32]): 発話区間ごとの L2 正規化済み埋め込み (区間数 × 次元)
            manual_anchors (dict[str, list[NDArray[np.float32]]]): 話者 ID ごとの手動アンカー埋め込み
            pseudo_anchor_indices (dict[str, list[int]]): 話者 ID ごとの擬似アンカー (発話区間の index)
            fixed_segment_indices (frozenset[int]): 擬似アンカーのうち、投票で自分自身を除外しない区間の index (競合種)
        """

        # 発話区間ごとの L2 正規化済み埋め込み (区間数 × 次元)。擬似アンカーはこの行列の行を指す
        self.segment_embeddings = segment_embeddings
        # 話者 ID の並び。票の配列はこの順に対応する
        self.speaker_ids = sorted(set(manual_anchors) | set(pseudo_anchor_indices))
        rows: list[NDArray[np.float32]] = []
        owners: list[int] = []
        sources: list[int] = []
        for speaker_index, speaker_id in enumerate(self.speaker_ids):
            for vector in manual_anchors.get(speaker_id, []):
                rows.append(vector)
                owners.append(speaker_index)
                # 手動アンカーは区間ではないので除外対象の index を持たない
                sources.append(-1)
            for segment_index in pseudo_anchor_indices.get(speaker_id, []):
                rows.append(segment_embeddings[segment_index])
                owners.append(speaker_index)
                # 競合種はその区間自身を代表にした擬似的な話者なので、自分の票を自分に入れてよい (除外すると区間が 1 件だけの音声で相手を失う)
                sources.append(-1 if segment_index in fixed_segment_indices else segment_index)
        # 全アンカーを1つの行列にまとめ、投票のたびに行列積1回で類似度を出す
        self.matrix = np.stack(rows, axis=0).astype(np.float32) if len(rows) > 0 else np.zeros((0, 1), dtype=np.float32)
        self.owners = np.asarray(owners, dtype=np.int64)
        self.sources = np.asarray(sources, dtype=np.int64)
        # 話者ごとのアンカー数。多い話者ほど上位を独占しやすいので、票は平方根で割って均す
        self.counts = np.bincount(self.owners, minlength=len(self.speaker_ids)).astype(np.float64)

    def vote(self, embedding: NDArray[np.float32], exclude_segment_index: int = -1) -> tuple[str | None, float, float]:
        """
        1つの埋め込みに対して話者の票を集計する。

        Args:
            embedding (NDArray[np.float32]): L2 正規化済みの埋め込み
            exclude_segment_index (int): 自分自身が擬似アンカーになっている場合に除外する区間の index

        Returns:
            tuple[str | None, float, float]: 最多得票の話者 ID (アンカーが1件もなければ None)、margin、上位アンカーとの cosine の平均
        """

        if self.matrix.shape[0] == 0:
            return None, 0.0, 0.0
        similarities = self.matrix @ embedding
        # 自分自身を擬似アンカーとして参照すると自己追認になるので、票から外す
        if exclude_segment_index >= 0:
            similarities = np.where(self.sources == exclude_segment_index, -np.inf, similarities)
        order = np.argsort(similarities)[::-1][:ASSIGN_TOP_K]
        order = order[np.isfinite(similarities[order])]
        if len(order) == 0:
            return None, 0.0, 0.0

        votes = np.zeros(len(self.speaker_ids), dtype=np.float64)
        for anchor_index in order:
            owner = int(self.owners[anchor_index])
            votes[owner] += max(0.0, float(similarities[anchor_index])) / np.sqrt(self.counts[owner])
        ranked = np.argsort(votes)[::-1]
        best = int(ranked[0])
        if votes[best] <= 0.0:
            # どのアンカーとも cosine が負 (誰にも似ていない) 区間は票が立たない。
            # 生の類似度が最大の話者を返し、類似度の絶対下限で未割当に落とせるようにする
            best = int(self.owners[int(np.argmax(similarities))])
            own_similarities = np.sort(similarities[self.owners == best])[::-1]
            own_similarities = own_similarities[np.isfinite(own_similarities)][:3]
            return self.speaker_ids[best], 1.0, float(np.mean(own_similarities))
        # 話者が1人だけなら競合がいないので margin は最大とし、絶対値の下限だけで判定する
        margin = 1.0 if len(ranked) < 2 else float((votes[best] - votes[int(ranked[1])]) / votes[best])
        own_similarities = np.sort(similarities[self.owners == best])[::-1]
        own_similarities = own_similarities[np.isfinite(own_similarities)][:3]
        top_similarity = float(np.mean(own_similarities)) if len(own_similarities) > 0 else 0.0
        return self.speaker_ids[best], margin, top_similarity


class SpeakerAssignment:
    """
    手動アンカーからの近傍投票と擬似アンカーの反復で、発話区間に話者を割り当てる。

    話者ごとの平均ベクトルとの照合や、区間同士の凝集型クラスタリングは、演技の振れが大きい音源で機能しなかった。
    アンカー個々との類似度の上位 K 件を話者ごとに集計する投票なら、同じ話者の異なる演技トーンをアンカーが個別に受け止められる。
    確信度の高い区間を擬似アンカーとして段階的に取り込むことで、各話者数件の手動アンカーから同じ話者の広い演技幅を発見する。
    """

    @staticmethod
    def propose_regions(
        decision_audio: NDArray[np.float32],
        anchor_regions: list[RegionPayload],
        audio_event_segments: list[AudioEventSegment],
        similarity_floor: float = ASSIGN_SIMILARITY_FLOOR,
        competitor_seed_count: int = 0,
        should_flag_unknown_voices: bool = False,
        should_propose_uncertain_segments: bool = True,
    ) -> SpeakerProposal:
        """
        話者ごとの自動選択範囲を提案する。

        発話区間ごとの埋め込みを手動アンカーとの近傍投票で話者に割り当て、確信度の高い区間を擬似アンカーとして反復で取り込む。
        無音を挟まず話者が切り替わる区間は、音量の谷を候補にした分割で話者境界を入れる。
        最後に、同一話者の隣接リージョンをひとまとまりの発話へ結合する。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            anchor_regions (list[RegionPayload]): 話者ごとの手動アンカー (既存の選択範囲)
            audio_event_segments (list[AudioEventSegment]): 音響イベント区間一覧 (発話・歌唱・音楽)
            similarity_floor (float): 割当先アンカー上位 3 件との cosine の平均に課す絶対下限
            competitor_seed_count (int): 手動アンカーのない話者の代わりに置く競合種の数 (0 なら置かない)
            should_flag_unknown_voices (bool): アンカーのどの話者にも似ていない声の塊に入った区間を、提案したまま確信度 low (要確認) にするか。話者ダイアライゼーションモデルを追加で読み込む
            should_propose_uncertain_segments (bool): 票が拮抗したか類似度が下限に届かず話者を決めきれなかった区間のうち、前後の文脈でも決まらないものを、最も票を集めた話者へ確信度 low (要確認) で提案するか。無効にすると提案せず、結合を打ち切る範囲にする

        Returns:
            SpeakerProposal: 話者 ID ごとの提案区間と、提案しなかった区間の理由ごとの件数

        Raises:
            ValueError: 有効なアンカー (終了時刻が開始時刻より後の選択範囲) が1件もない場合
        """

        # 循環 import を避けるため、谷ベースの分割は関数内で読み込む (boundaries は本モジュールの投票を使う)
        from stenciler.speakers.boundaries import SpeechBoundaries

        # 「その他」トラックの範囲は、ガヤや単独で話すモブなど複数の声をまとめた区分なので、1人の声の手本にしない
        # 1人の話者のアンカーとして投票に入れると、違う声どうしが1つの話者として既知の話者と競り合い、割当全体を汚す
        # 「その他」トラックは複数あってよく、範囲が重なることもあるので、重なりを1つにまとめてから使う (同じ時間を二重に数えない)
        other_ranges: list[tuple[float, float]] = []
        for start_sec, end_sec in sorted(
            (region.start_sec, region.end_sec)
            for region in anchor_regions
            if region.speaker_kind == 'other' and region.end_sec > region.start_sec
        ):
            if len(other_ranges) > 0 and start_sec <= other_ranges[-1][1]:
                other_ranges[-1] = (other_ranges[-1][0], max(other_ranges[-1][1], end_sec))
            else:
                other_ranges.append((start_sec, end_sec))
        manual_anchors = SpeakerAssignment.build_manual_anchors(
            decision_audio, [region for region in anchor_regions if region.speaker_kind != 'other']
        )
        if len(manual_anchors) == 0:
            raise ValueError('自動検出に使える選択範囲がありません。「その他」以外の話者の範囲を囲ってください。')

        regions_by_speaker: dict[str, list[RegionPayload]] = {speaker_id: [] for speaker_id in manual_anchors}

        # 話者を割り当てる対象は発話区間だけで、歌唱や音楽の区間は提案しない
        # 保存済みの検出結果と音声が食い違って音声の外にある区間は、ゼロ詰めだけの埋め込みになるので対象にせず、末尾にかかる区間は音声長で切る
        audio_seconds = len(decision_audio) / CLUSTERING_SAMPLE_RATE_HZ
        valid_segments = [
            segment.model_copy(update={'end_sec': min(segment.end_sec, audio_seconds)})
            for segment in audio_event_segments
            if segment.event == 'speech' and segment.end_sec > segment.start_sec and segment.start_sec < audio_seconds
        ]
        # 人が「その他」トラックで囲った範囲が大半を占める発話区間は、人が個別の話者に分けないと決めた声なので、既知の話者へ提案しない
        valid_segments = [
            segment
            for segment in valid_segments
            if sum(
                max(0.0, min(end_sec, segment.end_sec) - max(start_sec, segment.start_sec))
                for start_sec, end_sec in other_ranges
            )
            < (segment.end_sec - segment.start_sec) * OTHER_TRACK_MASK_RATIO
        ]
        if len(valid_segments) == 0:
            logging.info('Cluster skipped. No valid speech segments.')
            return SpeakerProposal(regions_by_speaker=regions_by_speaker)

        # 発話以外のイベントは、隣接リージョンの結合を打ち切る根拠として使う (原音の上では別の場面だから)
        # 「その他」トラックの範囲も、間に別の声があるので結合を打ち切る
        blocking_ranges: list[tuple[float, float]] = [
            *(
                (segment.start_sec, segment.end_sec)
                for segment in audio_event_segments
                if segment.event != 'speech' and segment.end_sec > segment.start_sec
            ),
            *other_ranges,
        ]

        segment_embeddings = SpeakerAssignment.embed_segments(decision_audio, valid_segments)
        result = SpeakerAssignment.assign(
            segment_embeddings,
            manual_anchors,
            similarity_floor=similarity_floor,
            competitor_seed_count=competitor_seed_count,
        )
        pool = AnchorPool(
            segment_embeddings,
            manual_anchors,
            result.pseudo_anchor_indices,
            frozenset(result.competitor_seed_indices),
        )

        # 後から現れるモブのように、区間ごとの投票ではアンカーのどれかへ押し込まれる声を、同じ声の塊の単位で見つける
        # 人が確認する前提の提案なので捨てずに確信度を下げ、検収で見落とさないようにする
        # voices は本モジュールの定数を使うので、循環 import を避けるため関数内で読み込む
        from stenciler.speakers.voices import UnknownVoiceDetection, UnknownVoiceMap

        unknown_voice_map: UnknownVoiceMap | None = None
        if should_flag_unknown_voices is True:
            unknown_voice_map = UnknownVoiceDetection.detect_unknown_voices(
                decision_audio,
                [(segment.start_sec, segment.end_sec) for segment in valid_segments],
                segment_embeddings,
                manual_anchors,
            )

        assigned_count = 0
        unassigned_counts: dict[str, int] = {}
        review_counts: dict[str, int] = {}
        split_segment_count = 0
        # 話者を決めきれなかった区間 (開始秒・終了秒・最も票を集めた話者・理由・最も票を集めた話者との類似度)。全区間を割り当てた後に、前後の文脈で決め直す
        pending_segments: list[tuple[float, float, str | None, str, float]] = []

        def count_unassigned(reason: str) -> None:
            unassigned_counts[reason] = unassigned_counts.get(reason, 0) + 1

        def review_trust(
            start_sec: float, end_sec: float, trust: RegionTrust, own_similarity: float | None = None
        ) -> RegionTrust:
            # 未知の声の塊に入った区間は、投票の確信度にかかわらず要確認にする
            # 谷で分割した断片は、元の区間ではなく断片自身の範囲で判定する (1 つの区間に既知の声と未知の声が並ぶことがある)
            # 断片の声が他に発話区間を持たないときは、断片自身の類似度で判定する
            if unknown_voice_map is None or unknown_voice_map.is_unknown(start_sec, end_sec, own_similarity) is False:
                return trust
            review_counts['unknown_voice'] = review_counts.get('unknown_voice', 0) + 1
            return 'low'

        for assignment, segment in zip(result.assignments, valid_segments, strict=True):
            # 無音を挟まない話者交代は、区間単位の投票では見えないので谷ベースの分割で先に確かめる
            # 分割元の区間が擬似アンカーになっていると断片の投票が自己追認するので、元区間の index を除外して投票する
            fragments = SpeechBoundaries.split_at_valleys(
                decision_audio, segment.start_sec, segment.end_sec, pool, assignment.segment_index
            )
            if len(fragments) > 1:
                split_segment_count += 1
                for (
                    fragment_start_sec,
                    fragment_end_sec,
                    fragment_speaker_id,
                    fragment_margin,
                    fragment_similarity,
                ) in fragments:
                    if fragment_speaker_id is None:
                        fragment_reason: str | None = 'no_anchor'
                    elif fragment_speaker_id in result.competitor_speaker_ids:
                        fragment_reason = 'competitor'
                    elif fragment_margin < ASSIGN_MARGIN_THRESHOLD:
                        fragment_reason = 'low_margin'
                    elif fragment_similarity < similarity_floor:
                        fragment_reason = 'below_floor'
                    else:
                        fragment_reason = None
                    if fragment_reason == 'competitor' or fragment_speaker_id is None:
                        # 未登録の話者の塊に入った断片とアンカーの無い断片は提案せず、結合で隣の話者へ吸収されないよう打ち切り範囲にする
                        blocking_ranges.append((fragment_start_sec, fragment_end_sec))
                        count_unassigned(fragment_reason or 'no_anchor')
                        continue
                    if fragment_reason is not None:
                        # 票が拮抗した断片とどの話者にも似ていない断片は、全区間の割当の後に前後の文脈で決め直す
                        # 票の差は類似度の下限より先に判定されるので、下限に届かない断片は票が拮抗していても「どの話者にも似ていない」として扱う
                        pending_segments.append(
                            (
                                fragment_start_sec,
                                fragment_end_sec,
                                fragment_speaker_id,
                                'below_floor' if fragment_similarity < similarity_floor else fragment_reason,
                                fragment_similarity,
                            )
                        )
                        continue
                    regions_by_speaker[fragment_speaker_id].append(
                        RegionPayload(
                            speaker_id=fragment_speaker_id,
                            start_sec=fragment_start_sec,
                            end_sec=fragment_end_sec,
                            trust=review_trust(
                                fragment_start_sec,
                                fragment_end_sec,
                                SpeakerAssignment.trust_from_margin(fragment_margin),
                                fragment_similarity,
                            ),
                        )
                    )
                    assigned_count += 1
                continue

            if assignment.speaker_id is None and assignment.reason in ('low_margin', 'below_floor'):
                # 票が拮抗した区間とどの話者にも似ていない区間は、全区間の割当の後に前後の文脈で決め直す
                # 文脈でも決まらなければ、最も票を集めた話者へ要確認として提案するので、その話者を投票で求めておく
                best_speaker_id, _margin, best_similarity = pool.vote(
                    segment_embeddings[assignment.segment_index], assignment.segment_index
                )
                # 最も票を集めたのが競合種 (未登録の話者の塊) なら、別の人の声なので既知の話者へ寄せず、提案もしない
                if best_speaker_id is not None and best_speaker_id in result.competitor_speaker_ids:
                    blocking_ranges.append((segment.start_sec, segment.end_sec))
                    count_unassigned('competitor')
                    continue
                # 票の差は類似度の下限より先に判定されるので、下限に届かない区間は票が拮抗していても「どの話者にも似ていない」として扱う
                pending_segments.append(
                    (
                        segment.start_sec,
                        segment.end_sec,
                        best_speaker_id,
                        'below_floor' if assignment.top_similarity < similarity_floor else assignment.reason,
                        best_similarity,
                    )
                )
                continue
            if assignment.speaker_id is None or assignment.speaker_id in result.competitor_speaker_ids:
                # アンカーの無い区間と競合種 (未登録の話者の塊) に入った区間は提案しない。
                # 「その他 (ガヤ)」トラックは人間が聞いて判別不能と判断した音声の置き場であり、
                # 照合ノイズやアンカー不足という機械側の都合で判定できなかった区間を流し込むと、トラックの意味を汚染する
                blocking_ranges.append((segment.start_sec, segment.end_sec))
                count_unassigned('competitor' if assignment.speaker_id is not None else assignment.reason)
                continue
            regions_by_speaker[assignment.speaker_id].append(
                RegionPayload(
                    speaker_id=assignment.speaker_id,
                    start_sec=segment.start_sec,
                    end_sec=segment.end_sec,
                    trust=review_trust(
                        segment.start_sec, segment.end_sec, SpeakerAssignment.trust_from_margin(assignment.margin)
                    ),
                )
            )
            assigned_count += 1

        # 票が拮抗した区間のうち、両隣が同じ話者の発話に挟まれたものは、その話者の文の一部として引き取る
        # 引き取った区間は投票では決まっていないので要確認 (mid) にし、両隣の発話と結合して文を途中で割らない
        # 文脈で決め直すのは票が拮抗した区間だけにする。どの話者にも似ていない区間は別の人の声である根拠があるので、隣の話者へ寄せず、判定の邪魔をする範囲として渡す
        # 後から現れたモブのように、同じ声の塊がどの話者にも似ていない区間も、別の人の声である根拠があるので寄せない
        tied_segments = [
            segment
            for segment in pending_segments
            if segment[3] == 'low_margin'
            and (unknown_voice_map is None or unknown_voice_map.is_unknown(segment[0], segment[1], segment[4]) is False)
        ]
        tied_segment_set = set(tied_segments)
        # 未知の声として確信度 low にした区間は、話者が確定していないので文脈の根拠にせず、判定を打ち切る範囲にする
        resolved_by_continuity = SpeakerAssignment.resolve_by_continuity(
            [
                (region.start_sec, region.end_sec, speaker_id)
                for speaker_id, speaker_regions in regions_by_speaker.items()
                for region in speaker_regions
                if region.trust != 'low'
            ],
            [(segment[0], segment[1]) for segment in tied_segments],
            [
                *blocking_ranges,
                *((segment[0], segment[1]) for segment in pending_segments if segment not in tied_segment_set),
                *(
                    (region.start_sec, region.end_sec)
                    for speaker_regions in regions_by_speaker.values()
                    for region in speaker_regions
                    if region.trust == 'low'
                ),
            ],
        )
        continuity_by_segment = dict(zip(tied_segments, resolved_by_continuity, strict=True))
        for segment in pending_segments:
            start_sec, end_sec, best_speaker_id, reason, best_similarity = segment
            continuity_speaker_id = continuity_by_segment.get(segment)
            # 寄せる先は、票が拮抗したうちの最も票を集めた話者に限る。両隣の話者が拮抗した候補に入っていなければ、別の人の声である
            if continuity_speaker_id is not None and continuity_speaker_id == best_speaker_id:
                regions_by_speaker[continuity_speaker_id].append(
                    RegionPayload(speaker_id=continuity_speaker_id, start_sec=start_sec, end_sec=end_sec, trust='mid')
                )
                review_counts['continuity'] = review_counts.get('continuity', 0) + 1
                continue
            # 文脈でも決まらない区間も、捨てると発話そのものが提案から消え、後から見ても漏れに気づけない
            # 最も票を集めた話者へ確信度 low で提案し、人が聞いて直せるようにする (競合種が1位なら既知の話者へ押し込まない)
            if (
                should_propose_uncertain_segments is True
                and best_speaker_id is not None
                and best_speaker_id in regions_by_speaker
            ):
                regions_by_speaker[best_speaker_id].append(
                    RegionPayload(speaker_id=best_speaker_id, start_sec=start_sec, end_sec=end_sec, trust='low')
                )
                # 未知の声の塊に入った区間は、未知の声として数えて通知の文言を合わせる
                is_unknown_voice = unknown_voice_map is not None and unknown_voice_map.is_unknown(
                    start_sec, end_sec, best_similarity
                )
                review_reason = 'unknown_voice' if is_unknown_voice is True else 'uncertain_speaker'
                review_counts[review_reason] = review_counts.get(review_reason, 0) + 1
                continue
            blocking_ranges.append((start_sec, end_sec))
            count_unassigned(reason)

        merged_regions_by_speaker = SpeakerAssignment.merge_adjacent_regions(regions_by_speaker, blocking_ranges)
        merged_count = sum(len(speaker_regions) for speaker_regions in merged_regions_by_speaker.values())
        logging.info(
            f'Cluster completed. speakers: {len(merged_regions_by_speaker)}, '
            f'pseudo_anchors: {sum(len(v) for v in result.pseudo_anchor_indices.values())}, '
            f'competitor_seeds: {len(result.competitor_seed_indices)}, '
            f'assigned_segments: {assigned_count}, unassigned: {unassigned_counts}, review: {review_counts}, '
            f'split_segments: {split_segment_count}, merged_regions: {merged_count}'
        )
        return SpeakerProposal(
            regions_by_speaker=merged_regions_by_speaker,
            unassigned_counts=unassigned_counts,
            review_counts=review_counts,
        )

    @staticmethod
    def assign(
        segment_embeddings: NDArray[np.float32],
        manual_anchors: dict[str, list[NDArray[np.float32]]],
        similarity_floor: float = ASSIGN_SIMILARITY_FLOOR,
        competitor_seed_count: int = 0,
        margin_threshold: float = ASSIGN_MARGIN_THRESHOLD,
        max_rounds: int = ASSIGN_MAX_ROUNDS,
    ) -> AssignmentResult:
        """
        発話区間の埋め込みを、手動アンカーからの近傍投票と擬似アンカーの反復で話者に割り当てる。

        Args:
            segment_embeddings (NDArray[np.float32]): 発話区間ごとの L2 正規化済み埋め込み (区間数 × 次元)
            manual_anchors (dict[str, list[NDArray[np.float32]]]): 話者 ID ごとの手動アンカー埋め込み
            similarity_floor (float): 割当先アンカー上位 3 件との cosine の平均に課す絶対下限
            competitor_seed_count (int): 競合種の数 (0 なら置かない)
            margin_threshold (float): 割当を採用する最小の margin
            max_rounds (int): 擬似アンカーの反復回数の上限

        Returns:
            AssignmentResult: 区間ごとの割当と、反復後の擬似アンカー、競合種
        """

        if segment_embeddings.ndim != 2 or segment_embeddings.shape[0] == 0:
            return AssignmentResult(assignments=[])

        # 手動アンカーのない話者の代わりに競合種を置く。種は自分自身だけをアンカーに持つ擬似的な話者として投票に参加する
        competitor_seeds = (
            SpeakerAssignment.seed_competitors(segment_embeddings, manual_anchors, competitor_seed_count)
            if competitor_seed_count > 0
            else []
        )
        # 競合種の ID は手動アンカーの話者 ID と同じ名前空間で投票に参加するので、実在の ID と一致しない名前になるまで接尾辞を足す
        seed_pseudo: dict[str, list[int]] = {}
        for order, segment_index in enumerate(competitor_seeds):
            competitor_id = f'{COMPETITOR_SPEAKER_PREFIX}{order}'
            while competitor_id in manual_anchors:
                competitor_id += '_'
            seed_pseudo[competitor_id] = [segment_index]
        competitor_speaker_ids = frozenset(seed_pseudo)
        fixed_segment_indices = frozenset(competitor_seeds)

        def evaluate(pool: AnchorPool) -> list[SegmentAssignment]:
            assignments: list[SegmentAssignment] = []
            for segment_index in range(segment_embeddings.shape[0]):
                speaker_id, margin, top_similarity = pool.vote(segment_embeddings[segment_index], segment_index)
                if speaker_id is None:
                    reason: AssignmentReason = 'no_anchor'
                elif margin < margin_threshold:
                    reason = 'low_margin'
                elif top_similarity < similarity_floor:
                    reason = 'below_floor'
                else:
                    reason = 'assigned'
                assignments.append(
                    SegmentAssignment(
                        segment_index=segment_index,
                        speaker_id=speaker_id if reason == 'assigned' else None,
                        margin=margin,
                        top_similarity=top_similarity,
                        reason=reason,
                    )
                )
            return assignments

        # 反復: 採用できた区間のうち票の高い順に、話者ごとに現アンカー数の 2 倍 (最低 4 件) まで擬似アンカーへ加える
        # 追加数の上限は誤った区間が一気に自己強化されないための歯止めで、アンカー数が変わらなくなったら打ち切る
        pseudo: dict[str, list[int]] = {speaker_id: list(indices) for speaker_id, indices in seed_pseudo.items()}
        for _ in range(max_rounds):
            pool = AnchorPool(segment_embeddings, manual_anchors, pseudo, fixed_segment_indices)
            assignments = evaluate(pool)
            candidates: dict[str, list[tuple[float, int]]] = {}
            for assignment in assignments:
                if assignment.reason != 'assigned' or assignment.speaker_id is None:
                    continue
                # 競合種の区間は競合種の代表のままにし、既知の話者の擬似アンカーへは昇格させない (同じ区間が 2 人の代表になると投票が自己矛盾する)
                if assignment.segment_index in fixed_segment_indices:
                    continue
                candidates.setdefault(assignment.speaker_id, []).append(
                    (assignment.top_similarity, assignment.segment_index)
                )
            next_pseudo: dict[str, list[int]] = {
                speaker_id: list(indices) for speaker_id, indices in seed_pseudo.items()
            }
            for speaker_id, items in candidates.items():
                current_count = len(manual_anchors.get(speaker_id, [])) + len(pseudo.get(speaker_id, []))
                limit = max(current_count * ASSIGN_GROWTH_FACTOR, ASSIGN_MIN_GROWTH)
                items.sort(reverse=True)
                next_pseudo.setdefault(speaker_id, []).extend(index for _, index in items[:limit])
            # 擬似アンカーの集合が入れ替わらなくなったら収束。件数だけを見ると、同じ件数で中身が入れ替わった回で古い集合を返してしまう
            if {k: set(v) for k, v in next_pseudo.items()} == {k: set(v) for k, v in pseudo.items()}:
                break
            pseudo = next_pseudo

        pool = AnchorPool(segment_embeddings, manual_anchors, pseudo, fixed_segment_indices)
        return AssignmentResult(
            assignments=evaluate(pool),
            pseudo_anchor_indices=pseudo,
            competitor_seed_indices=competitor_seeds,
            competitor_speaker_ids=competitor_speaker_ids,
        )

    @staticmethod
    def seed_competitors(
        segment_embeddings: NDArray[np.float32],
        manual_anchors: dict[str, list[NDArray[np.float32]]],
        count: int,
    ) -> list[int]:
        """
        手動アンカーのない話者の代わりに投票の相手として置く競合種を、密度ピークから選ぶ。

        目的の話者だけにアンカーがある状態で投票すると相手がいないので全区間がその話者になる。
        手動アンカーから遠い区間の中で近傍の多い区間を、互いに離して選ぶことで、まだ登録されていない話者の代表を自動で立てる。

        Args:
            segment_embeddings (NDArray[np.float32]): 発話区間ごとの L2 正規化済み埋め込み
            manual_anchors (dict[str, list[NDArray[np.float32]]]): 話者 ID ごとの手動アンカー埋め込み
            count (int): 選ぶ競合種の数

        Returns:
            list[int]: 競合種にする発話区間の index (密度の高い順)
        """

        if count <= 0 or segment_embeddings.shape[0] == 0:
            return []
        anchor_rows = [vector for vectors in manual_anchors.values() for vector in vectors]
        if len(anchor_rows) > 0:
            anchor_similarity = segment_embeddings @ np.stack(anchor_rows, axis=0).T
            far_indices = np.where(anchor_similarity.max(axis=1) < COMPETITOR_FAR_COSINE)[0]
        else:
            far_indices = np.arange(segment_embeddings.shape[0])
        if len(far_indices) == 0:
            return []

        # 手動アンカーから遠い区間の中で、半径内の近傍数が多い順に候補を並べる
        far_embeddings = segment_embeddings[far_indices]
        similarity = far_embeddings @ far_embeddings.T
        density = (similarity >= COMPETITOR_DENSITY_RADIUS).sum(axis=1)
        peaks: list[int] = []
        for local_index in np.argsort(density)[::-1]:
            candidate = int(far_indices[local_index])
            # 既に選んだ種と近い区間は同じ話者の可能性が高いので飛ばす
            if all(
                float(segment_embeddings[candidate] @ segment_embeddings[peak]) < COMPETITOR_MIN_SEPARATION_COSINE
                for peak in peaks
            ):
                peaks.append(candidate)
            if len(peaks) >= count:
                break
        return peaks

    @staticmethod
    def trust_from_margin(margin: float) -> RegionTrust:
        """
        投票の margin から提案リージョンの確信度を決める。

        Args:
            margin (float): 1位の票と2位の票の差を1位の票で割った値

        Returns:
            RegionTrust: high (安心して採用できる) か mid (採用したが要確認)
        """

        return 'high' if margin >= ASSIGN_TRUST_HIGH_MARGIN else 'mid'

    @staticmethod
    def merge_adjacent_regions(
        regions_by_speaker: dict[str, list[RegionPayload]],
        blocking_ranges: list[tuple[float, float]],
    ) -> dict[str, list[RegionPayload]]:
        """
        同一話者の隣接リージョンを、ひとまとまりの発話として結合する。

        検出器が出す区間は残響や語尾の子音、ブレスで細かく途切れやすい一方、ユーザーがアノテーションして書き出す単位はひとまとまりの発話である。
        休止が1秒未満の隣接リージョンは結合するが、その間に別話者のリージョン、発話以外の音響イベント、話者を特定できなかった範囲がある場合は結合しない。
        確信度 low (要確認) のリージョンとそれ以外のリージョンも、要確認の範囲を保つために結合しない。

        Args:
            regions_by_speaker (dict[str, list[RegionPayload]]): 話者 ID ごとの結合前リージョン
            blocking_ranges (list[tuple[float, float]]): 結合を打ち切る範囲 (発話以外のイベントと話者未確定の範囲)

        Returns:
            dict[str, list[RegionPayload]]: 話者 ID ごとの結合後リージョン (時系列順)
        """

        merged_regions_by_speaker: dict[str, list[RegionPayload]] = {}
        for speaker_id, speaker_regions in regions_by_speaker.items():
            # 他話者のリージョンも、間に挟まっていれば別の場面なので結合しない
            speaker_blocking_ranges = [
                *blocking_ranges,
                *[
                    (region.start_sec, region.end_sec)
                    for other_speaker_id, other_regions in regions_by_speaker.items()
                    if other_speaker_id != speaker_id
                    for region in other_regions
                ],
            ]

            merged_regions: list[RegionPayload] = []
            for region in sorted(speaker_regions, key=lambda item: item.start_sec):
                if len(merged_regions) > 0:
                    previous_region = merged_regions[-1]
                    gap_sec = region.start_sec - previous_region.end_sec
                    # 休止が正の長さを持つときだけ、その隙間に結合を打ち切る範囲があるかを見る
                    is_blocked = gap_sec > 0.0 and any(
                        range_start_sec < region.start_sec and range_end_sec > previous_region.end_sec
                        for range_start_sec, range_end_sec in speaker_blocking_ranges
                    )
                    # 確信度 low (未知の声など要確認) の区間とそれ以外の区間は結合しない
                    # 結合すると要確認の範囲がリージョン全体に広がり、どこを聞き直せばよいか分からなくなる
                    is_trust_boundary = (previous_region.trust == 'low') != (region.trust == 'low')
                    if gap_sec < REGION_MERGE_MAX_GAP_SECONDS and is_blocked is False and is_trust_boundary is False:
                        merged_regions[-1] = RegionPayload(
                            speaker_id=speaker_id,
                            start_sec=previous_region.start_sec,
                            end_sec=max(previous_region.end_sec, region.end_sec),
                            # 確信度は結合した断片のうち最も低いものへ合わせ、要確認の断片を高い確信度で隠さない
                            trust=min(previous_region.trust, region.trust, key=lambda trust: REGION_TRUST_RANK[trust]),
                        )
                        continue
                merged_regions.append(region)
            merged_regions_by_speaker[speaker_id] = merged_regions
        return merged_regions_by_speaker

    @staticmethod
    def resolve_by_continuity(
        assigned_ranges: list[tuple[float, float, str]],
        unassigned_ranges: list[tuple[float, float]],
        blocking_ranges: list[tuple[float, float]],
        max_gap_sec: float = REGION_MERGE_MAX_GAP_SECONDS,
        max_fragment_sec: float = CONTINUITY_MAX_FRAGMENT_SECONDS,
    ) -> list[str | None]:
        """
        話者を決めきれなかった区間のうち、両隣が同じ話者の発話に挟まれたものを、その話者の文の一部として決める。

        声の埋め込みだけでは決めきれない文頭や文末の短い断片も、前後が同じ話者の発話で、間に別の話者や発話以外の音が無ければ、その話者の文の続きである。
        捨てると文の途中の言葉が抜け、残った前後の発話もそこで割れてしまう。
        連続する未決定の区間 (休止が上限未満で続くもの) は1つのまとまりとして扱い、まとまりの両隣で判定する。
        片側だけが隣接する区間や、両隣が別の話者の区間は、話者の交代や相槌の可能性があるので決めない。

        Args:
            assigned_ranges (list[tuple[float, float, str]]): 話者が決まった区間 (開始秒・終了秒・話者 ID)
            unassigned_ranges (list[tuple[float, float]]): 話者を決めきれなかった区間 (開始秒・終了秒)
            blocking_ranges (list[tuple[float, float]]): 間にあると同じ発話とみなさない範囲 (発話以外のイベントなど)
            max_gap_sec (float): 同じ発話の続きとみなす最大の休止 (秒)
            max_fragment_sec (float): 引き取る区間の最大の長さ (秒)。これより長い区間を含むまとまりは決めない

        Returns:
            list[str | None]: unassigned_ranges と同じ順の、決めた話者 ID (決めないときは None)
        """

        resolved: list[str | None] = [None] * len(unassigned_ranges)
        order = sorted(range(len(unassigned_ranges)), key=lambda index: unassigned_ranges[index][0])

        def is_blocked(gap_start_sec: float, gap_end_sec: float) -> bool:
            return gap_end_sec > gap_start_sec and any(
                range_start_sec < gap_end_sec and range_end_sec > gap_start_sec
                for range_start_sec, range_end_sec in blocking_ranges
            )

        def has_assigned_between(gap_start_sec: float, gap_end_sec: float) -> bool:
            return any(item[0] < gap_end_sec and item[1] > gap_start_sec for item in assigned_ranges)

        # 休止が上限未満で続く未決定の区間を、1つのまとまりにする
        # 間に話者が決まった区間や打ち切る範囲があれば、それぞれの両隣で判定するために別のまとまりにする
        groups: list[list[int]] = []
        for index in order:
            if len(groups) > 0:
                previous_end_sec = unassigned_ranges[groups[-1][-1]][1]
                start_sec = unassigned_ranges[index][0]
                if (
                    start_sec - previous_end_sec < max_gap_sec
                    and has_assigned_between(previous_end_sec, start_sec) is False
                    and is_blocked(previous_end_sec, start_sec) is False
                ):
                    groups[-1].append(index)
                    continue
            groups.append([index])

        for group in groups:
            group_start_sec = min(unassigned_ranges[index][0] for index in group)
            group_end_sec = max(unassigned_ranges[index][1] for index in group)
            if any(unassigned_ranges[index][1] - unassigned_ranges[index][0] > max_fragment_sec for index in group):
                continue
            previous = max(
                (item for item in assigned_ranges if item[1] <= group_start_sec + 1e-6),
                key=lambda item: item[1],
                default=None,
            )
            following = min(
                (item for item in assigned_ranges if item[0] >= group_end_sec - 1e-6),
                key=lambda item: item[0],
                default=None,
            )
            if previous is None or following is None or previous[2] != following[2]:
                continue
            if group_start_sec - previous[1] >= max_gap_sec or following[0] - group_end_sec >= max_gap_sec:
                continue
            # 前後の発話の間に別の話者の発話が重なっていれば、同時発話か受け答えなので決めない
            if any(
                item[2] != previous[2] and item[0] < following[0] and item[1] > previous[1] for item in assigned_ranges
            ):
                continue
            # 休止の間に発話以外の音があれば、原音の上では別の場面なので決めない
            if is_blocked(previous[1], group_start_sec) or is_blocked(group_end_sec, following[0]):
                continue
            for index in group:
                resolved[index] = previous[2]
        return resolved

    @staticmethod
    def build_manual_anchors(
        decision_audio: NDArray[np.float32],
        anchor_regions: list[RegionPayload],
    ) -> dict[str, list[NDArray[np.float32]]]:
        """
        話者ごとの手動アンカーから、L2 正規化済みの埋め込みベクトル群を作る。

        各アンカーは平均せず個別に保持する。投票がアンカー個々との類似度を集計するので、同一話者でも演技によって埋め込みが変動する幅を1本の平均ベクトルに潰さずに残せる。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            anchor_regions (list[RegionPayload]): 話者ごとの手動アンカー

        Returns:
            dict[str, list[NDArray[np.float32]]]: 話者 ID ごとのアンカー埋め込み群
        """

        audio_seconds = len(decision_audio) / CLUSTERING_SAMPLE_RATE_HZ
        anchors_by_speaker: dict[str, list[NDArray[np.float32]]] = {}
        for region in anchor_regions:
            # 長さが無い範囲と音声の外にある範囲は、ゼロ詰めだけの埋め込みになってしまうのでアンカーにしない
            if region.end_sec <= region.start_sec or region.start_sec >= audio_seconds:
                logging.warning(
                    f'Anchor region is skipped because it has no audio. speaker: {region.speaker_id}, '
                    f'start: {region.start_sec}, end: {region.end_sec}, audio_seconds: {audio_seconds}'
                )
                continue
            anchors_by_speaker.setdefault(region.speaker_id, []).append(
                SpeakerAssignment.extract_embedding(
                    decision_audio, region.start_sec, min(region.end_sec, audio_seconds)
                )
            )
        return anchors_by_speaker

    @staticmethod
    def embed_segments(
        decision_audio: NDArray[np.float32],
        segments: list[AudioEventSegment],
    ) -> NDArray[np.float32]:
        """
        発話区間ごとの埋め込みを一括抽出し、1つの行列にまとめる。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            segments (list[AudioEventSegment]): 発話区間一覧 (長さ0以下の区間は事前に除いておくこと)

        Returns:
            NDArray[np.float32]: セグメント数 × 埋め込み次元の行列
        """

        return SpeakerAssignment.embed_ranges(
            decision_audio, [(segment.start_sec, segment.end_sec) for segment in segments]
        )

    @staticmethod
    def embed_ranges(
        decision_audio: NDArray[np.float32],
        ranges: list[tuple[float, float]],
    ) -> NDArray[np.float32]:
        """
        時刻範囲ごとの埋め込みを一括抽出し、1つの行列にまとめる。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            ranges (list[tuple[float, float]]): 開始秒・終了秒の一覧

        Returns:
            NDArray[np.float32]: 範囲数 × 埋め込み次元の行列 (範囲が空なら 0 × 1)
        """

        if len(ranges) == 0:
            return np.zeros((0, 1), dtype=np.float32)

        # 窓長は全範囲で同じなので、切り出した波形を積んでまとめて推論する (1 件ずつ呼ぶより GPU の往復が減る)
        model = SpeakerAssignment.create_speaker_embedding_model()
        embeddings: list[NDArray[np.float32]] = []
        for batch_start in range(0, len(ranges), EMBEDDING_BATCH_SIZE):
            waveforms = np.stack(
                [
                    SpeakerAssignment.crop_window(decision_audio, start_sec, end_sec)
                    for start_sec, end_sec in ranges[batch_start : batch_start + EMBEDDING_BATCH_SIZE]
                ],
                axis=0,
            )
            batch_tensor = torch.from_numpy(waveforms).to(model.device)
            with torch.inference_mode():
                embedding_tensor = model(batch_tensor).reshape(waveforms.shape[0], -1)
                embedding_tensor = torch.nn.functional.normalize(embedding_tensor, dim=1)
            embeddings.append(embedding_tensor.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(embeddings, axis=0)

    @staticmethod
    def extract_embedding(
        decision_audio: NDArray[np.float32],
        start_sec: float,
        end_sec: float,
        window_seconds: float = CLUSTER_WINDOW_SECONDS,
    ) -> NDArray[np.float32]:
        """
        指定区間から VA embedding を抽出する。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            start_sec (float): 開始時刻
            end_sec (float): 終了時刻
            window_seconds (float): モデルに渡す窓長 (秒)。4秒に満たない区間はゼロ詰めし、長い区間は先頭から窓長ぶんを使う

        Returns:
            NDArray[np.float32]: L2 正規化済み embedding
        """

        model = SpeakerAssignment.create_speaker_embedding_model()
        waveform = SpeakerAssignment.crop_window(decision_audio, start_sec, end_sec, window_seconds)
        batch_tensor = torch.from_numpy(waveform).unsqueeze(0).to(model.device)
        with torch.inference_mode():
            embedding_tensor = model(batch_tensor).squeeze(0).squeeze(0)
            embedding_tensor = torch.nn.functional.normalize(embedding_tensor, dim=0)
        return embedding_tensor.detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def crop_window(
        decision_audio: NDArray[np.float32],
        start_sec: float,
        end_sec: float,
        window_seconds: float = CLUSTER_WINDOW_SECONDS,
    ) -> NDArray[np.float32]:
        """
        指定区間の波形を、モデルに渡す固定長の窓へ切り出す。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            start_sec (float): 開始時刻
            end_sec (float): 終了時刻
            window_seconds (float): 窓長 (秒)。窓に満たない区間はゼロ詰めし、長い区間は先頭から窓長ぶんを使う

        Returns:
            NDArray[np.float32]: 窓長ちょうどの波形
        """

        start_index = max(0, round(start_sec * CLUSTERING_SAMPLE_RATE_HZ))
        end_index = min(len(decision_audio), round(end_sec * CLUSTERING_SAMPLE_RATE_HZ))
        # 指定窓を基準にし、短いアンカーや短い発話区間はゼロ詰めで同じモデル経路に通す
        window_length = round(window_seconds * CLUSTERING_SAMPLE_RATE_HZ)
        waveform = decision_audio[start_index:end_index].astype(np.float32)
        if waveform.shape[0] > window_length:
            waveform = waveform[:window_length]
        if waveform.shape[0] < window_length:
            padded_waveform = np.zeros(window_length, dtype=np.float32)
            padded_waveform[: waveform.shape[0]] = waveform
            waveform = padded_waveform
        return waveform

    @staticmethod
    @lru_cache(maxsize=1)
    def create_speaker_embedding_model() -> AnimeSpeakerEmbedding:
        """
        anime-speaker-embedding の VA 版モデルを初期化する。プロセス内で1回だけ読み込み、以後使い回す。

        Returns:
            AnimeSpeakerEmbedding: 初期化済みモデル
        """

        # このプロジェクトでは話者性のみを捉える VA (Voice Actor) 版を使うため、variant を固定する
        model = AnimeSpeakerEmbedding(variant='va')
        model.eval()
        return model

    @staticmethod
    def release_speaker_embedding_model() -> None:
        """
        キャッシュしている話者埋め込みモデルへの参照を捨て、GPU と CPU のメモリを解放できる状態にする。
        次に埋め込みを取れば改めて読み込まれるので、割当の後に別の大きなモデルを同じ GPU へ載せる呼び出し側が使う。
        """

        SpeakerAssignment.create_speaker_embedding_model.cache_clear()
