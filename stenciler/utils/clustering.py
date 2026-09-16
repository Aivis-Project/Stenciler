from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from anime_speaker_embedding import AnimeSpeakerEmbedding
from numpy.typing import NDArray
from sklearn.cluster import AgglomerativeClustering

from stenciler import logging
from stenciler.schemas import AudioEventSegment, RegionPayload, RegionTrust


# anime-speaker-embedding が前提とするサンプリングレート (Hz)
# 呼び出し側は音声をこのレートへリサンプリングしてから `SpeakerClustering` へ渡す必要がある
CLUSTERING_SAMPLE_RATE_HZ = 16000

# anime-speaker-embedding の入力窓 (秒)
# 4秒窓は事前のチューニングで確認された安定値 (短窓は埋め込み精度低下、長窓は窓内に複数話者を含むリスクが上がる)
CLUSTER_WINDOW_SECONDS = 4.0

# AHC (Agglomerative Hierarchical Clustering) の距離閾値
# average linkage・cosine 距離の組み合わせが、他方式 (complete linkage・KNN-Louvain・HDBSCAN・two_stage) より安定した結果を得やすいため採用する。
# 特に HDBSCAN は短い窓のノイズで密度が崩れ、複数話者をまたいでクラスタが激減する問題があるため採用しない。
# ただしクリーン音声での基準値 (0.70) に対し、音源分離後の音声では cosine スケールが 0.1〜0.5 に縮む傾向があるため、Stenciler ではやや小さめの 0.65 を採用する
CLUSTER_AHC_DISTANCE_THRESHOLD = 0.65

# 話者クラスタ → 話者の最終割当に使う最低 cosine 類似度
# 以前は 0.52 という閾値を使っていたが、クリーン音声を前提にした値であり音源分離後の音声には厳しすぎた。
# 実運用の音声では max-cos が 0.40 を下回るとほぼ別話者と判定できるため、そのすぐ手前を安全域として採用する。
# アンカー誘導型の設計なので、「未確定の話者クラスタは割り当てしない」ほうが安全 (人間が後で手動で拾える)
CLUSTER_ASSIGN_MIN_COSINE = 0.40

# AHC をスキップするセグメント数の下限 (これ未満は AHC を回さず 1セグメント=1クラスタとして扱う)
# sklearn の AgglomerativeClustering は n_samples<2 で例外を出すので退避経路として用意する
CLUSTER_AHC_MIN_SEGMENTS = 2

# 同一話者の隣接リージョンを1つへ結合する最大の休止 (秒)
# ユーザーがアノテーションし、学習や参照用データとして書き出す単位は「ひとまとまりの発話」なので、
# 検出器が残響やブレス、語尾の子音で細かく割った区間はこの段階で束ね直す。
# 休止がこれ以上あれば別の発話として扱う
REGION_MERGE_MAX_GAP_SECONDS = 1.0

# 確信度の低い順を数値で表した対応表
# 断片を結合したリージョンの確信度は、含まれる断片のうち最も低いものへ合わせる
REGION_TRUST_RANK: dict[RegionTrust, int] = {'low': 0, 'mid': 1, 'high': 2}

# ***** 混合区間の分割照合 (無音を挟まず話者が切り替わる発話区間の検出・分割) *****

# 分割候補判定より短いセグメントは、そもそも半マルコフ Viterbi による復号の対象にしない
# 2秒を下回ると、短い窓を使っても状態変化を検出できるだけの窓数を確保できない
# 短い音声をゼロ詰めして通しても埋め込みの信頼性が大きく落ちるだけで、「境界なし」の証拠にはならない。
# 話者が直列に入れ替わる短い区間は 2〜3秒台になりやすく、下限が 3.0秒だと分割対象から外れやすい
CLUSTER_SPLIT_MIN_DECODABLE_SEGMENT_SECONDS = 2.0

# 適応窓長の下限 (秒)。短いセグメントでは粗探索の窓長をセグメント長の半分まで縮め、最低でもこの窓長は確保する
# 1.5秒窓は 3秒窓より照合ノイズが増えるが、Viterbi の遷移ペナルティと確信度の保守的な付与で誤提案を抑えられる
CLUSTER_SPLIT_MIN_WINDOW_SECONDS = 1.5

# セグメント長がこの秒数以上なら、左右窓の変化検知に関わらず分割候補にする
# 初期値
# 長尺セグメントほど中央付近で両端窓に映らない交代が紛れ込む余地が増えるため、変化の兆候が薄くても保険として復号にかける
CLUSTER_SPLIT_LONG_SEGMENT_SECONDS = 4.0

# 分割候補の判定に使う、セグメント左端・右端窓の長さ (秒) と cosine 距離の閾値
# 話者クラスタの平均ベクトルで判定すると、明瞭な話者のクラスタに混ざった短い混合区間の変化が平均に埋もれて見逃されるため、分割候補かどうかは区間自身の左右窓の比較で判定する。
# 音源分離後の音声は cosine スケールが 0.1〜0.5 に縮む傾向 (CLUSTER_AHC_DISTANCE_THRESHOLD のコメント参照) を踏まえ、そのレンジの中央付近を採る
CLUSTER_SPLIT_CHANGE_PROBE_WINDOW_SECONDS = 1.75
CLUSTER_SPLIT_CHANGE_PROBE_COSINE_DISTANCE_THRESHOLD = 0.30

# 分割照合 (粗探索) のスライド窓長・ホップ長 (秒)
# anime-speaker-embedding は 3秒程度の窓長で安定した埋め込みを得られる
# ホップは窓の 1/6 で、境界の見落としを抑える
CLUSTER_SPLIT_WINDOW_SECONDS = 3.0
CLUSTER_SPLIT_HOP_SECONDS = 0.5

# 境界精密化 (細探索) のスライド窓長・ホップ長・探索範囲 (秒)
# 粗探索で見つかった切り替わり候補の ±1秒だけを再照合し、境界を詰める。
# 窓長は探索範囲 (2秒) より必ず短い 1.5秒とする
# 探索範囲と同じ長さの窓では、スライドしても窓が1つしか作れず、精密化が一度も機能しない。
# それでも境界精度は ±数百ms 程度なので、提案は下書きの位置づけとする
CLUSTER_SPLIT_REFINE_WINDOW_SECONDS = 1.5
CLUSTER_SPLIT_REFINE_HOP_SECONDS = 0.1
CLUSTER_SPLIT_REFINE_RANGE_SECONDS = 1.0

# 精密化した境界列の単調性を守るために強制する最小間隔 (秒)
# 隣接する境界候補の細探索は独立に行うため、まれに順序が前後しうる。
# 細探索の分解能 (0.1秒ホップ) と同じ粒度で直前の境界より確実に後ろになるよう強制し、断片の重複・逆転が生じない単調な境界列を保証する
CLUSTER_SPLIT_MIN_FRAGMENT_SECONDS = 0.1

# Viterbi (半マルコフ動的計画法) の状態遷移ペナルティと最小継続窓数
# ペナルティは窓ごとの発生コスト (1 - cosine) と同じスケールで、単発のノイズ的な逆転では乗り換えないだけの重みを持たせる。
# 過分割を抑える安全側の重みとして 0.15 を採用する
# 最小継続窓数はホップ 0.5秒基準で「最低でも1ホップ分は同じ状態が続く」ことを構造的に保証する下限
CLUSTER_SPLIT_TRANSITION_PENALTY = 0.15
CLUSTER_SPLIT_MIN_RUN_WINDOWS = 2

# unknown 状態 (どの話者にも十分似ていない) の発生コスト
# cosine 0.40 相当の窓から unknown を選ぶ水準を目安にした値
# これより低くすると既知話者へ割り当てるべき窓まで unknown へ流れやすくなる
CLUSTER_SPLIT_UNKNOWN_EMISSION_COST = 0.55

# 話者クラスタの割当を Viterbi の事前重みとして使うときのコスト割引
# 初期値
# クラスタ単位の判断には一定の情報価値があるが、初期状態として固定すると真の優勢話者が別に居ても乗り換えられなくなるため、他候補が上回れる程度の小さな割引に絞る
CLUSTER_SPLIT_CLUSTER_PRIOR_BONUS = 0.05

# 確信度 3 段階 (trust tier) の margin 閾値
# 初期値
# margin は「採用した状態を禁止して再復号したコスト」と「最良系列のコスト」の差をラン長で正規化した値で、発生コストの定義 (1 - cosine) から cosine 差分と同じスケールになる。
# high は margin が十分大きく安心して採用できる断片、mid は要確認、どちらにも届かない場合は low (拮抗のまま = 同時発話の可能性) として扱う
CLUSTER_SPLIT_TRUST_HIGH_MARGIN = 0.15
CLUSTER_SPLIT_TRUST_MID_MARGIN = 0.05


@dataclass(frozen=True)
class _SegmentFragment:
    """
    分割照合で得た、1つの発話区間内の断片。
    """

    start_sec: float
    end_sec: float
    # None は unknown 状態 (どの話者にも十分似ていない = 話者を特定できなかった) を表す
    speaker_id: str | None
    trust: RegionTrust


class SpeakerClustering:
    """
    話者クラスタリングと、無音を挟まない混合セグメントの分割照合を担う。
    """

    @staticmethod
    def propose_regions(
        decision_audio: NDArray[np.float32],
        anchor_regions: list[RegionPayload],
        audio_event_segments: list[AudioEventSegment],
    ) -> dict[str, list[RegionPayload]]:
        """
        話者ごとの自動選択範囲を提案する。

        anime-speaker-embedding の埋め込みと AHC で発話区間を話者クラスタにまとめたうえで、各クラスタの代表ベクトルと話者アンカーの最大 cosine 類似度から割当先候補を決める。
        さらに、無音を挟まず話者が切り替わる混合区間を区間単独の特徴から検出し、半マルコフ Viterbi で分割・確信度付けまで行う。
        同一話者の異なる演技トーンが分散して別話者に飛ぶことを防ぎつつ、少数のアンカーから同じ話者のより広い演技幅を発見できる。
        最後に、同一話者の隣接リージョンをひとまとまりの発話へ結合する。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            anchor_regions (list[RegionPayload]): 話者ごとの手動アンカー (既存の選択範囲)
            audio_event_segments (list[AudioEventSegment]): 音響イベント区間一覧 (発話・歌唱・音楽)

        Returns:
            dict[str, list[RegionPayload]]: 話者 ID ごとの提案区間

        Raises:
            ValueError: 有効なアンカー (終了時刻が開始時刻より後の選択範囲) が1件もない場合
        """

        anchors_by_speaker = SpeakerClustering._build_anchors_by_speaker(decision_audio, anchor_regions)
        if len(anchors_by_speaker) == 0:
            raise ValueError('自動検出に使える選択範囲がありません。')

        regions_by_speaker: dict[str, list[RegionPayload]] = {speaker_id: [] for speaker_id in anchors_by_speaker}

        # 話者を割り当てる対象は発話区間だけで、歌唱や音楽の区間は提案しない
        valid_segments = [
            segment
            for segment in audio_event_segments
            if segment.event == 'speech' and segment.end_sec > segment.start_sec
        ]
        if len(valid_segments) == 0:
            logging.info('Cluster skipped. No valid speech segments.')
            return regions_by_speaker

        # 発話以外のイベントは、隣接リージョンの結合を打ち切る根拠として使う (原音の上では別の場面だから)
        blocking_ranges: list[tuple[float, float]] = [
            (segment.start_sec, segment.end_sec)
            for segment in audio_event_segments
            if segment.event != 'speech' and segment.end_sec > segment.start_sec
        ]

        segment_embeddings = SpeakerClustering._extract_segment_embeddings(decision_audio, valid_segments)

        # 同じ話者の演技トーンが少しずつ違う複数区間を、AHC でまとめて1つの話者クラスタとして扱う。
        # こうすることで、後段の話者割当が「区間単独 vs アンカー」ではなく「クラスタ全体 vs アンカー」になり、演技の振れ幅による誤割当を大きく減らせる
        cluster_labels = SpeakerClustering._run_ahc(segment_embeddings)
        unique_clusters = np.unique(cluster_labels)

        assigned_count = 0
        rejected_count = 0
        split_segment_count = 0
        for cluster_label in unique_clusters:
            member_indices = np.where(cluster_labels == cluster_label)[0]

            # クラスタ代表 = クラスタ内 embeddings の平均 → L2 normalize
            # 平均にすると外れ値の影響が薄まり、アンカーとの cosine 比較が安定する
            cluster_centroid = SpeakerClustering._l2_normalize(np.mean(segment_embeddings[member_indices], axis=0))

            # anchors_by_speaker は上で空でないことを確認済みなので、speaker_scores も必ず1件以上持つ。
            # このクラスタ代表は、Viterbi 復号の事前重みと分割対象外区間の足切り判定にだけ使い、分割候補区間の初期状態としては固定しない (固定すると、より強い競合話者が現れても乗り換えられなくなるため)
            speaker_scores = SpeakerClustering._compute_speaker_scores(cluster_centroid, anchors_by_speaker)
            best_speaker_id = max(speaker_scores, key=lambda speaker_id: speaker_scores[speaker_id])
            best_cosine = speaker_scores[best_speaker_id]

            for member_index in member_indices:
                segment = valid_segments[int(member_index)]

                is_split_candidate = SpeakerClustering._is_segment_split_candidate(
                    decision_audio, segment, anchors_by_speaker
                )
                if is_split_candidate is False:
                    # 分割候補でない区間だけ、クラスタの cosine 閾値で足切りする。
                    # 分割候補は Viterbi の unknown 状態が同じ役割を果たすため、ここで足切りすると「クラスタ全体の代表が閾値未満だと分割照合へ一切進めない」問題が生じる
                    if best_cosine < CLUSTER_ASSIGN_MIN_COSINE:
                        # 話者を特定できなかった範囲も、結合で暗黙に隣の話者へ吸収させないため結合の打ち切り対象にする
                        blocking_ranges.append((segment.start_sec, segment.end_sec))
                        rejected_count += 1
                        continue
                    regions_by_speaker[best_speaker_id].append(
                        RegionPayload(speaker_id=best_speaker_id, start_sec=segment.start_sec, end_sec=segment.end_sec)
                    )
                    assigned_count += 1
                    continue

                split_segment_count += 1
                fragments = SpeakerClustering._decode_segment_speaker_sequence(
                    decision_audio, segment, anchors_by_speaker, best_speaker_id
                )
                for fragment in fragments:
                    if fragment.speaker_id is None:
                        # unknown 状態 (どの話者にも十分似ていない) の断片は提案しない。
                        # 「その他 (ガヤ)」トラックは人間が聞いて判別不能と判断した音声の置き場であり、
                        # 照合ノイズやアンカー不足という機械側の都合で判定できなかっただけの断片を
                        # 流し込むと、トラックの意味とオーバーラップ判定の正しさを汚染してしまう
                        blocking_ranges.append((fragment.start_sec, fragment.end_sec))
                        rejected_count += 1
                        continue
                    regions_by_speaker[fragment.speaker_id].append(
                        RegionPayload(
                            speaker_id=fragment.speaker_id,
                            start_sec=fragment.start_sec,
                            end_sec=fragment.end_sec,
                            trust=fragment.trust,
                        )
                    )
                    assigned_count += 1

        merged_regions_by_speaker = SpeakerClustering._merge_adjacent_regions(regions_by_speaker, blocking_ranges)
        merged_count = sum(len(speaker_regions) for speaker_regions in merged_regions_by_speaker.values())

        logging.info(
            f'Cluster completed. speakers: {len(merged_regions_by_speaker)}, '
            f'speaker_clusters: {len(unique_clusters)}, '
            f'assigned_segments: {assigned_count}, rejected_segments: {rejected_count}, '
            f'split_candidate_segments: {split_segment_count}, merged_regions: {merged_count}'
        )
        return merged_regions_by_speaker

    @staticmethod
    def _merge_adjacent_regions(
        regions_by_speaker: dict[str, list[RegionPayload]],
        blocking_ranges: list[tuple[float, float]],
    ) -> dict[str, list[RegionPayload]]:
        """
        同一話者の隣接リージョンを、ひとまとまりの発話として結合する。

        検出器が出す区間は残響や語尾の子音、ブレスで細かく途切れやすい一方、ユーザーがアノテーションして書き出す単位はひとまとまりの発話である。
        休止が1秒未満の隣接リージョンは結合するが、その間に別話者のリージョン、発話以外の音響イベント、話者を特定できなかった範囲がある場合は結合しない。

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
                    if gap_sec < REGION_MERGE_MAX_GAP_SECONDS and is_blocked is False:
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
    def _build_anchors_by_speaker(
        decision_audio: NDArray[np.float32],
        anchor_regions: list[RegionPayload],
    ) -> dict[str, list[NDArray[np.float32]]]:
        """
        話者ごとの手動アンカーから、L2 正規化済みの埋め込みベクトル群を作る。

        各アンカーは平均せず、個別の代表ベクトルとしてそのまま保持する。
        後段で「話者クラスタの代表 vs 各アンカーの最大 cosine」を取ることで (multi-centroid max-cos)、同一話者でも演技によって埋め込みが変動する幅を1本の平均ベクトルに潰さずに残せる。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            anchor_regions (list[RegionPayload]): 話者ごとの手動アンカー

        Returns:
            dict[str, list[NDArray[np.float32]]]: 話者 ID ごとのアンカー embedding 群
        """

        anchors_by_speaker: dict[str, list[NDArray[np.float32]]] = {}
        for region in anchor_regions:
            if region.end_sec <= region.start_sec:
                continue
            raw_anchor = SpeakerClustering._extract_embedding(decision_audio, region.start_sec, region.end_sec)
            anchors_by_speaker.setdefault(region.speaker_id, []).append(SpeakerClustering._l2_normalize(raw_anchor))
        return anchors_by_speaker

    @staticmethod
    def _extract_segment_embeddings(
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

        return np.stack(
            [
                SpeakerClustering._extract_embedding(decision_audio, segment.start_sec, segment.end_sec)
                for segment in segments
            ],
            axis=0,
        ).astype(np.float32)

    @staticmethod
    def _run_ahc(embeddings: NDArray[np.float32]) -> NDArray[np.int64]:
        """
        cosine 距離の Agglomerative Hierarchical Clustering (average linkage) でラベル付けする。

        average linkage・cosine 距離の組み合わせが、他方式 (complete linkage・KNN-Louvain・HDBSCAN・two_stage) より安定した結果を得やすいため採用する。
        特に HDBSCAN は短い窓のノイズで密度が崩れ、複数話者をまたいでクラスタが激減する問題があるため採用しない。

        Args:
            embeddings (NDArray[np.float32]): セグメント別の埋め込み (N×D)

        Returns:
            NDArray[np.int64]: 各区間の話者クラスタラベル
        """

        # AgglomerativeClustering は n_samples<2 で例外を投げるため、退避経路を用意する
        if embeddings.shape[0] < CLUSTER_AHC_MIN_SEGMENTS:
            return np.arange(embeddings.shape[0], dtype=np.int64)

        # sklearn の AgglomerativeClustering は n_clusters=None と distance_threshold を同時に渡す API だが、型スタブが Optional を欠いているので type: ignore で型エラーを避ける
        model = AgglomerativeClustering(
            n_clusters=None,  # type: ignore[arg-type]
            metric='cosine',
            linkage='average',
            distance_threshold=CLUSTER_AHC_DISTANCE_THRESHOLD,
        )
        return np.asarray(model.fit_predict(embeddings), dtype=np.int64)

    @staticmethod
    def _compute_speaker_scores(
        embedding: NDArray[np.float32],
        anchors_by_speaker: dict[str, list[NDArray[np.float32]]],
    ) -> dict[str, float]:
        """
        embedding と各話者のアンカー群との類似度 (multi-centroid max-cos) を計算する。

        Args:
            embedding (NDArray[np.float32]): L2 正規化済み embedding
            anchors_by_speaker (dict[str, list[NDArray[np.float32]]]): 話者ごとのアンカー embedding 群

        Returns:
            dict[str, float]: 話者 ID ごとの最大 cosine 類似度
        """

        return {
            speaker_id: max(float(np.dot(embedding, anchor)) for anchor in anchors)
            for speaker_id, anchors in anchors_by_speaker.items()
        }

    @staticmethod
    def _is_segment_split_candidate(
        decision_audio: NDArray[np.float32],
        segment: AudioEventSegment,
        anchors_by_speaker: dict[str, list[NDArray[np.float32]]],
    ) -> bool:
        """
        セグメントを半マルコフ Viterbi による全系列復号の対象にするかを、セグメント単独の特徴で判定する。

        話者クラスタの平均ベクトルで判定すると、明瞭な話者のクラスタに混ざった短い混合区間の変化が平均に埋もれて見逃されてしまう。
        そのため、クラスタの代表値には頼らず、区間自身の左右の窓を比較して「この区間自身に変化の兆候があるか」を判定する。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            segment (AudioEventSegment): 判定対象の発話区間
            anchors_by_speaker (dict[str, list[NDArray[np.float32]]]): 話者ごとのアンカー embedding 群

        Returns:
            bool: Viterbi 復号の対象にするなら True
        """

        segment_duration_sec = segment.end_sec - segment.start_sec
        # 適応窓 (最短 1.5秒) を使っても状態変化を検出できるだけの窓数を確保できない短さなら、復号の対象にしない。
        # 短い音声をゼロ詰めして通しても埋め込みの信頼性が大きく落ちるだけで、「境界なし」の証拠にはならない
        if segment_duration_sec < CLUSTER_SPLIT_MIN_DECODABLE_SEGMENT_SECONDS:
            return False

        # 長尺セグメントは、左右窓の比較で変化が見えなくても分割候補にする
        # (中央付近での交代など、両端窓だけでは捉えきれない変化を取りこぼさないための保険)
        if segment_duration_sec >= CLUSTER_SPLIT_LONG_SEGMENT_SECONDS:
            return True

        # セグメント自身の左端・右端窓を比較し、話者が入れ替わっていそうかを判定する
        probe_window_sec = min(CLUSTER_SPLIT_CHANGE_PROBE_WINDOW_SECONDS, segment_duration_sec)
        left_embedding = SpeakerClustering._extract_embedding(
            decision_audio, segment.start_sec, segment.start_sec + probe_window_sec, probe_window_sec
        )
        right_embedding = SpeakerClustering._extract_embedding(
            decision_audio, segment.end_sec - probe_window_sec, segment.end_sec, probe_window_sec
        )
        cosine_distance = 1.0 - float(np.dot(left_embedding, right_embedding))
        return cosine_distance >= CLUSTER_SPLIT_CHANGE_PROBE_COSINE_DISTANCE_THRESHOLD

    @staticmethod
    def _decode_segment_speaker_sequence(
        decision_audio: NDArray[np.float32],
        segment: AudioEventSegment,
        anchors_by_speaker: dict[str, list[NDArray[np.float32]]],
        cluster_prior_speaker_id: str,
    ) -> list[_SegmentFragment]:
        """
        無音を挟まない話者交代を含む可能性がある発話区間を、半マルコフ Viterbi で分割する。

        1. 3秒窓・0.5秒ホップ (短いセグメントではセグメント長に応じて窓長を 1.5秒まで縮める) で話者スコア列を作り、`_decode_speaker_sequence_viterbi` で状態列 (話者 ID または unknown) を一括復号する。話者クラスタの割当は初期値に固定せず、対象話者のコストをわずかに割り引く事前重みとしてのみ使う
        2. 状態が変わった隣接ランの境界 (窓中心間の中点) を `_refine_boundary_sec` で精密化する。精密化は境界ごとに独立して行うため、直前の境界より必ず後ろになるよう単調性を強制する
        3. 断片ごとに「最良系列」と「その断片の状態を禁止して再復号した系列」のコスト差をラン長で正規化し、確信度 3 段階 (trust tier) を付ける。unknown 状態の断片は話者を特定できていないので一律 low 扱いにする

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            segment (AudioEventSegment): 分割対象の発話区間
            anchors_by_speaker (dict[str, list[NDArray[np.float32]]]): 話者ごとのアンカー embedding 群
            cluster_prior_speaker_id (str): 話者クラスタ単位の割当で得られた話者 (Viterbi の事前重みにのみ使う)

        Returns:
            list[_SegmentFragment]: 分割後の断片一覧 (時系列順、隙間なく元セグメントを覆う)
        """

        # セグメントが標準窓の2倍に満たない場合は、窓長をセグメント長の半分まで縮めて最低3窓を確保する。
        # 3秒固定のままだと 2〜3秒の短い切り替わりセグメントで窓が1つしか作れず、復号が成立しない
        segment_duration_sec = segment.end_sec - segment.start_sec
        if segment_duration_sec < CLUSTER_SPLIT_WINDOW_SECONDS * 2:
            window_seconds = max(CLUSTER_SPLIT_MIN_WINDOW_SECONDS, segment_duration_sec / 2)
        else:
            window_seconds = CLUSTER_SPLIT_WINDOW_SECONDS
        # ホップは窓長の 1/6 に保ち、窓を縮めたときも境界の見落としにくさを揃える
        hop_seconds = window_seconds / 6

        profiles = SpeakerClustering._slide_speaker_scores(
            decision_audio,
            segment.start_sec,
            segment.end_sec,
            anchors_by_speaker,
            window_seconds,
            hop_seconds,
        )
        candidate_states: list[str | None] = [*anchors_by_speaker.keys(), None]
        # 話者クラスタの割当は「候補話者の事前重み」としてのみ使い、初期状態には固定しない
        # (初期話者を固定すると、より強い競合話者が現れても乗り換えられなくなるため)
        prior_bonus_by_state = {cluster_prior_speaker_id: CLUSTER_SPLIT_CLUSTER_PRIOR_BONUS}

        best_total_cost, runs = SpeakerClustering._decode_speaker_sequence_viterbi(
            profiles, candidate_states, prior_bonus_by_state
        )

        # ラン境界 (窓中心間の中点) を求め、内部境界だけ ±1秒の細探索で精密化する
        window_centers_sec = [
            (window_start_sec + window_end_sec) / 2.0 for window_start_sec, window_end_sec, _ in profiles
        ]
        fragment_bounds_sec: list[float] = [segment.start_sec]
        for run_index in range(1, len(runs)):
            prev_run_end_index = runs[run_index - 1][1]
            coarse_boundary_sec = (
                window_centers_sec[prev_run_end_index - 1] + window_centers_sec[prev_run_end_index]
            ) / 2.0
            refined_boundary_sec = SpeakerClustering._refine_boundary_sec(
                decision_audio,
                segment,
                anchors_by_speaker,
                prior_bonus_by_state,
                coarse_boundary_sec,
                runs[run_index - 1][2],
                runs[run_index][2],
            )
            # 隣接する境界探索は独立に行うため、まれに順序が前後しうる。
            # 直前の境界より確実に後ろになるよう強制し、断片が重ならないようにする
            monotonic_boundary_sec = max(
                refined_boundary_sec, fragment_bounds_sec[-1] + CLUSTER_SPLIT_MIN_FRAGMENT_SECONDS
            )
            fragment_bounds_sec.append(monotonic_boundary_sec)
        fragment_bounds_sec.append(segment.end_sec)

        # ラン単位で断片を確定し、margin (採用した状態を禁止して再復号したコストと最良系列との差をラン長で正規化した値) から確信度を付ける
        fragments: list[_SegmentFragment] = []
        for run_index, (start_window_index, end_window_index, state) in enumerate(runs):
            fragment_start_sec = fragment_bounds_sec[run_index]
            fragment_end_sec = fragment_bounds_sec[run_index + 1]
            # 単調性を強制しているため理論上は発生しないが、念のため消滅した断片は提案対象から外す
            if fragment_end_sec <= fragment_start_sec:
                continue

            if state is None:
                # unknown 状態は「どの話者にも十分似ていない」= 話者を特定できていないので一律 low
                fragments.append(_SegmentFragment(fragment_start_sec, fragment_end_sec, None, 'low'))
                continue

            # 発生コストが (1 - cosine) 由来なので、unknown が常に選べる限り既知話者側の再復号は必ず解ける
            alt_total_cost, _alt_runs = SpeakerClustering._decode_speaker_sequence_viterbi(
                profiles,
                candidate_states,
                prior_bonus_by_state,
                forbidden_state=state,
                forbidden_window_range=(start_window_index, end_window_index),
            )
            run_window_count = end_window_index - start_window_index
            normalized_margin = (alt_total_cost - best_total_cost) / run_window_count if run_window_count > 0 else 0.0

            if normalized_margin >= CLUSTER_SPLIT_TRUST_HIGH_MARGIN:
                trust: RegionTrust = 'high'
            elif normalized_margin >= CLUSTER_SPLIT_TRUST_MID_MARGIN:
                trust = 'mid'
            else:
                trust = 'low'

            fragments.append(_SegmentFragment(fragment_start_sec, fragment_end_sec, state, trust))

        return fragments

    @staticmethod
    def _slide_speaker_scores(
        decision_audio: NDArray[np.float32],
        range_start_sec: float,
        range_end_sec: float,
        anchors_by_speaker: dict[str, list[NDArray[np.float32]]],
        window_seconds: float,
        hop_seconds: float,
    ) -> list[tuple[float, float, dict[str, float]]]:
        """
        指定範囲をスライド窓で走査し、窓ごとの話者スコア (multi-centroid max-cos) を並べる。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            range_start_sec (float): 走査開始秒
            range_end_sec (float): 走査終了秒
            anchors_by_speaker (dict[str, list[NDArray[np.float32]]]): 話者ごとのアンカー embedding 群
            window_seconds (float): 窓長 (秒)
            hop_seconds (float): ホップ長 (秒)

        Returns:
            list[tuple[float, float, dict[str, float]]]: (窓開始秒, 窓終了秒, 話者スコア) を時系列で並べたもの
        """

        profiles: list[tuple[float, float, dict[str, float]]] = []
        window_start_sec = range_start_sec
        # 走査範囲が窓長より短い場合でも、範囲全体を1窓として最低1回は評価する
        while window_start_sec < range_end_sec:
            window_end_sec = min(window_start_sec + window_seconds, range_end_sec)
            embedding = SpeakerClustering._extract_embedding(
                decision_audio, window_start_sec, window_end_sec, window_seconds
            )
            profiles.append(
                (
                    window_start_sec,
                    window_end_sec,
                    SpeakerClustering._compute_speaker_scores(embedding, anchors_by_speaker),
                )
            )
            if window_end_sec >= range_end_sec:
                break
            window_start_sec += hop_seconds
        return profiles

    @staticmethod
    def _emission_cost(
        state: str | None,
        scores: dict[str, float],
        prior_bonus_by_state: dict[str, float],
    ) -> float:
        """
        ある窓において、指定した状態 (話者 ID または unknown) を選ぶ発生コストを計算する。

        Args:
            state (str | None): 対象の状態。None は unknown (どの話者にも十分似ていない状態) を表す
            scores (dict[str, float]): その窓での話者ごとの multi-centroid max-cos スコア
            prior_bonus_by_state (dict[str, float]): 話者クラスタの割当を事前重みとして使う話者へのコスト割引

        Returns:
            float: 発生コスト (小さいほどその窓にふさわしい状態)
        """

        if state is None:
            return CLUSTER_SPLIT_UNKNOWN_EMISSION_COST
        # cosine 類似度が高いほどコストが下がるように反転し、AHC 由来の事前重みがあれば差し引く
        return (1.0 - scores.get(state, -1.0)) - prior_bonus_by_state.get(state, 0.0)

    @staticmethod
    def _decode_speaker_sequence_viterbi(
        profiles: list[tuple[float, float, dict[str, float]]],
        candidate_states: list[str | None],
        prior_bonus_by_state: dict[str, float],
        forbidden_state: str | None = None,
        forbidden_window_range: tuple[int, int] | None = None,
    ) -> tuple[float, list[tuple[int, int, str | None]]]:
        """
        窓ごとの話者スコア列を、半マルコフ型 Viterbi で状態列 (話者 ID または unknown) へ一括復号する。

        初期話者を1つ選び、そこから局所的な判定だけで覆せるかを見るアプローチでは、初期話者のスコアが一定以上残る限り真の優勢話者に乗り換えられず、確信度も採用した状態と無関係な単純比較になりやすい。
        ここでは初期状態を固定せず、全窓を一度に見て「発生コスト (話者との不一致度) + 遷移コスト (話者交代ペナルティ) + 最小継続窓数」を最小化する状態列を動的計画法で求める。
        境界列は単調増加のランとして構築されるため、個々の境界を独立に精密化する方式で起きがちな順序逆転も構造的に発生しない。

        半マルコフ (explicit-duration) DP: `best_cost_by_position[t][s]` は窓 [0, t) を尽くし、状態 s のランがちょうど t で終わる最小コスト。
        ラン長 (>= 最小継続窓数) を総当たりし、直前ランの状態は s と異なるものの中から最小コストを選ぶ (同一状態への「遷移」は許さず、1つの長いランとして扱われるようにする)。
        遷移元探索は、各位置の上位2状態を先にキャッシュしておくことで O(状態数) から O(1) に落としている。

        Args:
            profiles (list[tuple[float, float, dict[str, float]]]): `_slide_speaker_scores` の戻り値
            candidate_states (list[str | None]): 候補となる状態一覧 (話者 ID 群 + unknown の None)
            prior_bonus_by_state (dict[str, float]): 話者クラスタの割当を事前重みとして使う話者へのコスト割引
            forbidden_state (str | None): 指定した場合、forbidden_window_range 内でこの状態を禁止する (確信度計算で「次善に差し替えた系列」を求めるために使う)
            forbidden_window_range (tuple[int, int] | None): forbidden_state を禁止する窓区間 [開始, 終了)

        Returns:
            tuple[float, list[tuple[int, int, str | None]]]: (最小総コスト, 状態ラン一覧 (開始窓インデックス, 終了窓インデックス, 状態) を時系列順に並べたもの)
        """

        window_count = len(profiles)
        if window_count == 0:
            return 0.0, []

        # 状態ごとの発生コストの累積和を先に作り、任意区間のランコストを O(1) で引けるようにする。
        # forbidden_state の inf はここでは混ぜない (prefix sum に一度 inf が入ると、以降の全区間が inf - inf = nan に汚染されてしまうため、禁止判定は区間クエリの run_cost() 側だけで行う)
        prefix_cost_by_state: dict[str | None, list[float]] = {}
        for state in candidate_states:
            running_cost = 0.0
            prefix = [0.0]
            for window_index in range(window_count):
                running_cost += SpeakerClustering._emission_cost(state, profiles[window_index][2], prior_bonus_by_state)
                prefix.append(running_cost)
            prefix_cost_by_state[state] = prefix

        def run_cost(start_index: int, end_index: int, state: str | None) -> float:
            if (
                forbidden_state is not None
                and forbidden_window_range is not None
                and state == forbidden_state
                and start_index < forbidden_window_range[1]
                and end_index > forbidden_window_range[0]
            ):
                # ラン区間が禁止区間と少しでも重なるなら、その区間全体を禁止状態として扱う
                return math.inf
            return prefix_cost_by_state[state][end_index] - prefix_cost_by_state[state][start_index]

        # 音声全体が最小継続窓数に満たない極端に短いセグメントでも解けるよう、実効下限を切り詰める
        effective_min_run_windows = max(1, min(CLUSTER_SPLIT_MIN_RUN_WINDOWS, window_count))

        # best_cost_by_position[t][s] = (窓 [0, t) を状態 s のランで終える最小コスト, 直前ランへの逆参照)
        # 逆参照は (直前ランの終了位置 = 今のランの開始位置, 直前ランの状態) で、None なら先頭のラン
        best_cost_by_position: list[dict[str | None, tuple[float, tuple[int, str | None] | None]]] = [
            {} for _ in range(window_count + 1)
        ]
        # 位置 i における「最小コスト状態」「2番目に小さいコストの状態」を都度求め直さずに済むよう、遷移元探索を O(状態数) から O(1) へ落とすためのキャッシュ
        top_two_by_position: dict[int, tuple[str | None, float, str | None, float]] = {}

        for position in range(effective_min_run_windows, window_count + 1):
            for state in candidate_states:
                best_here: tuple[float, tuple[int, str | None] | None] | None = None
                for run_length in range(effective_min_run_windows, position + 1):
                    run_start = position - run_length
                    current_run_cost = run_cost(run_start, position, state)
                    if math.isinf(current_run_cost):
                        continue

                    if run_start == 0:
                        # 先頭のランには乗り換えペナルティが掛からない
                        total_cost = current_run_cost
                        back_pointer = None
                    else:
                        top_two = top_two_by_position.get(run_start)
                        if top_two is None:
                            continue
                        best_state, best_state_cost, second_state, second_state_cost = top_two
                        if state == best_state:
                            # 直前ランが自分と同じ状態の最小コストだった場合は、2番目に安い他状態を経由する
                            if second_state is None:
                                continue
                            incoming_cost, prev_state = second_state_cost, second_state
                        else:
                            incoming_cost, prev_state = best_state_cost, best_state
                        total_cost = incoming_cost + CLUSTER_SPLIT_TRANSITION_PENALTY + current_run_cost
                        back_pointer = (run_start, prev_state)

                    if best_here is None or total_cost < best_here[0]:
                        best_here = (total_cost, back_pointer)

                if best_here is not None:
                    best_cost_by_position[position][state] = best_here

            # この位置を「直前ラン」として参照する後続の探索のために、上位2状態を確定させておく
            ranked = sorted(best_cost_by_position[position].items(), key=lambda item: item[1][0])
            if len(ranked) >= 2:
                top_two_by_position[position] = (ranked[0][0], ranked[0][1][0], ranked[1][0], ranked[1][1][0])
            elif len(ranked) == 1:
                top_two_by_position[position] = (ranked[0][0], ranked[0][1][0], None, math.inf)

        final_costs = best_cost_by_position[window_count]
        if len(final_costs) == 0:
            # 全状態が forbidden_state で塞がれ復号不能になった場合の退避 (candidate_states が unknown を含む限り理論上は起きないが、呼び出し側を壊さないための保険)
            return math.inf, []
        best_final_state = min(final_costs, key=lambda state: final_costs[state][0])
        best_total_cost = final_costs[best_final_state][0]

        # ***** 逆参照をたどって状態ランを時系列順に復元する *****
        runs_reversed: list[tuple[int, int, str | None]] = []
        cursor_position = window_count
        cursor_state = best_final_state
        while True:
            _total_cost, back_pointer = best_cost_by_position[cursor_position][cursor_state]
            if back_pointer is None:
                runs_reversed.append((0, cursor_position, cursor_state))
                break
            prev_position, prev_state = back_pointer
            runs_reversed.append((prev_position, cursor_position, cursor_state))
            cursor_position = prev_position
            cursor_state = prev_state

        return best_total_cost, list(reversed(runs_reversed))

    @staticmethod
    def _refine_boundary_sec(
        decision_audio: NDArray[np.float32],
        segment: AudioEventSegment,
        anchors_by_speaker: dict[str, list[NDArray[np.float32]]],
        prior_bonus_by_state: dict[str, float],
        coarse_boundary_sec: float,
        state_before: str | None,
        state_after: str | None,
    ) -> float:
        """
        粗探索 (3秒窓) が見つけた境界候補を、その前後 ±1秒だけ 1.5秒窓・0.1秒ホップで再照合し、2状態のコスト差が符号反転する位置へ線形補間で詰める。

        探索範囲 (±1秒 = 2秒) と同じ長さの窓で再照合すると窓が1つしか作れず、精密化が実質発火しない。
        窓を 1.5秒まで短くすることで ±1秒の範囲内に複数窓を確保し、実際に再照合が機能するようにしている。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            segment (AudioEventSegment): 分割対象の発話区間 (探索範囲をこの区間内に収める)
            anchors_by_speaker (dict[str, list[NDArray[np.float32]]]): 話者ごとのアンカー embedding 群
            prior_bonus_by_state (dict[str, float]): `_emission_cost` に渡す事前重み
            coarse_boundary_sec (float): 粗探索で得た境界候補 (窓中心間の中点)
            state_before (str | None): 境界より前のラン状態
            state_after (str | None): 境界より後のラン状態

        Returns:
            float: 精密化した境界秒。再照合で符号反転が見つからない場合は coarse_boundary_sec を返す
        """

        refine_start_sec = max(segment.start_sec, coarse_boundary_sec - CLUSTER_SPLIT_REFINE_RANGE_SECONDS)
        refine_end_sec = min(segment.end_sec, coarse_boundary_sec + CLUSTER_SPLIT_REFINE_RANGE_SECONDS)
        refine_profiles = SpeakerClustering._slide_speaker_scores(
            decision_audio,
            refine_start_sec,
            refine_end_sec,
            anchors_by_speaker,
            CLUSTER_SPLIT_REFINE_WINDOW_SECONDS,
            CLUSTER_SPLIT_REFINE_HOP_SECONDS,
        )
        if len(refine_profiles) < 2:
            # 窓が複数取れないほど探索範囲が狭い場合は、粗探索の境界をそのまま使う
            return coarse_boundary_sec

        # after 状態のコストから before 状態のコストを引いた差分の時系列を作る (負なら after が優勢)
        cost_diffs = [
            (
                (window_start_sec + window_end_sec) / 2.0,
                SpeakerClustering._emission_cost(state_after, scores, prior_bonus_by_state)
                - SpeakerClustering._emission_cost(state_before, scores, prior_bonus_by_state),
            )
            for window_start_sec, window_end_sec, scores in refine_profiles
        ]

        for index in range(1, len(cost_diffs)):
            prev_center_sec, prev_diff = cost_diffs[index - 1]
            curr_center_sec, curr_diff = cost_diffs[index]
            if prev_diff > 0 and curr_diff <= 0:
                # 符号反転区間を線形補間し、ホップ幅 (0.1秒) より細かい精度で交点を推定する
                diff_range = prev_diff - curr_diff
                ratio = prev_diff / diff_range if diff_range > 1e-8 else 0.5
                return prev_center_sec + ratio * (curr_center_sec - prev_center_sec)

        # 細探索でも after 状態が優勢にならなかった場合は、粗探索の境界をそのまま使う
        return coarse_boundary_sec

    @staticmethod
    def _extract_embedding(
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
            window_seconds (float): モデルに渡す窓長 (秒)。既定はアンカー抽出用の 4秒だが、分割照合の粗探索・細探索では呼び出し側が明示的に指定する

        Returns:
            NDArray[np.float32]: L2 正規化済み embedding
        """

        model = SpeakerClustering._create_speaker_embedding_model()
        audio_length = len(decision_audio)
        start_index = max(0, round(start_sec * CLUSTERING_SAMPLE_RATE_HZ))
        end_index = min(audio_length, round(end_sec * CLUSTERING_SAMPLE_RATE_HZ))

        # 指定窓を基準にし、短いアンカーや短い発話区間はゼロ詰めで同じモデル経路に通す
        window_length = round(window_seconds * CLUSTERING_SAMPLE_RATE_HZ)
        waveform = decision_audio[start_index:end_index]
        if waveform.shape[0] > window_length:
            waveform = waveform[:window_length]
        if waveform.shape[0] < window_length:
            padded_waveform = np.zeros(window_length, dtype=np.float32)
            padded_waveform[: waveform.shape[0]] = waveform
            waveform = padded_waveform

        batch_tensor = torch.from_numpy(waveform.astype(np.float32)).unsqueeze(0).to(model.device)
        with torch.inference_mode():
            embedding_tensor = model(batch_tensor).squeeze(0).squeeze(0)
            embedding_tensor = torch.nn.functional.normalize(embedding_tensor, dim=0)
        return embedding_tensor.detach().cpu().numpy().astype(np.float32)

    @staticmethod
    @lru_cache(maxsize=1)
    def _create_speaker_embedding_model() -> AnimeSpeakerEmbedding:
        """
        anime-speaker-embedding の VA 版モデルを初期化する。

        Returns:
            AnimeSpeakerEmbedding: 初期化済みモデル
        """

        # このプロジェクトでは話者性のみを捉える VA (Voice Actor) 版を使うため、variant を固定する
        model = AnimeSpeakerEmbedding(variant='va')
        model.eval()
        return model

    @staticmethod
    def _l2_normalize(vector: NDArray[np.float32]) -> NDArray[np.float32]:
        """
        L2 ノルムで正規化したベクトルを返す。

        Args:
            vector (NDArray[np.float32]): 任意ベクトル

        Returns:
            NDArray[np.float32]: 単位長ベクトル
        """

        norm = float(np.linalg.norm(vector))
        if norm < 1e-8:
            return vector.astype(np.float32)
        return (vector / norm).astype(np.float32)
