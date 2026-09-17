"""
手動アノテーション済みのプロジェクト JSON を正解にして、話者割当と話者境界の分割を評価する。

使い方:
  python -m stenciler.eval assign <project.json> <audio> [--anchor-seconds 30,60,300,600] [--exclude-tagged] [--similarity-floor 0.0] [--competitors 0]
  python -m stenciler.eval boundaries <project.json> <audio>
  python -m stenciler.eval target <project.json> <audio> --speaker <名前> [--anchors 3] [--competitors 5] [--similarity-floor 0.4] [--trials 5]

assign は「冒頭 N 秒の手動リージョンをアンカーにして、N 秒以降の検出区間を割り当てる」という実際の使い方を再現する。
正解ラベルは、検出区間の 50% 以上を覆う手動リージョンの話者とし、その他 (ガヤ) トラックの話者は評価から外す。
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from stenciler.audio.detection import AudioEventDetection
from stenciler.audio.io import AudioIO
from stenciler.schemas import AudioEventSegment, AudioEventType, RegionPayload
from stenciler.speakers.assignment import AnchorPool, SpeakerAssignment
from stenciler.speakers.boundaries import VALLEY_MIN_PIECE_SECONDS, SpeechBoundaries


# 複数の話者のリージョンがそれぞれこの割合以上を覆う検出区間は、同時発話として単一話者の評価から外す
# 設計上、重なりは未割当に落ちるのが正しいので、その未割当を再現率の低下として数えず、先に現れた話者への割当を正解にもしない
AMBIGUOUS_COVER_RATIO = 0.3


class GoldSpeaker(BaseModel):
    """プロジェクト JSON の話者。"""

    model_config = ConfigDict(extra='ignore')

    id: str
    name: str
    # 'other' はその他 (ガヤ) トラック。評価の正解には使わない
    kind: str | None = None


class GoldRegion(BaseModel):
    """プロジェクト JSON のリージョン (選択範囲)。"""

    model_config = ConfigDict(extra='ignore', populate_by_name=True)

    speaker_id: Annotated[str, Field(alias='speakerId')]
    start_sec: Annotated[float, Field(alias='startSec')]
    end_sec: Annotated[float, Field(alias='endSec')]
    # origin が無い古い保存形式は手動とみなす
    origin: str = 'manual'
    tag_id: Annotated[str | None, Field(alias='tagId')] = None


class GoldEventSegment(BaseModel):
    """プロジェクト JSON に保存された検出結果の区間。"""

    model_config = ConfigDict(extra='ignore', populate_by_name=True)

    event: AudioEventType
    start_sec: Annotated[float, Field(alias='startSec')]
    end_sec: Annotated[float, Field(alias='endSec')]
    confidence: float = 1.0


class GoldProjectFile(BaseModel):
    """評価に使う範囲のプロジェクト JSON。"""

    model_config = ConfigDict(extra='ignore', populate_by_name=True)

    speakers: list[GoldSpeaker]
    regions: list[GoldRegion]
    audio_event_segments: Annotated[list[GoldEventSegment], Field(alias='audioEventSegments')] = []


class GoldProject:
    """
    プロジェクト JSON と音声から、評価に必要な検出区間・正解ラベル・手動リージョンを組み立てる。
    """

    def __init__(self, project_path: Path, audio_path: Path) -> None:
        """
        Args:
            project_path (Path): 手動アノテーション済みのプロジェクト JSON
            audio_path (Path): プロジェクトが参照する音声 (JSON と同じ時間軸のもの)
        """

        project = GoldProjectFile.model_validate_json(project_path.read_text(encoding='utf-8'))
        # 話者 ID → 表示名と、その他 (ガヤ) トラックかどうか
        self.speaker_names: dict[str, str] = {speaker.id: speaker.name for speaker in project.speakers}
        self.other_speaker_ids: set[str] = {speaker.id for speaker in project.speakers if speaker.kind == 'other'}
        # 手動リージョン (時系列順)。話者一覧に無い話者 ID を持つリージョン (壊れた保存物) は正解に使わない
        self.manual_regions: list[GoldRegion] = sorted(
            [
                region
                for region in project.regions
                if region.origin == 'manual'
                and region.speaker_id in self.speaker_names
                and region.speaker_id not in self.other_speaker_ids
            ],
            key=lambda region: region.start_sec,
        )
        audio, sample_rate = AudioIO.read_mono_from_bytes(audio_path.read_bytes())
        # 16kHz の判定用音声。埋め込みと谷の検出はすべてこの波形で行う
        self.decision_audio = AudioIO.resample_for_model(audio, sample_rate)
        # 検出区間は、プロジェクトに保存された結果 (アノテーション時に見ていたもの) があればそれを使い、無ければ検出し直す
        if len(project.audio_event_segments) > 0:
            self.segments = sorted(
                [
                    AudioEventSegment(
                        event=item.event, start_sec=item.start_sec, end_sec=item.end_sec, confidence=item.confidence
                    )
                    for item in project.audio_event_segments
                    if item.event == 'speech' and item.end_sec > item.start_sec
                ],
                key=lambda segment: (segment.start_sec, segment.end_sec),
            )
        else:
            self.segments = [
                segment
                for segment in AudioEventDetection.detect_segments(audio, sample_rate)
                if segment.event == 'speech'
            ]
        # 検出区間ごとの正解ラベル (話者 ID。表示名は重複しうるので識別子には使わない)、非言語音タグの有無、同時発話かどうか
        self.labels: list[str | None] = []
        self.is_tagged: list[bool] = []
        self.is_ambiguous: list[bool] = []
        for segment in self.segments:
            best_region, best_cover = None, 0.0
            cover_by_speaker: dict[str, float] = {}
            for region in self.manual_regions:
                cover = self.overlap(segment, region) / (segment.end_sec - segment.start_sec)
                cover_by_speaker[region.speaker_id] = cover_by_speaker.get(region.speaker_id, 0.0) + cover
                if cover > best_cover:
                    best_region, best_cover = region, cover
            if best_region is not None and best_cover >= 0.5:
                self.labels.append(best_region.speaker_id)
                self.is_tagged.append(best_region.tag_id is not None)
            else:
                self.labels.append(None)
                self.is_tagged.append(False)
            self.is_ambiguous.append(
                sum(1 for cover in cover_by_speaker.values() if cover >= AMBIGUOUS_COVER_RATIO) >= 2
            )
        # 埋め込みは一度だけ計算して全評価で使い回す
        self.embeddings: NDArray[np.float32] = SpeakerAssignment.embed_segments(self.decision_audio, self.segments)

    @staticmethod
    def overlap(segment: AudioEventSegment, region: GoldRegion) -> float:
        """
        検出区間と手動リージョンの重なりの長さ (秒) を返す。

        Args:
            segment (AudioEventSegment): 検出区間
            region (GoldRegion): 手動リージョン

        Returns:
            float: 重なりの長さ (重ならなければ 0)
        """

        return max(0.0, min(segment.end_sec, region.end_sec) - max(segment.start_sec, region.start_sec))

    def anchors_until(self, until_sec: float, exclude_tagged: bool) -> dict[str, list[NDArray[np.float32]]]:
        """
        冒頭 until_sec 秒までに終わる手動リージョンを、話者 ID ごとのアンカー埋め込みにする。

        Args:
            until_sec (float): この秒までに終わるリージョンだけをアンカーにする
            exclude_tagged (bool): 非言語音タグ付きのリージョンをアンカーから外すか

        Returns:
            dict[str, list[NDArray[np.float32]]]: 話者 ID ごとのアンカー埋め込み
        """

        payloads = [
            RegionPayload(speaker_id=region.speaker_id, start_sec=region.start_sec, end_sec=region.end_sec)
            for region in self.manual_regions
            if region.end_sec <= until_sec and not (exclude_tagged and region.tag_id is not None)
        ]
        return SpeakerAssignment.build_manual_anchors(self.decision_audio, payloads)


def RunAssign(args: argparse.Namespace) -> None:
    """
    冒頭 N 秒の手動リージョンをアンカーにして、N 秒以降の検出区間の割当を評価する。

    Args:
        args (argparse.Namespace): project / audio / anchor_seconds / exclude_tagged / similarity_floor / competitors
    """

    gold = GoldProject(Path(args.project), Path(args.audio))
    labeled = [index for index, label in enumerate(gold.labels) if label is not None]
    label_counts = Counter(gold.speaker_names[gold.labels[i] or ''] for i in labeled)
    print(f'検出区間 {len(gold.segments)} 件、正解ラベル付き {len(labeled)} 件、話者 {label_counts}')
    print(f'{"冒頭":>6s}  評価区間  精度   再現率  未割当 (理由)                       話者別の再現率')
    for anchor_seconds in [float(value) for value in args.anchor_seconds.split(',')]:
        anchors = gold.anchors_until(anchor_seconds, args.exclude_tagged)
        if len(anchors) == 0:
            print(f'{anchor_seconds:6.0f}  アンカーなし')
            continue
        result = SpeakerAssignment.assign(
            gold.embeddings, anchors, similarity_floor=args.similarity_floor, competitor_seed_count=args.competitors
        )
        # 評価対象はアンカー時刻以降の全検出区間。正解ラベルのない区間 (ガヤ・無音・非言語音) への提案も精度の分母に入れる
        # 同時発話の区間は単一話者の正解を決められないので、精度・再現率のどちらの母数からも外す
        targets = [
            index
            for index in range(len(gold.segments))
            if gold.segments[index].start_sec >= anchor_seconds
            and not (args.exclude_tagged and gold.is_tagged[index])
            and gold.is_ambiguous[index] is False
        ]
        labeled_targets = [index for index in targets if gold.labels[index] is not None]
        true_positive = false_positive = 0
        reasons: Counter[str] = Counter()
        per_speaker_hit: Counter[str] = Counter()
        per_speaker_total: Counter[str] = Counter()
        for index in targets:
            assignment = result.assignments[index]
            label = gold.labels[index]
            if label is not None:
                per_speaker_total[label] += 1
            if assignment.speaker_id is None or assignment.speaker_id in result.competitor_speaker_ids:
                if label is not None:
                    reasons[assignment.reason if assignment.speaker_id is None else 'competitor'] += 1
                continue
            if label is not None and assignment.speaker_id == label:
                true_positive += 1
                per_speaker_hit[label] += 1
            else:
                false_positive += 1
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, len(labeled_targets))
        unassigned = sum(reasons.values()) / max(1, len(labeled_targets))
        per_speaker = ' '.join(
            f'{gold.speaker_names[speaker_id]}:{per_speaker_hit[speaker_id] / per_speaker_total[speaker_id]:.2f}'
            for speaker_id in sorted(per_speaker_total, key=lambda speaker_id: gold.speaker_names[speaker_id])
        )
        print(
            f'{anchor_seconds:6.0f}  {len(targets):6d}    {precision:.3f}  {recall:.3f}   '
            f'{unassigned:.3f} {dict(reasons)!s:32s} {per_speaker}'
        )


def RunBoundaries(args: argparse.Namespace) -> None:
    """
    区間内の話者交代を谷ベースの分割がどれだけ捉えるかと、単一話者の区間を誤って分割する割合を評価する。
    評価する区間と重なる手動リージョンはアンカーから外す (正解の断片そのものをアンカーにすると、実運用より甘い値になる)。

    Args:
        args (argparse.Namespace): project / audio
    """

    gold = GoldProject(Path(args.project), Path(args.audio))
    # 手動リージョンごとの埋め込みを先に取り、評価する区間ごとにそれと重ならないものだけでアンカー集合を組み直す
    region_embeddings = SpeakerAssignment.embed_ranges(
        gold.decision_audio, [(region.start_sec, region.end_sec) for region in gold.manual_regions]
    )

    def pool_excluding(segment: AudioEventSegment) -> AnchorPool:
        anchors: dict[str, list[NDArray[np.float32]]] = {}
        for region, embedding in zip(gold.manual_regions, region_embeddings, strict=True):
            if GoldProject.overlap(segment, region) > 0.0:
                continue
            anchors.setdefault(region.speaker_id, []).append(embedding)
        result = SpeakerAssignment.assign(gold.embeddings, anchors)
        return AnchorPool(gold.embeddings, anchors, result.pseudo_anchor_indices)

    # 正解の交代点: 1つの検出区間の中で、話者の違う手動リージョンが隣接している位置 (その中点)
    # 区間は index と一緒に持ち、同じ時刻の区間が重複していても投票から除外する区間を取り違えないようにする
    change_points: list[tuple[int, AudioEventSegment, list[float]]] = []
    single_speaker_segments: list[tuple[int, AudioEventSegment]] = []
    for segment_index, segment in enumerate(gold.segments):
        regions = [region for region in gold.manual_regions if GoldProject.overlap(segment, region) > 0.2]
        points = [
            (regions[k].end_sec + regions[k + 1].start_sec) / 2
            for k in range(len(regions) - 1)
            if regions[k].speaker_id != regions[k + 1].speaker_id
        ]
        # 谷の両側に最小の片を確保できない位置の交代点は、方式の上で検出できないので母数に入れない
        points = [
            point
            for point in points
            if segment.start_sec + VALLEY_MIN_PIECE_SECONDS < point < segment.end_sec - VALLEY_MIN_PIECE_SECONDS
        ]
        if len(points) > 0:
            change_points.append((segment_index, segment, points))
        elif (
            len(regions) == 1
            and GoldProject.overlap(segment, regions[0]) >= 0.8 * (segment.end_sec - segment.start_sec)
            and segment.end_sec - segment.start_sec >= 1.5
        ):
            single_speaker_segments.append((segment_index, segment))

    # 評価する区間と重ならない手動リージョンが 1 件も無ければ投票の相手がいないので、その区間は母数に入れない
    hit = total = skipped = 0
    for segment_index, segment, points in change_points:
        pool = pool_excluding(segment)
        if len(pool.speaker_ids) == 0:
            skipped += 1
            continue
        fragments = SpeechBoundaries.split_at_valleys(
            gold.decision_audio, segment.start_sec, segment.end_sec, pool, segment_index
        )
        cuts = [fragment[0] for fragment in fragments[1:]]
        for point in points:
            total += 1
            hit += any(abs(cut - point) <= 0.3 for cut in cuts)
    evaluated_single = false_split = 0
    for segment_index, segment in single_speaker_segments:
        pool = pool_excluding(segment)
        if len(pool.speaker_ids) == 0:
            skipped += 1
            continue
        evaluated_single += 1
        if (
            len(
                SpeechBoundaries.split_at_valleys(
                    gold.decision_audio, segment.start_sec, segment.end_sec, pool, segment_index
                )
            )
            > 1
        ):
            false_split += 1
    print(
        f'交代点 {total} 箇所: 0.3 秒以内に境界を置けた割合 {hit / max(1, total):.3f} (アンカーの無い区間 {skipped} 件は除外)'
    )
    print(f'単一話者の区間 {evaluated_single} 件: 誤って分割した割合 {false_split / max(1, evaluated_single):.3f}')


def RunTarget(args: argparse.Namespace) -> None:
    """
    目的の話者だけに少数のアンカーを与え、競合種で他の話者を受け止める使い方 (自動処理の想定) を評価する。
    アンカーに選んだリージョンと重なる検出区間は、精度と再現率の母数から外す。

    Args:
        args (argparse.Namespace): project / audio / speaker / anchors / competitors / similarity_floor / trials
    """

    gold = GoldProject(Path(args.project), Path(args.audio))
    target_speaker_ids = [speaker_id for speaker_id, name in gold.speaker_names.items() if name == args.speaker]
    if len(target_speaker_ids) != 1:
        sys.exit(
            f'話者名「{args.speaker}」に一致する話者が {len(target_speaker_ids)} 件あります。一意な名前を指定してください。'
        )
    target_speaker_id = target_speaker_ids[0]
    candidates = [
        region
        for region in gold.manual_regions
        if region.speaker_id == target_speaker_id and region.tag_id is None and region.end_sec - region.start_sec >= 2.0
    ]
    if len(candidates) < args.anchors:
        sys.exit(f'{args.speaker} の 2 秒以上の手動リージョンが {len(candidates)} 件しかありません。')
    gold_indices = [
        index
        for index, label in enumerate(gold.labels)
        if label == target_speaker_id and gold.is_ambiguous[index] is False
    ]
    print(
        f'{args.speaker}: 正解の区間 {len(gold_indices)} 件 / 全 {len(gold.segments)} 件、アンカー候補 {len(candidates)} 件'
    )
    precisions: list[float] = []
    recalls: list[float] = []
    for trial in range(args.trials):
        picked = random.Random(trial).sample(candidates, args.anchors)
        anchors = SpeakerAssignment.build_manual_anchors(
            gold.decision_audio,
            [
                RegionPayload(speaker_id=target_speaker_id, start_sec=region.start_sec, end_sec=region.end_sec)
                for region in picked
            ],
        )
        result = SpeakerAssignment.assign(
            gold.embeddings, anchors, similarity_floor=args.similarity_floor, competitor_seed_count=args.competitors
        )
        # アンカーに使ったリージョンと重なる区間は答えを知っている状態なので、同時発話の区間と一緒に母数から外す
        excluded_indices = {
            index
            for index, segment in enumerate(gold.segments)
            if gold.is_ambiguous[index] is True or any(GoldProject.overlap(segment, region) > 0.0 for region in picked)
        }
        true_positive = false_positive = 0
        for assignment in result.assignments:
            if assignment.segment_index in excluded_indices or assignment.speaker_id != target_speaker_id:
                continue
            if gold.labels[assignment.segment_index] == target_speaker_id:
                true_positive += 1
            else:
                false_positive += 1
        precisions.append(true_positive / max(1, true_positive + false_positive))
        recalls.append(true_positive / max(1, len([i for i in gold_indices if i not in excluded_indices])))
    print(
        f'アンカー {args.anchors} 件 + 競合種 {args.competitors} 個、類似度下限 {args.similarity_floor}: '
        f'精度 中央値 {np.median(precisions):.3f} (最小 {min(precisions):.3f}) / 再現率 中央値 {np.median(recalls):.3f} (最小 {min(recalls):.3f})'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='手動アノテーションを正解にした話者割当・境界の評価')
    subparsers = parser.add_subparsers(dest='command', required=True)

    assign_parser = subparsers.add_parser('assign', help='冒頭 N 秒をアンカーにした割当の精度・再現率')
    assign_parser.add_argument('project')
    assign_parser.add_argument('audio')
    assign_parser.add_argument('--anchor-seconds', default='30,60,300,600')
    assign_parser.add_argument(
        '--exclude-tagged', action='store_true', help='非言語音タグ付きのリージョンをアンカーと評価から外す'
    )
    assign_parser.add_argument('--similarity-floor', type=float, default=0.0)
    assign_parser.add_argument('--competitors', type=int, default=0)
    assign_parser.set_defaults(func=RunAssign)

    boundaries_parser = subparsers.add_parser('boundaries', help='区間内の話者交代の捕捉率と誤分割率')
    boundaries_parser.add_argument('project')
    boundaries_parser.add_argument('audio')
    boundaries_parser.set_defaults(func=RunBoundaries)

    target_parser = subparsers.add_parser('target', help='目的話者だけをアンカーにしたときの取り出し精度')
    target_parser.add_argument('project')
    target_parser.add_argument('audio')
    target_parser.add_argument('--speaker', required=True)
    target_parser.add_argument('--anchors', type=int, default=3)
    target_parser.add_argument('--competitors', type=int, default=5)
    target_parser.add_argument('--similarity-floor', type=float, default=0.4)
    target_parser.add_argument('--trials', type=int, default=5)
    target_parser.set_defaults(func=RunTarget)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
