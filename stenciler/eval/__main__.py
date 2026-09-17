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
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from stenciler.schemas import AudioEventSegment, RegionPayload
from stenciler.utils.audio_io import AudioIO
from stenciler.utils.boundaries import SpeechBoundaries
from stenciler.utils.clustering import COMPETITOR_SPEAKER_PREFIX, AnchorPool, SpeakerAssignment
from stenciler.utils.detection import AudioEventDetection


class GoldProject:
    """
    プロジェクト JSON と音声から、評価に必要な検出区間・正解ラベル・手動リージョンを組み立てる。
    """

    def __init__(self, project_path: Path, audio_path: Path) -> None:
        project: dict[str, Any] = json.loads(project_path.read_text(encoding='utf-8'))
        # 話者 ID → 表示名と、その他 (ガヤ) トラックかどうか
        self.speaker_names: dict[str, str] = {speaker['id']: speaker['name'] for speaker in project['speakers']}
        self.other_speaker_ids: set[str] = {
            speaker['id'] for speaker in project['speakers'] if speaker.get('kind') == 'other'
        }
        # 手動リージョン (時系列順)。origin が無い古い保存形式は手動とみなす
        self.manual_regions: list[dict[str, Any]] = sorted(
            [
                region
                for region in project['regions']
                if region.get('origin', 'manual') == 'manual' and region['speakerId'] not in self.other_speaker_ids
            ],
            key=lambda region: region['startSec'],
        )
        audio, sample_rate = AudioIO.read_mono_from_bytes(audio_path.read_bytes())
        # 16kHz の判定用音声。埋め込みと谷の検出はすべてこの波形で行う
        self.decision_audio = AudioIO.resample_for_model(audio, sample_rate)
        # 検出区間は、プロジェクトに保存された結果 (アノテーション時に見ていたもの) があればそれを使い、無ければ検出し直す
        saved_segments = project.get('audioEventSegments')
        if isinstance(saved_segments, list) and len(saved_segments) > 0:
            self.segments = sorted(
                [
                    AudioEventSegment(
                        event=item['event'],
                        start_sec=float(item['startSec']),
                        end_sec=float(item['endSec']),
                        confidence=float(item.get('confidence', 1.0)),
                    )
                    for item in saved_segments
                    if item['event'] == 'speech' and float(item['endSec']) > float(item['startSec'])
                ],
                key=lambda segment: (segment.start_sec, segment.end_sec),
            )
        else:
            self.segments = [
                segment
                for segment in AudioEventDetection.detect_segments(audio, sample_rate)
                if segment.event == 'speech'
            ]
        # 検出区間ごとの正解ラベル (話者名) と、非言語音タグの有無
        self.labels: list[str | None] = []
        self.is_tagged: list[bool] = []
        for segment in self.segments:
            best_region, best_cover = None, 0.0
            for region in self.manual_regions:
                cover = self.overlap(segment, region) / (segment.end_sec - segment.start_sec)
                if cover > best_cover:
                    best_region, best_cover = region, cover
            if best_region is not None and best_cover >= 0.5:
                self.labels.append(self.speaker_names[best_region['speakerId']])
                self.is_tagged.append(best_region.get('tagId') is not None)
            else:
                self.labels.append(None)
                self.is_tagged.append(False)
        # 埋め込みは一度だけ計算して全評価で使い回す
        self.embeddings: NDArray[np.float32] = SpeakerAssignment.embed_segments(self.decision_audio, self.segments)

    @staticmethod
    def overlap(segment: AudioEventSegment, region: dict[str, Any]) -> float:
        return max(
            0.0, min(segment.end_sec, float(region['endSec'])) - max(segment.start_sec, float(region['startSec']))
        )

    def anchors_until(self, until_sec: float, exclude_tagged: bool) -> dict[str, list[NDArray[np.float32]]]:
        """
        冒頭 until_sec 秒までに終わる手動リージョンを、話者名ごとのアンカー埋め込みにする。
        """

        payloads = [
            RegionPayload(
                speaker_id=self.speaker_names[region['speakerId']],
                start_sec=float(region['startSec']),
                end_sec=float(region['endSec']),
            )
            for region in self.manual_regions
            if float(region['endSec']) <= until_sec and not (exclude_tagged and region.get('tagId') is not None)
        ]
        return SpeakerAssignment.build_manual_anchors(self.decision_audio, payloads)


def run_assign(args: argparse.Namespace) -> None:
    gold = GoldProject(Path(args.project), Path(args.audio))
    labeled = [index for index, label in enumerate(gold.labels) if label is not None]
    print(
        f'検出区間 {len(gold.segments)} 件、正解ラベル付き {len(labeled)} 件、話者 {Counter(gold.labels[i] for i in labeled)}'
    )
    print(f'{"冒頭":>6s}  評価区間  精度   再現率  未割当 (理由)                       話者別の再現率')
    for anchor_seconds in [float(value) for value in args.anchor_seconds.split(',')]:
        anchors = gold.anchors_until(anchor_seconds, args.exclude_tagged)
        if len(anchors) == 0:
            print(f'{anchor_seconds:6.0f}  アンカーなし')
            continue
        result = SpeakerAssignment.assign(
            gold.embeddings, anchors, similarity_floor=args.similarity_floor, competitor_seed_count=args.competitors
        )
        targets = [
            index
            for index in labeled
            if gold.segments[index].start_sec >= anchor_seconds and not (args.exclude_tagged and gold.is_tagged[index])
        ]
        true_positive = false_positive = 0
        reasons: Counter[str] = Counter()
        per_speaker_hit: Counter[str] = Counter()
        per_speaker_total: Counter[str] = Counter()
        for index in targets:
            assignment = result.assignments[index]
            label = gold.labels[index]
            assert label is not None
            per_speaker_total[label] += 1
            if assignment.speaker_id is None or assignment.speaker_id.startswith(COMPETITOR_SPEAKER_PREFIX):
                reasons[assignment.reason if assignment.speaker_id is None else 'competitor'] += 1
                continue
            if assignment.speaker_id == label:
                true_positive += 1
                per_speaker_hit[label] += 1
            else:
                false_positive += 1
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, len(targets))
        unassigned = sum(reasons.values()) / max(1, len(targets))
        per_speaker = ' '.join(
            f'{name}:{per_speaker_hit[name] / per_speaker_total[name]:.2f}' for name in sorted(per_speaker_total)
        )
        print(
            f'{anchor_seconds:6.0f}  {len(targets):6d}    {precision:.3f}  {recall:.3f}   '
            f'{unassigned:.3f} {dict(reasons)!s:32s} {per_speaker}'
        )


def run_boundaries(args: argparse.Namespace) -> None:
    gold = GoldProject(Path(args.project), Path(args.audio))
    anchors = gold.anchors_until(float('inf'), exclude_tagged=False)
    result = SpeakerAssignment.assign(gold.embeddings, anchors)
    pool = AnchorPool(gold.embeddings, anchors, result.pseudo_anchor_indices)

    # 正解の交代点: 1つの検出区間の中で、話者の違う手動リージョンが隣接している位置 (その中点)
    change_points: list[tuple[AudioEventSegment, list[float]]] = []
    single_speaker_segments: list[AudioEventSegment] = []
    for segment in gold.segments:
        regions = [region for region in gold.manual_regions if GoldProject.overlap(segment, region) > 0.2]
        points = [
            (float(regions[k]['endSec']) + float(regions[k + 1]['startSec'])) / 2
            for k in range(len(regions) - 1)
            if regions[k]['speakerId'] != regions[k + 1]['speakerId']
        ]
        points = [point for point in points if segment.start_sec + 0.3 < point < segment.end_sec - 0.3]
        if len(points) > 0:
            change_points.append((segment, points))
        elif (
            len(regions) == 1
            and GoldProject.overlap(segment, regions[0]) >= 0.8 * (segment.end_sec - segment.start_sec)
            and segment.end_sec - segment.start_sec >= 1.5
        ):
            single_speaker_segments.append(segment)

    hit = total = 0
    for segment, points in change_points:
        fragments = SpeechBoundaries.split_at_valleys(gold.decision_audio, segment.start_sec, segment.end_sec, pool)
        cuts = [fragment[0] for fragment in fragments[1:]]
        for point in points:
            total += 1
            hit += any(abs(cut - point) <= 0.3 for cut in cuts)
    false_split = sum(
        1
        for segment in single_speaker_segments
        if len(SpeechBoundaries.split_at_valleys(gold.decision_audio, segment.start_sec, segment.end_sec, pool)) > 1
    )
    print(f'交代点 {total} 箇所: 0.3 秒以内に境界を置けた割合 {hit / max(1, total):.3f}')
    print(
        f'単一話者の区間 {len(single_speaker_segments)} 件: 誤って分割した割合 {false_split / max(1, len(single_speaker_segments)):.3f}'
    )


def run_target(args: argparse.Namespace) -> None:
    gold = GoldProject(Path(args.project), Path(args.audio))
    candidates = [
        region
        for region in gold.manual_regions
        if gold.speaker_names[region['speakerId']] == args.speaker
        and region.get('tagId') is None
        and float(region['endSec']) - float(region['startSec']) >= 2.0
    ]
    if len(candidates) < args.anchors:
        sys.exit(f'{args.speaker} の 2 秒以上の手動リージョンが {len(candidates)} 件しかありません。')
    gold_indices = [index for index, label in enumerate(gold.labels) if label == args.speaker]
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
                RegionPayload(
                    speaker_id=args.speaker, start_sec=float(region['startSec']), end_sec=float(region['endSec'])
                )
                for region in picked
            ],
        )
        result = SpeakerAssignment.assign(
            gold.embeddings, anchors, similarity_floor=args.similarity_floor, competitor_seed_count=args.competitors
        )
        true_positive = false_positive = 0
        for assignment in result.assignments:
            if assignment.speaker_id != args.speaker:
                continue
            if gold.labels[assignment.segment_index] == args.speaker:
                true_positive += 1
            else:
                false_positive += 1
        precisions.append(true_positive / max(1, true_positive + false_positive))
        recalls.append(true_positive / max(1, len(gold_indices)))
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
    assign_parser.set_defaults(func=run_assign)

    boundaries_parser = subparsers.add_parser('boundaries', help='区間内の話者交代の捕捉率と誤分割率')
    boundaries_parser.add_argument('project')
    boundaries_parser.add_argument('audio')
    boundaries_parser.set_defaults(func=run_boundaries)

    target_parser = subparsers.add_parser('target', help='目的話者だけをアンカーにしたときの取り出し精度')
    target_parser.add_argument('project')
    target_parser.add_argument('audio')
    target_parser.add_argument('--speaker', required=True)
    target_parser.add_argument('--anchors', type=int, default=3)
    target_parser.add_argument('--competitors', type=int, default=5)
    target_parser.add_argument('--similarity-floor', type=float, default=0.4)
    target_parser.add_argument('--trials', type=int, default=5)
    target_parser.set_defaults(func=run_target)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
