import { SNAP_MIN_THRESHOLD_SEC } from '~/constants';
import { isSnapEnabled, pixelsPerSecond, regions, vadSegments } from '~/stores/editor';


/**
 * VAD 区間と既存リージョン端のうち、与えられた秒数に最も近い吸着点を返す。
 * スナップ無効・候補なし、または閾値超なら入力をそのまま返す。
 *
 * 設計意図: ズーム倍率が高いほど人間の指の精度に対する許容も狭くなるので、
 * 閾値はピクセル等価で 12px 相当に動的にスケールさせる。
 *
 * @param second スナップ対象の秒数
 * @param ignoreRegionId このリージョン自身の端は候補に含めない (リサイズ中の自己吸着を避ける)
 */
export function snapSecond(second: number, ignoreRegionId: string | null = null): number {
    if (isSnapEnabled.value === false) {
        return second;
    }

    const snapCandidates: number[] = [];
    for (const segment of vadSegments.value) {
        snapCandidates.push(segment.startSec, segment.endSec);
    }
    for (const region of regions.value) {
        if (region.id === ignoreRegionId) {
            continue;
        }
        snapCandidates.push(region.startSec, region.endSec);
    }

    if (snapCandidates.length === 0) {
        return second;
    }

    const thresholdSec = Math.max(SNAP_MIN_THRESHOLD_SEC, 12 / pixelsPerSecond.value);
    let bestSecond = second;
    let bestDistance = thresholdSec;
    for (const candidate of snapCandidates) {
        const distance = Math.abs(candidate - second);
        if (distance < bestDistance) {
            bestSecond = candidate;
            bestDistance = distance;
        }
    }
    return bestSecond;
}
