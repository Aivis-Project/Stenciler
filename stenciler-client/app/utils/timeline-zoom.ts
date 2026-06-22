import {
    MAX_PIXELS_PER_SECOND,
    MIN_PIXELS_PER_SECOND,
    TRACK_HEADER_WIDTH,
} from '~/constants';
import {
    durationSec,
    pixelsPerSecond,
    playheadSec,
    scrollLeft,
    viewportWidth,
} from '~/stores/editor';
import { markProjectDirty } from '~/utils/project';


/**
 * タイムラインの水平ズーム (pixelsPerSecond) を変更する。
 * 指定秒数 (省略時は playheadSec) が画面上で動かないよう scrollLeft を合わせる
 *
 * @param nextPixelsPerSecond 変更後の 1 秒あたりピクセル数
 * @param anchorSec ズームの基準にするタイムライン上の秒数 (省略時は playheadSec)
 */
export function setTimelineZoom(nextPixelsPerSecond: number, anchorSec?: number): void {
    const clampedPixelsPerSecond = Math.min(
        MAX_PIXELS_PER_SECOND,
        Math.max(MIN_PIXELS_PER_SECOND, nextPixelsPerSecond),
    );
    const previousPixelsPerSecond = pixelsPerSecond.value;
    if (clampedPixelsPerSecond === previousPixelsPerSecond) {
        return;
    }

    const anchorSecond = anchorSec ?? playheadSec.value;
    const previousScrollLeft = scrollLeft.value;
    // 基準点の画面上 X (タイムライン左端からの px) を維持する
    const anchorScreenPx = anchorSecond * previousPixelsPerSecond - previousScrollLeft;
    const nextScrollLeft = anchorSecond * clampedPixelsPerSecond - anchorScreenPx;

    const nextTimelineWidth = Math.max(viewportWidth.value, durationSec.value * clampedPixelsPerSecond);
    const maxScrollLeft = Math.max(0, TRACK_HEADER_WIDTH + nextTimelineWidth - viewportWidth.value);

    scrollLeft.value = Math.min(maxScrollLeft, Math.max(0, nextScrollLeft));
    pixelsPerSecond.value = clampedPixelsPerSecond;
    markProjectDirty();
}
