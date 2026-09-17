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
    timelineWidth,
    viewportWidth,
} from '~/stores/editor';
import { markProjectDirty } from '~/utils/project';


/**
 * ズーム計算で出した scrollLeft を、React がタイムライン幅を描画するまで保持する。
 * 幅が広がる前にコンテナへ書くとブラウザが古い上限へ切り詰めるため、描画後にコンテナへ載せる
 */
let pendingZoomScrollLeft: number | null = null;

/**
 * プログラムがコンテナへ scrollLeft を書いている間の通し番号。
 * setter が同期・非同期のどちらで scroll イベントを投げても、その間はズームで決めた位置を signal に残す
 */
let writingTimelineScrollGeneration = 0;


/**
 * ズーム直後の切り詰めイベント、またはプログラムからの scrollLeft 書き込み中なら true。
 * トラックコンテナの onScroll は、このとき DOM の値を signal へ戻さず、ズームで決めた位置を signal に残す
 */
export function shouldIgnoreTimelineScrollEvent(): boolean {
    return pendingZoomScrollLeft !== null || writingTimelineScrollGeneration > 0;
}


/**
 * 保留中のズーム後スクロール位置をコンテナへ載せる。
 * 新しい幅が DOM に入ったあと (useLayoutEffect) で呼び、プレイヘッドが画面上で動かない位置に水平スクロールを合わせる
 * @param container トラック領域のスクロールコンテナ
 * @param shouldForce 幅の確認を省略して、今の scrollWidth で載せる上限まで書くとき true
 * @returns 目的位置を載せられたとき true (まだ幅が足りず保留を続けるとき false)
 */
export function flushPendingZoomScrollLeft(container: HTMLElement, shouldForce: boolean = false): boolean {
    if (pendingZoomScrollLeft === null) {
        return true;
    }

    const desiredScrollLeft = pendingZoomScrollLeft;
    const expectedScrollWidth = TRACK_HEADER_WIDTH + timelineWidth.value;
    // 中身の幅がまだ古いときは、ここで書くとまた切り詰められるので次の描画に回す
    if (shouldForce === false && container.scrollWidth + 1 < expectedScrollWidth) {
        return false;
    }

    const maxScrollLeft = Math.max(0, container.scrollWidth - container.clientWidth);
    const appliedScrollLeft = Math.min(desiredScrollLeft, maxScrollLeft);
    writeTimelineScrollLeft(container, appliedScrollLeft);
    pendingZoomScrollLeft = null;
    if (Math.abs(scrollLeft.value - container.scrollLeft) > 0.5) {
        scrollLeft.value = container.scrollLeft;
    }
    return true;
}


/**
 * タイムラインの水平ズーム (pixelsPerSecond) を変更する。
 * 指定秒数 (省略時は playheadSec) が画面上で動かないよう scrollLeft を合わせる。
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
    const clampedScrollLeft = Math.min(maxScrollLeft, Math.max(0, nextScrollLeft));

    // 新しい幅は React の描画後に入るので、DOM への反映は flushPendingZoomScrollLeft() に任せる
    pendingZoomScrollLeft = clampedScrollLeft;
    pixelsPerSecond.value = clampedPixelsPerSecond;
    scrollLeft.value = clampedScrollLeft;
    markProjectDirty();
}


/**
 * コンテナの scrollLeft を書き、その間に発火する scroll イベントではズームで決めた位置を signal に残す
 * @param container トラック領域のスクロールコンテナ
 * @param nextScrollLeft 載せる水平スクロール位置 (px)
 */
function writeTimelineScrollLeft(container: HTMLElement, nextScrollLeft: number): void {
    if (Math.abs(container.scrollLeft - nextScrollLeft) <= 1) {
        return;
    }
    writingTimelineScrollGeneration += 1;
    const writingGeneration = writingTimelineScrollGeneration;
    container.scrollLeft = nextScrollLeft;
    requestAnimationFrame(() => {
        if (writingGeneration === writingTimelineScrollGeneration) {
            writingTimelineScrollGeneration = 0;
        }
    });
}
