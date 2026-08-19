import { TRACK_HEADER_WIDTH } from '~/constants';
import {
    isMarqueeSelecting,
    isRegionContextMenuOpen,
    marqueeBounds,
    orderedSpeakers,
    pixelsPerSecond,
    regions,
    selectedRegionIds,
    trackHeight,
} from '~/stores/editor';


/**
 * 複数選択と矩形選択枠をすべて解除する。
 * トラック空白クリックや Undo 復元後に使う
 */
export function clearRegionSelection(): void {
    selectedRegionIds.value = new Set();
    marqueeBounds.value = null;
}


/**
 * 単一リージョンだけを選択状態にする (通常クリック)。
 * 矩形ドラッグのプレビュー枠も消す
 *
 * @param regionId 選択するリージョン ID
 */
export function selectSingleRegion(regionId: string): void {
    selectedRegionIds.value = new Set([regionId]);
    marqueeBounds.value = null;
}


/**
 * Shift + クリックで選択集合へ追加 / 除去をトグルする。
 * 矩形ドラッグのプレビュー枠も消す
 *
 * @param regionId トグル対象のリージョン ID
 */
export function toggleRegionInSelection(regionId: string): void {
    const next = new Set(selectedRegionIds.value);
    if (next.has(regionId) === true) {
        next.delete(regionId);
    } else {
        next.add(regionId);
    }
    selectedRegionIds.value = next;
    marqueeBounds.value = null;
}


/**
 * 指定 ID 群を選択状態に置き換える。
 * 矩形プレビュー枠は確定と同時に消す (選択の見た目は各リージョンの region--selected のみ)
 *
 * @param regionIds 選択するリージョン ID 群
 */
export function selectRegions(regionIds: string[]): void {
    selectedRegionIds.value = new Set(regionIds);
    marqueeBounds.value = null;
}


/**
 * 選択中リージョンがすべて同一話者に属する場合、その話者 ID を返す。
 * 複数話者にまたがる選択ではタグ一括付与を出さない
 *
 * @returns 単一話者 ID。選択なしまたは複数話者のとき null
 */
export function getBulkTagSpeakerId(): string | null {
    const ids = selectedRegionIds.value;
    if (ids.size === 0) {
        return null;
    }
    const speakerIds = new Set<string>();
    for (const region of regions.value) {
        if (ids.has(region.id) === true) {
            speakerIds.add(region.speakerId);
        }
    }
    if (speakerIds.size !== 1) {
        return null;
    }
    return speakerIds.values().next().value ?? null;
}


/**
 * 画面座標の矩形から、タイムライン上の秒範囲とトラック行インデックス範囲へ変換する。
 *
 * @param clientLeft 矩形左端 (clientX)
 * @param clientTop 矩形上端 (clientY)
 * @param clientRight 矩形右端
 * @param clientBottom 矩形下端
 */
function clientRectToTimelineSelection(
    clientLeft: number,
    clientTop: number,
    clientRight: number,
    clientBottom: number,
): { startSec: number; endSec: number; minTrackIndex: number; maxTrackIndex: number } | null {
    const container = document.querySelector('[data-track-scroll-container]');
    if (container === null) {
        return null;
    }
    const rect = container.getBoundingClientRect();
    const scrollLeftPx = container.scrollLeft;
    const scrollTopPx = container.scrollTop;
    const pps = pixelsPerSecond.value;
    const rowHeight = trackHeight.value;
    const speakersCount = orderedSpeakers.value.length;
    if (speakersCount === 0 || pps <= 0) {
        return null;
    }

    const contentLeftPx = Math.min(clientLeft, clientRight) - rect.left + scrollLeftPx - TRACK_HEADER_WIDTH;
    const contentRightPx = Math.max(clientLeft, clientRight) - rect.left + scrollLeftPx - TRACK_HEADER_WIDTH;
    const localTopPx = Math.min(clientTop, clientBottom) - rect.top + scrollTopPx;
    const localBottomPx = Math.max(clientTop, clientBottom) - rect.top + scrollTopPx;

    const startSec = Math.max(0, contentLeftPx / pps);
    const endSec = Math.max(startSec, contentRightPx / pps);

    const rawMinTrack = Math.floor(localTopPx / rowHeight);
    const rawMaxTrack = Math.floor(localBottomPx / rowHeight);
    const minTrackIndex = Math.min(Math.max(0, rawMinTrack), speakersCount - 1);
    const maxTrackIndex = Math.min(Math.max(0, rawMaxTrack), speakersCount - 1);

    return {
        startSec,
        endSec,
        minTrackIndex: Math.min(minTrackIndex, maxTrackIndex),
        maxTrackIndex: Math.max(minTrackIndex, maxTrackIndex),
    };
}


/**
 * タイムライン選択範囲と重なるリージョン ID 群を返す。
 * 水平・垂直ともに矩形と交差するものだけ拾う
 *
 * @param selection 秒範囲とトラック行インデックス範囲
 */
function findRegionIdsInTimelineSelection(selection: {
    startSec: number;
    endSec: number;
    minTrackIndex: number;
    maxTrackIndex: number;
}): string[] {
    const speakersOrdered = orderedSpeakers.value;
    const speakerIdsInRange = new Set(
        speakersOrdered
            .filter((_, index) => index >= selection.minTrackIndex && index <= selection.maxTrackIndex)
            .map((speaker) => speaker.id),
    );

    return regions.value
        .filter((region) => (
            speakerIdsInRange.has(region.speakerId) === true
            && region.startSec < selection.endSec
            && region.endSec > selection.startSec
        ))
        .map((region) => region.id);
}


/**
 * client 座標矩形をトラックラッパ基準 px へ変換する (ドラッグ中プレビュー用)
 */
function clientRectToContentBounds(
    clientLeft: number,
    clientTop: number,
    clientRight: number,
    clientBottom: number,
): { leftPx: number; topPx: number; widthPx: number; heightPx: number } | null {
    const container = document.querySelector('[data-track-scroll-container]');
    if (container === null) {
        return null;
    }
    const rect = container.getBoundingClientRect();
    const scrollLeftPx = container.scrollLeft;
    const scrollTopPx = container.scrollTop;
    const leftPx = Math.min(clientLeft, clientRight) - rect.left + scrollLeftPx;
    const topPx = Math.min(clientTop, clientBottom) - rect.top + scrollTopPx;
    const widthPx = Math.abs(clientRight - clientLeft);
    const heightPx = Math.abs(clientBottom - clientTop);
    if (widthPx < 2 && heightPx < 2) {
        return null;
    }
    return { leftPx, topPx, widthPx: Math.max(2, widthPx), heightPx: Math.max(2, heightPx) };
}


/** 矩形選択ドラッグを開始する最小移動量 (px) */
const MARQUEE_DRAG_THRESHOLD_PX = 4;


/**
 * Shift + 左ドラッグによる矩形選択 (マーキー) を開始する。
 * TrackRow の空白 pointerdown から呼ばれ、document レベルでドラッグを追従する
 *
 * @param clientX 開始 clientX
 * @param clientY 開始 clientY
 */
export function beginMarqueeSelection(clientX: number, clientY: number): void {
    if (isMarqueeSelecting.value === true) {
        return;
    }
    // リージョン右クリックメニュー表示中は矩形選択を始めない
    if (isRegionContextMenuOpen.value === true) {
        return;
    }

    const startClientX = clientX;
    const startClientY = clientY;
    let hasExceededThreshold = false;
    isMarqueeSelecting.value = true;

    const updatePreview = (currentClientX: number, currentClientY: number): void => {
        marqueeBounds.value = clientRectToContentBounds(
            startClientX,
            startClientY,
            currentClientX,
            currentClientY,
        );
    };

    const finish = (currentClientX: number, currentClientY: number): void => {
        document.removeEventListener('pointermove', onPointerMove);
        document.removeEventListener('pointerup', onPointerUp);
        document.removeEventListener('pointercancel', onPointerCancel);
        isMarqueeSelecting.value = false;

        if (hasExceededThreshold === false) {
            marqueeBounds.value = null;
            return;
        }

        const timelineSelection = clientRectToTimelineSelection(
            startClientX,
            startClientY,
            currentClientX,
            currentClientY,
        );
        if (timelineSelection === null) {
            marqueeBounds.value = null;
            clearRegionSelection();
            return;
        }

        const regionIds = findRegionIdsInTimelineSelection(timelineSelection);
        selectRegions(regionIds);
    };

    const onPointerMove = (event: PointerEvent): void => {
        if (Math.abs(event.clientX - startClientX) >= MARQUEE_DRAG_THRESHOLD_PX
            || Math.abs(event.clientY - startClientY) >= MARQUEE_DRAG_THRESHOLD_PX) {
            hasExceededThreshold = true;
        }
        if (hasExceededThreshold === true) {
            updatePreview(event.clientX, event.clientY);
        }
    };

    const onPointerUp = (event: PointerEvent): void => {
        finish(event.clientX, event.clientY);
    };

    const onPointerCancel = (event: PointerEvent): void => {
        finish(event.clientX, event.clientY);
    };

    document.addEventListener('pointermove', onPointerMove);
    document.addEventListener('pointerup', onPointerUp);
    document.addEventListener('pointercancel', onPointerCancel);
}
