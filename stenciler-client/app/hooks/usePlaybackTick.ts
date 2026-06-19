import { useEffect } from 'react';

import { TRACK_HEADER_WIDTH } from '~/constants';
import {
    activeKeyRegions,
    audioContextSignal,
    durationSec,
    isPlaying,
    pixelsPerSecond,
    playbackOffsetSec,
    playbackStartedAt,
    playheadSec,
    regions,
    scrollLeft,
    viewportWidth,
} from '~/stores/editor';
import { endPushToTalk } from '~/utils/regions';


/**
 * 再生中に playheadSec を rAF で更新する。
 *
 * 設計意図:
 *  - playhead 自体は `<PlayheadOverlay>` が rAF で生 DOM を直接動かしているので、
 *    こちらは store の値だけ追従させるためのループ。
 *  - PTT 中のリージョン終端も同じループで都度伸ばす。
 *  - playhead が viewport の右側 (80%) に達したら scrollLeft を進めて自動ページめくり。
 */
export function usePlaybackTick(): void {
    useEffect(() => {
        let frameId = 0;
        const tick = async () => {
            try {
                const context = audioContextSignal.value;
                if (isPlaying.value === true && context !== null) {
                    const elapsedSec = context.currentTime - playbackStartedAt.value;
                    const nextSec = Math.min(durationSec.value, playbackOffsetSec.value + elapsedSec);
                    playheadSec.value = nextSec;

                    // ***** 自動ページめくり *****
                    // playhead が viewport の 80% に達したら scrollLeft を 70% 分進める。
                    // 終端まで達してから一気に飛ぶのではなく、ちょい前で先回りすると DAW らしい感覚になる
                    const visibleWidthPx = Math.max(0, viewportWidth.value - TRACK_HEADER_WIDTH);
                    const playheadPx = nextSec * pixelsPerSecond.value;
                    const visibleStartPx = scrollLeft.value;
                    const visibleEndPx = visibleStartPx + visibleWidthPx;
                    if (visibleWidthPx > 0 && playheadPx > visibleStartPx + visibleWidthPx * 0.8) {
                        const nextScrollLeft = Math.max(0, playheadPx - visibleWidthPx * 0.1);
                        // 大きく飛ばないように上限を「現在のスクロール + 1ページ分」に絞る
                        const cappedScrollLeft = Math.min(nextScrollLeft, visibleEndPx);
                        scrollLeft.value = cappedScrollLeft;
                    }

                    // ***** PTT 中のリージョン終端を再生位置に追従して伸ばす *****
                    const active = activeKeyRegions.value;
                    const activeEntries = Object.entries(active);
                    if (activeEntries.length > 0) {
                        const activeIds = new Set(activeEntries.map(([, entry]) => entry.regionId));
                        regions.value = regions.value.map((region) => (
                            activeIds.has(region.id) ? { ...region, endSec: nextSec } : region
                        ));
                        if (nextSec >= durationSec.value) {
                            for (const [key] of activeEntries) {
                                endPushToTalk(key);
                            }
                        }
                    }
                }
            } catch (error) {
                console.error('Playback tick failed:', error);
            }
            frameId = requestAnimationFrame(() => void tick());
        };
        frameId = requestAnimationFrame(() => void tick());
        return () => cancelAnimationFrame(frameId);
    }, []);
}
