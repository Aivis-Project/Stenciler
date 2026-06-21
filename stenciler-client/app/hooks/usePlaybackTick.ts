import { useEffect } from 'react';

import {
    activeKeyRegions,
    audioContextSignal,
    durationSec,
    isPlaying,
    playbackOffsetSec,
    playbackRate,
    playbackStartedAt,
    playheadSec,
    regions,
} from '~/stores/editor';
import { syncScrollToPlayheadDuringPlayback } from '~/utils/playback';
import { endPushToTalk } from '~/utils/regions';


/**
 * 再生中に playheadSec を rAF で更新する。
 *
 * 設計意図:
 *  - playhead 自体は `<PlayheadOverlay>` が rAF で生 DOM を直接動かしているので、
 *    こちらは store の値だけ追従させるためのループ。
 *  - PTT 中のリージョン終端も同じループで都度伸ばす。
 *  - シーク線が右端ののりしろ内に入ったら 1 ページ分だけ即スクロール (連続追従はしない)
 */
export function usePlaybackTick(): void {
    useEffect(() => {
        let frameId = 0;
        const tick = async () => {
            try {
                const context = audioContextSignal.value;
                if (isPlaying.value === true && context !== null) {
                    const elapsedSec = (context.currentTime - playbackStartedAt.value) * playbackRate.value;
                    const nextSec = Math.min(durationSec.value, playbackOffsetSec.value + elapsedSec);
                    playheadSec.value = nextSec;

                    syncScrollToPlayheadDuringPlayback();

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
