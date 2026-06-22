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
} from '~/stores/editor';
import { syncScrollToPlayheadDuringPlayback } from '~/utils/playback';
import { endPushToTalk, extendActivePttRegions } from '~/utils/regions';


/**
 * 再生中に playheadSec を rAF で更新する。
 *
 * 設計意図:
 *  - playhead 自体は `<PlayheadOverlay>` が rAF で生 DOM を直接動かしているので、
 *    こちらは store の値だけ追従させるためのループ。
 *  - PTT 中のリージョン終端も同じループで都度伸ばす。
 *  - シーク線が可視領域の右端に完全到達したら 1 ページめくり (REAPER 流)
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

                    // ***** PTT 中のリージョン範囲を再生位置に追従して伸縮する *****
                    extendActivePttRegions(nextSec);
                    const activeEntries = Object.entries(activeKeyRegions.value);
                    if (activeEntries.length > 0 && nextSec >= durationSec.value) {
                        for (const [key] of activeEntries) {
                            endPushToTalk(key);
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
