import { useEffect } from 'react';

import {
    activeKeyRegions,
    activeMaskRegions,
    audioContextSignal,
    durationSec,
    isPlaying,
    isSkipUnselectedEnabled,
    playbackOffsetSec,
    playbackStartedAt,
    playheadSec,
    regions,
} from '~/stores/editor';
import { isMaskedSecond, startPlayback } from '~/utils/playback';
import { endPushToTalk } from '~/utils/regions';


/**
 * 再生中に playheadSec を rAF で更新する。
 *
 * 設計意図:
 *  - playhead 自体は `<PlayheadOverlay>` が rAF で生 DOM を直接動かしているので、
 *    こちらは store の値だけ追従させるためのループ。
 *  - PTT 中のリージョン終端も同じループで都度伸ばす。
 *  - 「選択区間だけ再生」ON 時は、非選択秒に達したら次のソロマスクへジャンプする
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

                    if (isSkipUnselectedEnabled.value === true
                        && activeMaskRegions.value.length > 0
                        && isMaskedSecond(nextSec) === false) {
                        // 非選択区間に入ったら、次の選択区間頭へ飛ばす
                        const nextMask = activeMaskRegions.value.find((region) => region.startSec > nextSec);
                        if (nextMask !== undefined) {
                            await startPlayback(nextMask.startSec);
                            playheadSec.value = nextMask.startSec;
                        } else {
                            playheadSec.value = nextSec;
                        }
                    } else {
                        playheadSec.value = nextSec;
                    }

                    // PTT 中のリージョン終端を再生位置に追従して伸ばす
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
