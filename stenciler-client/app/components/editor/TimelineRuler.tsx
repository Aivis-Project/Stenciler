import { useRef } from 'react';

import { TRACK_HEADER_WIDTH } from '~/constants';
import {
    audioFile,
    durationSec,
    pixelsPerSecond,
    scrollLeft,
    timelineWidth,
} from '~/stores/editor';
import { formatRulerTime } from '~/utils/format';
import { seek } from '~/utils/playback';
import { snapSecond } from '~/utils/snapping';


/**
 * タイムライン上部に並ぶ時刻ルーラー (秒の目盛り)。
 * クリックまたはドラッグでシーク位置をリアルタイムに動かせる (mouseup 待たずに追随)。
 *
 * 設計意図:
 *  - ズームに応じて目盛り間隔を可変にし、画面が秒数だらけ・あるいはスカスカにならないよう
 *    「視認できる程度の主要刻み」だけを描画する
 *  - DAW のシークバーは普通クリックでもドラッグでもリアルタイムに動くので、その操作感を再現する
 */
/** @useSignals */
export default function TimelineRuler() {
    // ズームに応じて主目盛りの秒数を切り替える
    const pps = pixelsPerSecond.value;
    const majorStepSec = pps > 100 ? 1 : pps > 36 ? 5 : 15;
    const totalSec = durationSec.value;
    const tickCount = Math.max(0, Math.floor(totalSec / majorStepSec) + 1);
    const isDraggingRef = useRef(false);

    const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
        if (event.button !== 0) {
            return;
        }
        isDraggingRef.current = true;
        (event.currentTarget as HTMLElement).setPointerCapture?.(event.pointerId);
        const rect = event.currentTarget.getBoundingClientRect();
        const localX = event.clientX - rect.left;
        seek(snapSecond((localX + scrollLeft.value) / pixelsPerSecond.value));
    };

    const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
        if (isDraggingRef.current === false) {
            return;
        }
        const rect = event.currentTarget.getBoundingClientRect();
        const localX = event.clientX - rect.left;
        seek(snapSecond((localX + scrollLeft.value) / pixelsPerSecond.value));
    };

    const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
        isDraggingRef.current = false;
        (event.currentTarget as HTMLElement).releasePointerCapture?.(event.pointerId);
    };

    return (
        <div className="flex h-10 shrink-0 items-center border-b border-app bg-app-light/70">
            <div
                className="flex h-full min-w-0 items-center gap-2 border-r border-app px-4 text-xs text-app-light"
                style={{ width: TRACK_HEADER_WIDTH }}
            >
                <span className="truncate">{audioFile.value?.name ?? 'タイムライン'}</span>
            </div>
            <div
                className="relative h-full flex-1 cursor-text overflow-hidden select-none"
                role="slider"
                tabIndex={0}
                aria-label="再生位置"
                aria-valuemin={0}
                aria-valuemax={totalSec}
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onPointerCancel={() => { isDraggingRef.current = false; }}
            >
                <div
                    className="absolute inset-y-0 pointer-events-none"
                    style={{
                        width: timelineWidth.value,
                        transform: `translateX(${-scrollLeft.value}px)`,
                    }}
                >
                    {Array.from({ length: tickCount }).map((_, index) => {
                        const second = index * majorStepSec;
                        return (
                            <div
                                key={index}
                                className="absolute top-0 flex h-full flex-col justify-end gap-1"
                                style={{ left: second * pps }}
                            >
                                <span className="px-1 text-xs text-app-placeholder">{formatRulerTime(second)}</span>
                            </div>
                        );
                    })}
                </div>
            </div>
        </div>
    );
}
