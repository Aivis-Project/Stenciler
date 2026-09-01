import { useEffect, useRef } from 'react';

import { TRACK_HEADER_WIDTH } from '~/constants';
import {
    audioFile,
    durationSec,
    pixelsPerSecond,
    playbackStartSec,
    playheadSec,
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
    const tickContainerRef = useRef<HTMLDivElement | null>(null);
    const editCursorRef = useRef<HTMLDivElement | null>(null);
    const playheadRef = useRef<HTMLDivElement | null>(null);
    // ズームに応じて主目盛りの秒数を切り替える
    const pps = pixelsPerSecond.value;
    const majorStepSec = pps > 100 ? 1 : pps > 36 ? 5 : 15;
    const totalSec = durationSec.value;
    const tickCount = Math.max(0, Math.floor(totalSec / majorStepSec) + 1);
    const isDraggingRef = useRef(false);

    useEffect(() => {
        let animationFrameId = 0;
        const update = () => {
            const currentPps = pixelsPerSecond.value;
            const sx = scrollLeft.value;
            const tickContainerNode = tickContainerRef.current;
            if (tickContainerNode !== null) {
                tickContainerNode.style.transform = `translateX(${-sx}px)`;
            }
            const editCursorNode = editCursorRef.current;
            if (editCursorNode !== null) {
                editCursorNode.style.transform = `translateX(${playbackStartSec.value * currentPps - sx}px)`;
            }
            const playheadNode = playheadRef.current;
            if (playheadNode !== null) {
                playheadNode.style.transform = `translateX(${playheadSec.value * currentPps - sx}px)`;
            }
            animationFrameId = requestAnimationFrame(update);
        };
        animationFrameId = requestAnimationFrame(update);
        return () => cancelAnimationFrame(animationFrameId);
    }, []);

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
        <div className="flex h-10 shrink-0 items-center border-b border-app bg-app-light">
            <div
                className="flex h-full min-w-0 items-center gap-2 border-r border-app bg-app-light px-4 text-xs text-app-light"
                style={{ width: TRACK_HEADER_WIDTH }}
            >
                <span className="truncate">{audioFile.value?.name ?? 'タイムライン'}</span>
            </div>
            <div
                className="relative h-full flex-1 cursor-text overflow-hidden select-none bg-app-light"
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
                    ref={tickContainerRef}
                    className="absolute inset-y-0 pointer-events-none"
                    style={{
                        width: timelineWidth.value,
                        transform: 'translateX(0)',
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
                {/* ルーラー上の編集カーソル (逆三角 + 縦線) */}
                <div
                    ref={editCursorRef}
                    className="pointer-events-none absolute bottom-0 top-0 z-[1]"
                    style={{ left: 0, willChange: 'transform' }}
                    aria-hidden
                >
                    <div
                        className="absolute bottom-0 left-1/2 -translate-x-1/2"
                        style={{
                            width: 0,
                            height: 0,
                            borderLeft: '5px solid transparent',
                            borderRight: '5px solid transparent',
                            borderTop: '7px solid rgb(156 163 175 / 0.9)',
                        }}
                    />
                    <div className="absolute bottom-[7px] left-1/2 top-0 w-px -translate-x-1/2 bg-gray-400/75" />
                </div>
                {/* ルーラー上の再生位置 (水色の逆三角) */}
                <div
                    ref={playheadRef}
                    className="pointer-events-none absolute bottom-0 top-0 z-[2]"
                    style={{ left: 0, willChange: 'transform' }}
                    aria-hidden
                >
                    <div
                        className="absolute bottom-0 left-1/2 -translate-x-1/2"
                        style={{
                            width: 0,
                            height: 0,
                            borderLeft: '5px solid transparent',
                            borderRight: '5px solid transparent',
                            borderTop: '7px solid rgb(65 162 236)',
                            filter: 'drop-shadow(0 0 4px rgba(65, 162, 236, 0.55))',
                        }}
                    />
                    <div
                        className="absolute bottom-[7px] left-1/2 top-0 w-[2px] -translate-x-1/2 bg-app-primary"
                        style={{ boxShadow: '0 0 8px rgba(65, 162, 236, 0.55)' }}
                    />
                </div>
            </div>
        </div>
    );
}
