import { useEffect, useRef } from 'react';

import {
    pixelsPerSecond,
    playbackStartSec,
    playheadSec,
    scrollLeft,
    timelineWidth,
} from '~/stores/editor';


/**
 * 再生位置 (playhead) を絶対配置の縦線で描く専用レイヤー。
 *
 * 設計意図:
 *  - 16ms 毎に signal.value を React 経由でレンダリングし直すと、波形 (Canvas) の再描画も巻き込んで重い。
 *  - そこで playhead は signal 購読を切り離し、生 DOM への style.transform 書き換えだけにする。
 *    描画は requestAnimationFrame ループで自前駆動して、ブラウザの描画フレームに乗せる。
 *  - 灰色の編集カーソル (playbackStartSec) と水色の再生位置線 (playheadSec) を重ね、
 *    停止中は同位置で水色が上、再生中は水色だけが進む
 */
export default function PlayheadOverlay() {
    const editCursorRef = useRef<HTMLDivElement | null>(null);
    const playheadRef = useRef<HTMLDivElement | null>(null);

    useEffect(() => {
        let animationFrameId = 0;
        const update = () => {
            const pps = pixelsPerSecond.value;
            const sx = scrollLeft.value;
            const editCursorNode = editCursorRef.current;
            if (editCursorNode !== null) {
                editCursorNode.style.transform = `translateX(${playbackStartSec.value * pps - sx}px)`;
            }
            const playheadNode = playheadRef.current;
            if (playheadNode !== null) {
                playheadNode.style.transform = `translateX(${playheadSec.value * pps - sx}px)`;
            }
            animationFrameId = requestAnimationFrame(update);
        };
        animationFrameId = requestAnimationFrame(update);
        return () => cancelAnimationFrame(animationFrameId);
    }, []);

    return (
        <div
            className="pointer-events-none absolute inset-0 overflow-hidden"
            style={{ width: timelineWidth.value }}
            aria-hidden
        >
            {/* 編集カーソルの縦線 (逆三角はルーラー側だけに描く) */}
            <div
                ref={editCursorRef}
                className="absolute top-0 z-[1] h-full w-px bg-gray-400/75"
                style={{ left: 0, willChange: 'transform' }}
            />
            {/* 再生位置の水色線 (停止中は編集カーソルの上に重なる) */}
            <div
                ref={playheadRef}
                className="absolute top-0 z-[2] h-full w-[2px] bg-app-primary"
                style={{ left: 0, willChange: 'transform', boxShadow: '0 0 8px rgba(65, 162, 236, 0.55)' }}
            />
        </div>
    );
}
