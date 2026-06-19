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
 *  - これにより波形は「ズーム・スクロール・話者色変更」のときだけ描き直しでよくなり、
 *    プレイヘッドだけが毎フレーム動く形にできる
 */
export default function PlayheadOverlay() {
    const playheadRef = useRef<HTMLDivElement | null>(null);
    const startMarkerRef = useRef<HTMLDivElement | null>(null);

    useEffect(() => {
        let animationFrameId = 0;
        const update = () => {
            const pps = pixelsPerSecond.value;
            const sx = scrollLeft.value;
            // playhead を実画面上の位置に直接書く (React 経由しない)
            const playheadNode = playheadRef.current;
            if (playheadNode !== null) {
                playheadNode.style.transform = `translateX(${playheadSec.value * pps - sx}px)`;
            }
            const startMarkerNode = startMarkerRef.current;
            if (startMarkerNode !== null) {
                // 再生開始位置 (DAW 流の Stop で戻る場所) を薄い縦線で示す
                startMarkerNode.style.transform = `translateX(${playbackStartSec.value * pps - sx}px)`;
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
            {/* 再生開始時の位置を示す薄い縦線 (DAW で言う Stop で戻る場所のマーカー) */}
            <div
                ref={startMarkerRef}
                className="absolute top-0 h-full w-px bg-app-primary/35"
                style={{ left: 0, willChange: 'transform' }}
            />
            {/* メインの再生バー */}
            <div
                ref={playheadRef}
                className="absolute top-0 h-full w-[2px] bg-app-primary"
                style={{ left: 0, willChange: 'transform', boxShadow: '0 0 8px rgba(65, 162, 236, 0.55)' }}
            />
        </div>
    );
}
