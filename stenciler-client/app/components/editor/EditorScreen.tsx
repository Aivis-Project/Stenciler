import { Icon } from '@iconify-icon/react';
import { effect } from '@preact/signals-react';
import { useEffect, useLayoutEffect, useRef } from 'react';

import { TRACK_HEADER_WIDTH } from '~/constants';
import { useDraggingCursor } from '~/hooks/useDraggingCursor';
import { useEditorShortcuts } from '~/hooks/useEditorShortcuts';
import { usePlaybackTick } from '~/hooks/usePlaybackTick';
import { useUnsavedChangesGuard } from '~/hooks/useUnsavedChangesGuard';
import {
    isLoadingProject,
    orderedSpeakers,
    pixelsPerSecond,
    scrollLeft,
    timelineWidth,
    trackHeight,
    viewportWidth,
} from '~/stores/editor';
import {
    flushPendingZoomScrollLeft,
    setTimelineZoom,
    shouldIgnoreTimelineScrollEvent,
} from '~/utils/timeline-zoom';

import EditorHeader from './EditorHeader';
import FloatingZoom from './FloatingZoom';
import MarqueeSelection from './MarqueeSelection';
import PlayheadOverlay from './PlayheadOverlay';
import TimelineRuler from './TimelineRuler';
import TrackRow from './TrackRow';
import Waveform from './Waveform';


/**
 * エディタ全体のレイアウト。
 *
 * 設計:
 *  - playhead overlay は scrollContainer の **外** に出して固定配置する。
 *    scrollContainer の中に絶対配置すると、絶対要素も中身と一緒にスクロールしてしまい画面外に出てしまう
 *  - playhead overlay と scrollContainer は同じ親 (track-area-wrapper) を持つ兄弟関係。
 *    overlay 内部で scrollLeft を読んで位置計算する
 */
/** @useSignals */
export default function EditorScreen() {
    const trackContainerRef = useRef<HTMLDivElement | null>(null);

    useEditorShortcuts();
    usePlaybackTick();
    useDraggingCursor();
    useUnsavedChangesGuard();

    useEffect(() => {
        const updateViewport = () => {
            viewportWidth.value = Math.max(320, trackContainerRef.current?.clientWidth ?? window.innerWidth);
        };
        updateViewport();
        window.addEventListener('resize', updateViewport);
        return () => window.removeEventListener('resize', updateViewport);
    }, []);

    useEffect(() => {
        const node = trackContainerRef.current;
        if (node === null) {
            return;
        }
        // Cmd/Ctrl + ホイールでズームするときは縦スクロールを抑止する (passive: false が必要)
        const onWheel = (event: WheelEvent) => {
            if (event.ctrlKey === true || event.metaKey === true) {
                event.preventDefault();
                const delta = event.deltaY < 0 ? 12 : -12;
                setTimelineZoom(pixelsPerSecond.value + delta);
            }
        };
        node.addEventListener('wheel', onWheel, { passive: false });
        return () => node.removeEventListener('wheel', onWheel);
    }, []);

    // ズームで幅が描画された直後に、プレイヘッドが画面上で動かない scrollLeft を載せる
    useLayoutEffect(() => {
        const node = trackContainerRef.current;
        if (node === null) {
            return;
        }
        if (flushPendingZoomScrollLeft(node) === false) {
            // 描画直後でも幅が追いつかないときは、次フレームで今の幅の上限まで載せる
            requestAnimationFrame(() => {
                flushPendingZoomScrollLeft(node, true);
            });
        }
    });

    // signal の値変更を scrollContainer の物理スクロール位置に反映する (自動ページめくり用)
    useEffect(() => {
        const node = trackContainerRef.current;
        if (node === null) {
            return;
        }
        // React の再レンダリングを介さず、自動ページめくりによる signal の変更だけを物理スクロール位置へ同期する
        return effect(() => {
            const desiredScrollLeft = scrollLeft.value;
            // ズームで決めた位置は、幅が描画されてから useLayoutEffect で載せる
            if (shouldIgnoreTimelineScrollEvent() === true) {
                return;
            }
            if (Math.abs(node.scrollLeft - desiredScrollLeft) > 1) {
                node.scrollLeft = desiredScrollLeft;
            }
        });
    }, []);

    return (
        <div className="relative flex h-full flex-col">
            <EditorHeader />

            <TimelineRuler />

            {/* ***** トラック領域ラッパ: scrollContainer と playhead overlay を兄弟として持つ ***** */}
            <div className="relative flex-1 overflow-hidden">
                <div
                    ref={trackContainerRef}
                    data-track-scroll-container
                    className="scrollbar-wide absolute inset-0 overflow-auto"
                    onScroll={(event) => {
                        // ズームで決めた scrollLeft は、幅が描画されるまで signal に残す
                        if (shouldIgnoreTimelineScrollEvent() === true) {
                            return;
                        }
                        scrollLeft.value = event.currentTarget.scrollLeft;
                        // スクロールだけでは通常変わらない幅は、実際に変化した場合だけ signal へ反映する
                        if (viewportWidth.value !== event.currentTarget.clientWidth) {
                            viewportWidth.value = event.currentTarget.clientWidth;
                        }
                    }}
                >
                    {/* トラックを縦に並べるラッパ: 実幅を timelineWidth + ヘッダー幅で持たせる */}
                    <div
                        className="relative"
                        style={{ width: TRACK_HEADER_WIDTH + timelineWidth.value }}
                    >
                        {orderedSpeakers.value.map((speaker) => (
                            <TrackRow
                                key={speaker.id}
                                speaker={speaker}
                                waveformElement={<Waveform speakerId={speaker.id} />}
                            />
                        ))}
                        <MarqueeSelection />
                    </div>
                </div>

                {/* ***** 再生位置プレイヘッド: scrollContainer の外側 (兄弟) に置く *****
                    こうしないと scrollContainer 内の絶対要素は中身と一緒に水平方向にスクロールしてしまう */}
                <div
                    className="pointer-events-none absolute top-0"
                    style={{
                        left: TRACK_HEADER_WIDTH,
                        right: 0,
                        height: orderedSpeakers.value.length * trackHeight.value,
                    }}
                >
                    <PlayheadOverlay />
                </div>
            </div>

            <FloatingZoom />

            {isLoadingProject.value === true && (
                <div className="fixed inset-0 z-40 flex items-center justify-center bg-app-dark/70 backdrop-blur">
                    <div className="flex items-center gap-3 rounded-lg border border-app-light bg-app-light px-6 py-5 shadow-card">
                        <Icon icon="solar:refresh-bold" width={28} className="shrink-0 animate-spin text-app-primary" />
                        <span>音声を読み込み、発話と歌唱・音楽を検出しています</span>
                    </div>
                </div>
            )}
        </div>
    );
}
