import { Icon } from '@iconify-icon/react';
import { useEffect, useRef } from 'react';

import { MAX_PIXELS_PER_SECOND, MIN_PIXELS_PER_SECOND, TRACK_HEADER_WIDTH } from '~/constants';
import { useEditorShortcuts } from '~/hooks/useEditorShortcuts';
import { usePlaybackTick } from '~/hooks/usePlaybackTick';
import {
    isLoadingProject,
    orderedSpeakers,
    scrollLeft,
    trackHeight,
    viewportWidth,
    pixelsPerSecond } from '~/stores/editor';

import EditorHeader from './EditorHeader';
import FloatingZoom from './FloatingZoom';
import PlayheadOverlay from './PlayheadOverlay';
import TimelineRuler from './TimelineRuler';
import TrackRow from './TrackRow';
import Waveform from './Waveform';


/**
 * エディタ全体のレイアウト。
 *
 * 構成:
 *  - 上: ヘッダー (再生・保存・話者設定など)
 *  - 中: タイムラインルーラー (時刻 + シークバー)
 *  - 下: 各話者ぶんのトラック行 (波形 + リージョン群)
 *  - 上に重ねて再生プレイヘッド (rAF で動く)
 *  - 右下にフローティング縦横ズーム
 *
 * 設計意図:
 *  - 再生プレイヘッドはオーバーレイにして、波形 (重い) と独立に更新できる構造にしている
 *  - スクロールはトラック領域だけが行い、ヘッダー/ルーラーは scrollLeft signal を購読して水平追従
 */
/** @useSignals */
export default function EditorScreen() {
    const trackContainerRef = useRef<HTMLDivElement | null>(null);

    useEditorShortcuts();
    usePlaybackTick();

    useEffect(() => {
        const updateViewport = () => {
            viewportWidth.value = Math.max(320, trackContainerRef.current?.clientWidth ?? window.innerWidth);
        };
        updateViewport();
        window.addEventListener('resize', updateViewport);
        return () => window.removeEventListener('resize', updateViewport);
    }, []);

    return (
        <div className="relative flex h-full flex-col">
            <EditorHeader />

            <TimelineRuler />

            <div
                ref={(element) => {
                    trackContainerRef.current = element;
                    if (element !== null) {
                        viewportWidth.value = Math.max(320, element.clientWidth);
                    }
                }}
                className="scrollbar-thin relative flex-1 overflow-auto"
                onScroll={(event) => {
                    scrollLeft.value = event.currentTarget.scrollLeft;
                    viewportWidth.value = event.currentTarget.clientWidth;
                }}
                onWheel={(event) => {
                    if (event.ctrlKey === true || event.metaKey === true) {
                        event.preventDefault();
                        const delta = event.deltaY < 0 ? 12 : -12;
                        pixelsPerSecond.value = Math.min(
                            MAX_PIXELS_PER_SECOND,
                            Math.max(MIN_PIXELS_PER_SECOND, pixelsPerSecond.value + delta),
                        );
                    }
                }}
            >
                <div className="relative">
                    {orderedSpeakers.value.map((speaker) => (
                        <TrackRow
                            key={speaker.id}
                            speaker={speaker}
                            waveformElement={<Waveform speakerId={speaker.id} />}
                        />
                    ))}
                </div>

                {/* ***** 再生位置プレイヘッド (波形より上、フローティングズームより下) *****
                    高さはトラックの合計高さに揃え、トラックがない下の空白には縦線がはみ出さないようにする */}
                <div
                    className="pointer-events-none absolute top-0"
                    style={{
                        left: TRACK_HEADER_WIDTH,
                        width: `calc(100% - ${TRACK_HEADER_WIDTH}px)`,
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
                        <span>音声と FireRedVAD 結果を読み込んでいます</span>
                    </div>
                </div>
            )}
        </div>
    );
}
