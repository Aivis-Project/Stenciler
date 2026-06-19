import { Icon } from '@iconify-icon/react';
import { useEffect, useRef } from 'react';

import { MAX_PIXELS_PER_SECOND, MIN_PIXELS_PER_SECOND, TRACK_HEADER_WIDTH } from '~/constants';
import { useDraggingCursor } from '~/hooks/useDraggingCursor';
import { useEditorShortcuts } from '~/hooks/useEditorShortcuts';
import { usePlaybackTick } from '~/hooks/usePlaybackTick';
import {
    isLoadingProject,
    orderedSpeakers,
    pixelsPerSecond,
    scrollLeft,
    timelineWidth,
    trackHeight,
    viewportWidth,
} from '~/stores/editor';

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
 *  - 上: ヘッダー (再生・保存・話者設定・ショートカット案内)
 *  - 中: タイムラインルーラー (時刻 + シークバー、本体と同じスクロール量で水平追従)
 *  - 下: 各話者ぶんのトラック行 (波形 + リージョン群)。横は水平スクロール可能
 *  - 重ねて再生プレイヘッド (rAF で動く)
 *  - 右下にフローティング縦横ズーム
 *
 * 設計:
 *  - トラックは `width = TRACK_HEADER_WIDTH + timelineWidth` の実幅を持ち、scrollContainer 内で水平スクロール
 *  - PlayheadOverlay は scrollContainer 直下の絶対配置子。scrollLeft の変化を内部で差し引いて表示
 */
/** @useSignals */
export default function EditorScreen() {
    const trackContainerRef = useRef<HTMLDivElement | null>(null);

    useEditorShortcuts();
    usePlaybackTick();
    useDraggingCursor();

    useEffect(() => {
        const updateViewport = () => {
            viewportWidth.value = Math.max(320, trackContainerRef.current?.clientWidth ?? window.innerWidth);
        };
        updateViewport();
        window.addEventListener('resize', updateViewport);
        return () => window.removeEventListener('resize', updateViewport);
    }, []);

    // signal の値変更を scrollContainer の物理スクロール位置に反映する (自動ページめくり用)
    // signals-react-transform が hot path で購読を検知するので、useEffect の依存配列には載せない
    const trackContainerSetterRef = useRef<HTMLDivElement | null>(null);
    const desiredScrollLeft = scrollLeft.value;
    useEffect(() => {
        const node = trackContainerSetterRef.current;
        if (node === null) {
            return;
        }
        if (Math.abs(node.scrollLeft - desiredScrollLeft) > 1) {
            node.scrollLeft = desiredScrollLeft;
        }
    }, [desiredScrollLeft]);

    return (
        <div className="relative flex h-full flex-col">
            <EditorHeader />

            <TimelineRuler />

            <div
                ref={(element) => {
                    trackContainerRef.current = element;
                    trackContainerSetterRef.current = element;
                    if (element !== null) {
                        viewportWidth.value = Math.max(320, element.clientWidth);
                    }
                }}
                className="scrollbar-wide relative flex-1 overflow-auto"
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
                </div>

                {/* ***** 再生位置プレイヘッド: scrollContainer の中で TRACK_HEADER_WIDTH 以降に固定描画 *****
                    親は scrollContainer (relative)、子内部で scrollLeft を引いて表示位置を計算する */}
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
