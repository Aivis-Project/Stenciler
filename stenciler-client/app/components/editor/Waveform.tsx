import { effect } from '@preact/signals-react';
import { useEffect, useRef } from 'react';

import {
    audioBufferSignal,
    audioEventSegments,
    durationSec,
    pixelsPerSecond,
    scrollLeft,
    speakers,
    timelineCanvasWidth,
    trackHeight,
    viewportWidth,
} from '~/stores/editor';

import type { AudioEventSegment } from '~/types';


/** 発話以外の音響イベント (歌唱・音楽) を示す帯の高さ (px) */
const NON_SPEECH_EVENT_BAND_HEIGHT_PX = 3;


type WaveformProps = {
    speakerId: string;
};


/**
 * 単一トラックの波形を Canvas に描画するコンポーネント。
 * 設計:
 *  - Canvas は viewport 幅ぶんだけ用意して、`left: scrollLeft` で水平方向に「親 div の中で」追従させる。
 *    トラックコンテナ自体は `timelineWidth` の幅を持つので、画面を超えた領域はスクロールで露出する。
 *  - 描画範囲は「現在の scrollLeft から viewport 幅ぶん」だけにし、毎フレーム全幅を走らせない。
 *  - スクロール座標は低レベルの `effect()` で購読し、React コンポーネントの再評価を介さず Canvas へ反映する。
 *  - 同じ描画フレーム内の座標変更は `requestAnimationFrame()` でまとめ、最後のスクロール位置だけを描く。
 *  - playhead は描かない (上位の `<PlayheadOverlay>` が rAF で別途動かす)。
 */
/** @useSignals */
export default function Waveform({ speakerId }: WaveformProps) {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);

    // ***** 依存値の取り出し (useEffect deps に効かせるため明示変数化) *****
    const buffer = audioBufferSignal.value;
    const speakerColor = speakers.value.find((item) => item.id === speakerId)?.color ?? '#41A2EC';
    const pps = pixelsPerSecond.value;
    const segments = audioEventSegments.value;
    const canvasWidth = timelineCanvasWidth.value;
    const height = trackHeight.value;
    const duration = durationSec.value;
    const viewport = viewportWidth.value;

    useEffect(() => {
        const canvas = canvasRef.current;
        if (canvas === null || buffer === null) {
            return;
        }
        let animationFrameId: number | null = null;
        // スクロール signal の購読と Canvas 描画を React ツリーから分離し、全トラックのコンポーネント再評価を伴わない描画経路にする
        const dispose = effect(() => {
            const scrollX = scrollLeft.value;
            if (animationFrameId !== null) {
                cancelAnimationFrame(animationFrameId);
            }
            animationFrameId = requestAnimationFrame(() => {
                canvas.style.left = `${scrollX}px`;
                drawWaveform(canvas, {
                    buffer,
                    color: speakerColor,
                    pixelsPerSecond: pps,
                    scrollLeft: scrollX,
                    audioEventSegmentsList: segments,
                    duration,
                    cssWidth: Math.max(1, canvasWidth),
                    cssHeight: Math.max(1, height),
                });
                animationFrameId = null;
            });
        });
        return () => {
            dispose();
            if (animationFrameId !== null) {
                cancelAnimationFrame(animationFrameId);
            }
        };
    }, [buffer, speakerColor, pps, canvasWidth, height, duration, viewport, segments]);

    return (
        <canvas
            ref={canvasRef}
            className="pointer-events-none absolute top-0"
            style={{
                left: 0,
                width: canvasWidth,
                height: height,
            }}
        />
    );
}


type DrawOptions = {
    buffer: AudioBuffer;
    color: string;
    pixelsPerSecond: number;
    scrollLeft: number;
    audioEventSegmentsList: AudioEventSegment[];
    duration: number;
    cssWidth: number;
    cssHeight: number;
};


type WaveformPeakChunk = {
    minimums: Float32Array;
    maximums: Float32Array;
};


/** 音声波形のピクセル単位の最小値と最大値を、音声バッファとズーム倍率ごとに再利用するキャッシュ */
class WaveformPeakCache {
    static readonly CHUNK_WIDTH_PX = 256;
    private static readonly MAX_ZOOM_LEVELS = 3;
    private static readonly cache = new WeakMap<AudioBuffer, Map<number, Map<number, WaveformPeakChunk>>>();

    /**
     * 指定したタイムライン上のピクセルを含むピーク値チャンクを返す。
     * 同じ音声波形を描く複数トラックが元音声サンプルの走査結果を共有するため、スクロール中のサンプル走査回数は表示トラック数に比例しない。
     * @param buffer 描画元の音声バッファ
     * @param pixelsPerSecond 1秒あたりのタイムライン幅
     * @param timelinePixel タイムライン全体を基準にしたピクセル位置
     * @returns 指定位置を含むピーク値チャンク
     */
    static getChunk(buffer: AudioBuffer, pixelsPerSecond: number, timelinePixel: number): WaveformPeakChunk {
        let zoomCache = WaveformPeakCache.cache.get(buffer);
        if (zoomCache === undefined) {
            zoomCache = new Map();
            WaveformPeakCache.cache.set(buffer, zoomCache);
        }

        let chunkCache = zoomCache.get(pixelsPerSecond);
        if (chunkCache === undefined) {
            // 操作中に多数のズーム倍率を通過しても、最大3種類だけを残してメモリ使用量を一定範囲に収める
            if (zoomCache.size >= WaveformPeakCache.MAX_ZOOM_LEVELS) {
                zoomCache.delete(zoomCache.keys().next().value as number);
            }
            chunkCache = new Map();
            zoomCache.set(pixelsPerSecond, chunkCache);
        }

        const chunkIndex = Math.floor(timelinePixel / WaveformPeakCache.CHUNK_WIDTH_PX);
        let chunk = chunkCache.get(chunkIndex);
        if (chunk !== undefined) {
            return chunk;
        }

        // 未表示領域まで先回りして計算せず、スクロールで露出した小さな範囲だけを一度走査する
        const channel = buffer.getChannelData(0);
        const samplesPerPixel = buffer.sampleRate / pixelsPerSecond;
        const chunkStartPixel = chunkIndex * WaveformPeakCache.CHUNK_WIDTH_PX;
        const minimums = new Float32Array(WaveformPeakCache.CHUNK_WIDTH_PX);
        const maximums = new Float32Array(WaveformPeakCache.CHUNK_WIDTH_PX);
        for (let localPixel = 0; localPixel < WaveformPeakCache.CHUNK_WIDTH_PX; localPixel += 1) {
            const currentTimelinePixel = chunkStartPixel + localPixel;
            const startSample = Math.max(0, Math.floor(currentTimelinePixel * samplesPerPixel));
            const endSample = Math.min(channel.length, Math.floor((currentTimelinePixel + 1) * samplesPerPixel));
            let minimum = 0;
            let maximum = 0;
            for (let sampleIndex = startSample; sampleIndex < endSample; sampleIndex += 1) {
                const sample = channel[sampleIndex] ?? 0;
                minimum = Math.min(minimum, sample);
                maximum = Math.max(maximum, sample);
            }
            minimums[localPixel] = minimum;
            maximums[localPixel] = maximum;
        }
        chunk = { minimums, maximums };
        chunkCache.set(chunkIndex, chunk);
        return chunk;
    }
}


/**
 * Canvas に対する実描画ルーチン。
 *
 * 描画レイヤーは下から順に:
 *  1. 基本背景
 *  2. 発話のない区間にうっすら暗背景を重ねる
 *  3. 主要時間グリッド
 *  4. 発話区間の境界線 (話者色の半透明)
 *  5. 発話以外の音響イベント (歌唱・音楽) を上端の帯で示す
 *  6. 波形
 */
function drawWaveform(canvas: HTMLCanvasElement, options: DrawOptions): void {
    const { buffer, color, pixelsPerSecond, scrollLeft, audioEventSegmentsList, duration, cssWidth, cssHeight } = options;
    const context = canvas.getContext('2d');
    if (context === null) {
        return;
    }

    const devicePixelRatio = window.devicePixelRatio || 1;
    const physicalWidth = Math.max(1, Math.floor(cssWidth * devicePixelRatio));
    const physicalHeight = Math.max(1, Math.floor(cssHeight * devicePixelRatio));
    if (canvas.width !== physicalWidth || canvas.height !== physicalHeight) {
        canvas.width = physicalWidth;
        canvas.height = physicalHeight;
    }

    const visibleStartSec = scrollLeft / pixelsPerSecond;
    const visibleDurationSec = cssWidth / pixelsPerSecond;
    const visibleEndSec = visibleStartSec + visibleDurationSec;

    // ***** Step 1: 基本背景 *****
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, physicalWidth, physicalHeight);
    context.scale(devicePixelRatio, devicePixelRatio);
    context.fillStyle = 'rgba(32, 35, 39, 0.96)';
    context.fillRect(0, 0, cssWidth, cssHeight);

    // ***** Step 2: 発話のない区間の暗背景 *****
    // 発話区間「以外」に暗背景を重ねて、可読性を上げつつ波形は読める強さに留める
    // 歌唱や音楽はアノテーション対象ではないので、ここでは発話区間だけを明るく残す
    const speechSegments = audioEventSegmentsList.filter((segment) => segment.event === 'speech');
    context.fillStyle = 'rgba(0, 0, 0, 0.28)';
    let previousEndSec = 0;
    for (const segment of speechSegments) {
        if (segment.startSec > previousEndSec) {
            paintSilenceRange(context, previousEndSec, segment.startSec, pixelsPerSecond, scrollLeft, cssWidth, cssHeight);
        }
        previousEndSec = Math.max(previousEndSec, segment.endSec);
    }
    if (previousEndSec < duration) {
        paintSilenceRange(context, previousEndSec, duration, pixelsPerSecond, scrollLeft, cssWidth, cssHeight);
    }

    // ***** Step 3: 主要時間グリッド *****
    const majorStepSec = pixelsPerSecond > 100 ? 1 : pixelsPerSecond > 36 ? 5 : 15;
    context.strokeStyle = 'rgba(255, 255, 255, 0.10)';
    context.lineWidth = 1;
    for (let second = Math.floor(visibleStartSec / majorStepSec) * majorStepSec; second <= visibleEndSec; second += majorStepSec) {
        const x = Math.round(second * pixelsPerSecond - scrollLeft) + 0.5;
        context.beginPath();
        context.moveTo(x, 0);
        context.lineTo(x, cssHeight);
        context.stroke();
    }

    // ***** Step 4: 発話区間の境界線 *****
    context.strokeStyle = `${color}88`;
    context.lineWidth = 1;
    for (const segment of speechSegments) {
        if (segment.endSec < visibleStartSec || segment.startSec > visibleEndSec) {
            continue;
        }
        for (const boundarySec of [segment.startSec, segment.endSec]) {
            const x = Math.round(boundarySec * pixelsPerSecond - scrollLeft) + 0.5;
            context.beginPath();
            context.moveTo(x, 0);
            context.lineTo(x, cssHeight);
            context.stroke();
        }
    }

    // ***** Step 5: 発話以外の音響イベントの帯 *****
    // 歌唱や音楽の位置が分かると、提案が途切れている理由や結合されない理由を目で追える
    // 波形を隠さないよう上端の細い帯だけに描く
    context.fillStyle = 'rgba(240, 176, 96, 0.55)';
    for (const segment of audioEventSegmentsList) {
        if (segment.event === 'speech' || segment.endSec < visibleStartSec || segment.startSec > visibleEndSec) {
            continue;
        }
        const startX = segment.startSec * pixelsPerSecond - scrollLeft;
        const endX = segment.endSec * pixelsPerSecond - scrollLeft;
        context.fillRect(startX, 0, Math.max(1, endX - startX), NON_SPEECH_EVENT_BAND_HEIGHT_PX);
    }

    // ***** Step 6: 波形 (mono に縮約して描く) *****
    context.strokeStyle = 'rgba(251, 238, 234, 0.74)';
    context.lineWidth = 1;
    context.beginPath();
    const centerY = cssHeight / 2;
    const amplitudeScale = centerY * 0.9;
    for (let x = 0; x < cssWidth; x += 1) {
        const timelinePixel = Math.max(0, Math.floor(scrollLeft + x));
        const chunk = WaveformPeakCache.getChunk(buffer, pixelsPerSecond, timelinePixel);
        const localPixel = timelinePixel % WaveformPeakCache.CHUNK_WIDTH_PX;
        context.moveTo(x, centerY + (chunk.minimums[localPixel] ?? 0) * amplitudeScale);
        context.lineTo(x, centerY + (chunk.maximums[localPixel] ?? 0) * amplitudeScale);
    }
    context.stroke();
    context.setTransform(1, 0, 0, 1, 0, 0);
}


/**
 * 単一の無音区間 (秒範囲) を canvas 上の x 範囲に変換して塗る。
 * 可視範囲外なら何もしない
 */
function paintSilenceRange(
    context: CanvasRenderingContext2D,
    startSec: number,
    endSec: number,
    pixelsPerSecond: number,
    scrollLeft: number,
    cssWidth: number,
    cssHeight: number,
): void {
    const startX = Math.round(startSec * pixelsPerSecond - scrollLeft);
    const endX = Math.round(endSec * pixelsPerSecond - scrollLeft);
    if (endX < 0 || startX > cssWidth) {
        return;
    }
    const clampedStartX = Math.max(0, startX);
    const clampedEndX = Math.min(cssWidth, endX);
    context.fillRect(clampedStartX, 0, clampedEndX - clampedStartX, cssHeight);
}
