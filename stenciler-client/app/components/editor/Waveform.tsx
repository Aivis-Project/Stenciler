import { useEffect, useRef } from 'react';

import {
    audioBufferSignal,
    durationSec,
    pixelsPerSecond,
    scrollLeft,
    speakers,
    timelineCanvasWidth,
    trackHeight,
    vadSegments,
    viewportWidth,
} from '~/stores/editor';


type WaveformProps = {
    speakerId: string;
};


/**
 * 単一トラックの波形を Canvas に描画するコンポーネント。
 *
 * 設計:
 *  - Canvas は viewport 幅ぶんだけ用意して、`left: scrollLeft` で水平方向に「親 div の中で」追従させる。
 *    トラックコンテナ自体は `timelineWidth` の幅を持つので、画面を超えた領域はスクロールで露出する。
 *  - 描画範囲は「現在の scrollLeft から viewport 幅ぶん」だけにし、毎フレーム全幅を走らせない。
 *  - 再描画トリガーは依存値の signal を hot path で読むことで成立させる (signals-react-transform が自動最適化)
 *  - playhead は描かない (上位の `<PlayheadOverlay>` が rAF で別途動かす)。
 */
/** @useSignals */
export default function Waveform({ speakerId }: WaveformProps) {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);

    // ***** 依存値の取り出し (useEffect deps に効かせるため明示変数化) *****
    const buffer = audioBufferSignal.value;
    const speakerColor = speakers.value.find((item) => item.id === speakerId)?.color ?? '#41A2EC';
    const pps = pixelsPerSecond.value;
    const scrollX = scrollLeft.value;
    const segments = vadSegments.value;
    const canvasWidth = timelineCanvasWidth.value;
    const height = trackHeight.value;
    const duration = durationSec.value;
    const viewport = viewportWidth.value;

    useEffect(() => {
        const canvas = canvasRef.current;
        if (canvas === null || buffer === null) {
            return;
        }
        // canvas 要素のサイズはこの useEffect 内で確実に再評価する
        drawWaveform(canvas, {
            buffer,
            color: speakerColor,
            pixelsPerSecond: pps,
            scrollLeft: scrollX,
            vadSegmentsList: segments,
            duration,
            cssWidth: Math.max(1, canvasWidth),
            cssHeight: Math.max(1, height),
        });
    }, [buffer, speakerColor, pps, scrollX, canvasWidth, height, duration, viewport, segments]);

    return (
        <canvas
            ref={canvasRef}
            className="pointer-events-none absolute top-0"
            style={{
                left: scrollX,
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
    vadSegmentsList: { startSec: number; endSec: number; confidence: number }[];
    duration: number;
    cssWidth: number;
    cssHeight: number;
};


/**
 * Canvas に対する実描画ルーチン。
 *
 * 描画レイヤーは下から順に:
 *  1. 基本背景
 *  2. VAD 無音区間 (= 発話判定なし) にうっすら暗背景を重ねる
 *  3. 主要時間グリッド
 *  4. VAD 境界線 (話者色の半透明)
 *  5. 波形
 */
function drawWaveform(canvas: HTMLCanvasElement, options: DrawOptions): void {
    const { buffer, color, pixelsPerSecond, scrollLeft, vadSegmentsList, duration, cssWidth, cssHeight } = options;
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

    // ***** Step 2: VAD 無音区間の暗背景 *****
    // 発話区間「以外」に暗背景を重ねて、可読性を上げつつ波形は読める強さに留める
    context.fillStyle = 'rgba(0, 0, 0, 0.28)';
    let previousEndSec = 0;
    for (const segment of vadSegmentsList) {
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

    // ***** Step 4: VAD 境界線 *****
    context.strokeStyle = `${color}88`;
    context.lineWidth = 1;
    for (const segment of vadSegmentsList) {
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

    // ***** Step 5: 波形 (mono に縮約して描く) *****
    const channel = buffer.getChannelData(0);
    const sampleRate = buffer.sampleRate;
    context.strokeStyle = 'rgba(251, 238, 234, 0.74)';
    context.lineWidth = 1;
    context.beginPath();
    const centerY = cssHeight / 2;
    const amplitudeScale = centerY * 0.9;
    for (let x = 0; x < cssWidth; x += 1) {
        const startSample = Math.floor((visibleStartSec + x / pixelsPerSecond) * sampleRate);
        const endSample = Math.min(channel.length, Math.floor((visibleStartSec + (x + 1) / pixelsPerSecond) * sampleRate));
        if (startSample < 0 || startSample >= channel.length) {
            continue;
        }
        let minValue = 0;
        let maxValue = 0;
        for (let index = startSample; index < endSample; index += 1) {
            const sample = channel[index] ?? 0;
            if (sample < minValue) {
                minValue = sample;
            }
            if (sample > maxValue) {
                maxValue = sample;
            }
        }
        context.moveTo(x, centerY + minValue * amplitudeScale);
        context.lineTo(x, centerY + maxValue * amplitudeScale);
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
