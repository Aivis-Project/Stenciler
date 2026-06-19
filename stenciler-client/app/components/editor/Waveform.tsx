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
 * 設計意図:
 *  - 「波形 + 時間グリッド + VAD 境界線 + VAD 無音区間の暗背景」を描く。
 *    playhead はここでは描かず、上位の `<PlayheadOverlay>` に分離する (rAF 駆動の高頻度更新)
 *  - 再描画トリガーは「音声バッファ・話者色・VAD・ズーム・スクロール・トラック高さ・viewport 幅」が変わったときだけ。
 *    これにより 16ms 毎の playhead 更新で重い波形再描画が走らなくなる
 */
/** @useSignals */
export default function Waveform({ speakerId }: WaveformProps) {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);

    // ***** 描画の依存値を signal から取り出し、useEffect の deps に渡す *****
    // (関数内の signal.value 参照だけだと useEffect 依存に乗らないので明示する)
    const buffer = audioBufferSignal.value;
    const speakerColor = speakers.value.find((item) => item.id === speakerId)?.color ?? '#41A2EC';
    const pps = pixelsPerSecond.value;
    const scrollX = scrollLeft.value;
    const segmentsSignature = vadSegments.value
        .map((segment) => `${segment.startSec.toFixed(3)}-${segment.endSec.toFixed(3)}`)
        .join('|');
    const canvasWidth = timelineCanvasWidth.value;
    const height = trackHeight.value;
    const duration = durationSec.value;
    const viewport = viewportWidth.value;

    useEffect(() => {
        const canvas = canvasRef.current;
        if (canvas === null || buffer === null) {
            return;
        }
        drawWaveform(canvas, {
            buffer,
            color: speakerColor,
            pixelsPerSecond: pps,
            scrollLeft: scrollX,
            vadSegmentsList: vadSegments.value,
            duration,
        });
    }, [buffer, speakerColor, pps, scrollX, canvasWidth, height, duration, viewport, segmentsSignature]);

    return (
        <canvas
            ref={canvasRef}
            className="pointer-events-none absolute top-0 h-full"
            style={{ left: scrollX, width: canvasWidth }}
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
};


/**
 * Canvas に対する実描画ルーチン。
 *
 * 描画レイヤーは下から順に:
 *  1. 基本背景 (暗いグレー)
 *  2. VAD 無音区間に当たる時間帯だけ、わずかに暗い背景を重ねる
 *  3. 主要時間グリッド
 *  4. VAD 境界線 (話者色の半透明)
 *  5. 波形
 */
function drawWaveform(canvas: HTMLCanvasElement, options: DrawOptions): void {
    const { buffer, color, pixelsPerSecond, scrollLeft, vadSegmentsList, duration } = options;
    const context = canvas.getContext('2d');
    if (context === null) {
        return;
    }

    const devicePixelRatio = window.devicePixelRatio || 1;
    const cssWidth = canvas.clientWidth;
    const cssHeight = canvas.clientHeight;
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
    // 設計意図: VAD で発話と判定された区間 *以外* (= 無音区間) をうっすら暗く塗ることで、
    // 「波形は普通に見える程度に少し暗く、通常区間との差が分かる」表現にする。
    // 選択範囲 (色付き矩形) はこの上に重ねるので、選択しても矩形の色は変わらない
    context.fillStyle = 'rgba(0, 0, 0, 0.28)';
    let previousEndSec = 0;
    for (const segment of vadSegmentsList) {
        if (segment.startSec > previousEndSec) {
            paintSilenceRange(context, previousEndSec, segment.startSec, visibleStartSec, pixelsPerSecond, scrollLeft, cssWidth, cssHeight);
        }
        previousEndSec = Math.max(previousEndSec, segment.endSec);
    }
    // 末尾の無音 (最後の発話 → 音声終了)
    if (previousEndSec < duration) {
        paintSilenceRange(context, previousEndSec, duration, visibleStartSec, pixelsPerSecond, scrollLeft, cssWidth, cssHeight);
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
    visibleStartSec: number,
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
    // visibleStartSec は将来的に「画面外の処理を省略する判定」に使う想定なので参照しておく (no-op)
    void visibleStartSec;
}
