import { TRACK_HEADER_WIDTH } from '~/constants';
import {
    activeMaskRegions,
    audioBufferSignal,
    audioContextSignal,
    audioGainSignal,
    audioSourceSignal,
    durationSec,
    isPaused,
    isPlaying,
    isSnapEnabled,
    pixelsPerSecond,
    playbackOffsetSec,
    playbackStartedAt,
    playbackStartSec,
    playheadSec,
    scrollLeft,
    soloSpeakerIds,
    timelineWidth,
    vadSegments,
    viewportWidth,
} from '~/stores/editor';


/**
 * 単一の AudioContext を返す (なければ生成)。
 * 毎回新規に作ると mobile Safari 等で AudioContext 上限に達するため、必ず使い回す
 */
export async function ensureAudioContext(): Promise<AudioContext> {
    const existingContext = audioContextSignal.value;
    if (existingContext !== null) {
        return existingContext;
    }
    const context = new AudioContext();
    audioContextSignal.value = context;
    return context;
}


/**
 * 与えられた音声ファイルを AudioBuffer にデコードする。
 * 元の ArrayBuffer は decodeAudioData が内部的に detach するため、コピーしてから渡す
 */
export async function decodeAudio(file: File): Promise<AudioBuffer> {
    const context = await ensureAudioContext();
    const arrayBuffer = await file.arrayBuffer();
    return await context.decodeAudioData(arrayBuffer.slice(0));
}


/**
 * 与えられた秒数がソロ再生で「鳴らす」マスク区間に入っているか。
 *
 * 設計:
 *  - ソロ ON の話者が居らずソロ未指定なら常に true (全区間を聞く)
 *  - ソロ ON だがマスクが空の場合 (ソロ ON にしたトラックに選択範囲が1つも無い場合) は false。
 *    つまり「全く再生されない」が正解 (ソロ ON のトラックの選択範囲だけを鳴らすという定義より)
 */
export function isMaskedSecond(second: number): boolean {
    const masks = activeMaskRegions.value;
    if (soloSpeakerIds.value.size === 0) {
        return true;
    }
    if (masks.length === 0) {
        return false;
    }
    return masks.some((region) => second >= region.startSec && second <= region.endSec);
}


/**
 * GainNode に対して、ソロ区間を 1、それ以外を 0 にする自動化スケジュールを書き込む。
 * Web Audio のスケジュールは事前に決め打つ必要があるため、再生開始時に丸ごと予約する
 *
 * 設計修正: ソロ ON だがマスクが空のときも、以前は「ソロなし扱い」で全区間が鳴っていた。
 * 正しくは「全区間 mute」(対象話者に選択範囲がないなら聞く区間が存在しない)
 */
export function applySoloAutomation(gain: GainNode, startOffsetSec: number, contextStartTime: number): void {
    const masks = activeMaskRegions.value;
    const hasAnySolo = soloSpeakerIds.value.size > 0;
    gain.gain.cancelScheduledValues(contextStartTime);

    // ソロ ON の話者が居ない: 全区間そのまま再生
    if (hasAnySolo === false) {
        gain.gain.setValueAtTime(1, contextStartTime);
        return;
    }

    // ソロ ON だがマスクが空: 全区間 mute
    if (masks.length === 0) {
        gain.gain.setValueAtTime(0, contextStartTime);
        return;
    }

    gain.gain.setValueAtTime(isMaskedSecond(startOffsetSec) ? 1 : 0, contextStartTime);
    for (const region of masks) {
        if (region.endSec <= startOffsetSec) {
            continue;
        }
        const relativeStart = Math.max(0, region.startSec - startOffsetSec);
        const relativeEnd = Math.max(0, region.endSec - startOffsetSec);
        gain.gain.setValueAtTime(1, contextStartTime + relativeStart);
        gain.gain.setValueAtTime(0, contextStartTime + relativeEnd);
    }
}


/**
 * 再生を完全に止める。
 * keepPlayhead=true なら現在の playheadSec を保持 (= 一時停止)
 * keepPlayhead=false なら呼び出し側で別途 seek する想定
 */
export function stopPlayback(keepPlayhead = true): void {
    const source = audioSourceSignal.value;
    if (source !== null) {
        try {
            source.stop();
        } catch (error) {
            // 自然終了後の `onended` と手動停止が近いタイミングで重なる場合は、停止済みの source を破棄するだけでよい
            console.warn('Audio source was already stopped:', error);
        }
        audioSourceSignal.value = null;
    }
    audioGainSignal.value = null;
    isPlaying.value = false;
    isPaused.value = keepPlayhead;
}


/**
 * 指定秒数 (デフォルトは playheadSec) から再生を開始する。
 * 再生中に同じ関数を呼べばソロマスクの再スケジュールに使える
 */
export async function startPlayback(offsetSec?: number): Promise<void> {
    const buffer = audioBufferSignal.value;
    if (buffer === null) {
        return;
    }

    const requestedOffsetSec = offsetSec ?? playheadSec.value;
    // Web Audio の `start()` は duration と同じ offset でも例外を投げるため、終端からの再生は先頭に戻す
    const safeOffsetSec = requestedOffsetSec >= buffer.duration ? 0 : Math.max(0, requestedOffsetSec);
    playheadSec.value = safeOffsetSec;
    stopPlayback(true);
    const context = await ensureAudioContext();
    if (context.state === 'suspended') {
        await context.resume();
    }

    const source = context.createBufferSource();
    const gain = context.createGain();
    source.buffer = buffer;
    source.connect(gain);
    gain.connect(context.destination);
    applySoloAutomation(gain, safeOffsetSec, context.currentTime);
    source.start(0, safeOffsetSec);
    source.onended = () => {
        if (audioSourceSignal.value === source) {
            audioSourceSignal.value = null;
            audioGainSignal.value = null;
            isPlaying.value = false;
            isPaused.value = true;
        }
    };

    audioSourceSignal.value = source;
    audioGainSignal.value = gain;
    playbackStartedAt.value = context.currentTime;
    playbackOffsetSec.value = safeOffsetSec;
    isPlaying.value = true;
    isPaused.value = false;
}


/**
 * playhead の位置に合わせてタイムラインの水平スクロールを追従させる。
 * 再生中は右端付近 (95%) を超えたときだけ 1 ページ分進める
 */
export function syncScrollToPlayhead(): void {
    const visibleWidthPx = Math.max(0, viewportWidth.value - TRACK_HEADER_WIDTH);
    if (visibleWidthPx <= 0) {
        return;
    }
    const pps = pixelsPerSecond.value;
    const playheadPx = playheadSec.value * pps;
    const visibleStartPx = scrollLeft.value;
    const visibleEndPx = visibleStartPx + visibleWidthPx;
    const maxScrollLeft = Math.max(0, TRACK_HEADER_WIDTH + timelineWidth.value - viewportWidth.value);
    const leadingMarginPx = visibleWidthPx * 0.1;
    const pageAdvancePx = visibleWidthPx * 0.7;
    // 再生中のページめくり判定: 右端 5% 以内に入ったときだけ (クリックシークとは別の閾値)
    const playbackFlipMarginPx = visibleWidthPx * 0.05;

    if (isPlaying.value === true) {
        if (playheadPx > visibleEndPx - playbackFlipMarginPx) {
            scrollLeft.value = Math.min(maxScrollLeft, scrollLeft.value + pageAdvancePx);
        }
        return;
    }

    // 停止中・一時停止中: 画面外に完全に出たときだけスクロールする (見えている範囲内のクリックでは動かさない)
    if (playheadPx > visibleEndPx) {
        scrollLeft.value = Math.min(maxScrollLeft, Math.max(0, playheadPx - leadingMarginPx));
        return;
    }
    if (playheadPx < visibleStartPx) {
        scrollLeft.value = Math.max(0, playheadPx - leadingMarginPx);
    }
}


/**
 * シーク (タイムライン上の特定秒に移動)。
 * 再生中であれば、その位置から再生を継続する。
 * 停止中・一時停止中は編集カーソル (playbackStartSec) も同じ位置へ動かす
 */
export function seek(second: number): void {
    const nextSecond = Math.min(Math.max(second, 0), durationSec.value);
    playheadSec.value = nextSecond;
    playbackOffsetSec.value = nextSecond;
    // 再生していないときは編集カーソル (灰色の線) も追随させる
    if (isPlaying.value === false) {
        playbackStartSec.value = nextSecond;
    }
    if (isPlaying.value === true) {
        void startPlayback(nextSecond);
    }
    syncScrollToPlayhead();
}


/** プロジェクト先頭 (0 秒) へ移動する */
export function seekToProjectStart(): void {
    seek(0);
}


/** プロジェクト末尾へ移動する */
export function seekToProjectEnd(): void {
    seek(durationSec.value);
}


/**
 * 再生 ↔ 停止 トグル (DAW 流)。
 * - 停止中に再生 → 現在の playhead から再生。再生開始位置を playbackStartSec に記録
 * - 再生中に停止 → 再生を止めて、再生開始時の位置 (playbackStartSec) にシークを戻す (= Stop)
 *
 * 設計意図: Stop は Pause とは別状態として扱う。Pause は「その位置で止まっている」、
 * Stop は「再生していない (シーク済み)」というニュアンスのため、Stop の後は
 * isPaused を false にしておく (タイムラインに『一時停止』ラベルが残らない)
 */
export function togglePlayStop(): void {
    if (isPlaying.value === true) {
        const startSec = playbackStartSec.value;
        stopPlayback(true);
        playheadSec.value = startSec;
        playbackOffsetSec.value = startSec;
        isPaused.value = false;
        return;
    }
    // 再生開始位置を記録しておき、停止時にここへ戻す
    playbackStartSec.value = playheadSec.value;
    void startPlayback(playheadSec.value);
}


/**
 * 一時停止 (Pause)。
 * 再生位置は維持し、編集カーソル (playbackStartSec) もその位置へ移す
 */
export function pausePlayback(): void {
    stopPlayback(true);
    playbackStartSec.value = playheadSec.value;
}


/**
 * 与えた秒数に最も近い VAD 区間境界へジャンプする。
 * Stop 解除後すぐ次の発話に戻りたい等の用途で使う想定 (現状は未使用、将来用に残す)
 */
export function snapNearestVADBoundary(second: number): number {
    if (isSnapEnabled.value === false || vadSegments.value.length === 0) {
        return second;
    }
    const candidates = vadSegments.value.flatMap((segment) => [segment.startSec, segment.endSec]);
    return candidates.reduce((best, candidate) => (
        Math.abs(candidate - second) < Math.abs(best - second) ? candidate : best
    ), second);
}
