import { MAX_PLAYBACK_RATE, MIN_PLAYBACK_RATE, SCROLL_PAGE_START_OFFSET_RATIO, TRACK_HEADER_WIDTH } from '~/constants';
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
    playbackRate,
    playbackStartedAt,
    playbackStartSec,
    playheadSec,
    scrollLeft,
    soloSpeakerIds,
    timelineWidth,
    vadSegments,
    viewportWidth,
} from '~/stores/editor';
import { markProjectDirty } from '~/utils/project';
import { extendActivePttRegions } from '~/utils/regions';


/** SoundTouch の AudioWorkletNode (SSR では import せず、再生開始時だけ動的ロードする) */
type SoundTouchWorkletNode = AudioWorkletNode & {
    playbackRate: AudioParam;
    pitch: AudioParam;
};

type SoundTouchNodeConstructor = {
    register(context: BaseAudioContext, processorUrl: string | URL): Promise<void>;
    new (options: { context: BaseAudioContext; outputChannelCount?: 1 | 2 }): SoundTouchWorkletNode;
};

/** SoundTouch AudioWorklet の登録済みフラグ (AudioContext ごとに1回だけ register する) */
let isSoundTouchRegistered = false;

/** 再生中の SoundTouchNode。stop 時に disconnect する */
let activeSoundTouchNode: SoundTouchWorkletNode | null = null;

/** SoundTouch モジュールの動的 import Promise (SSR 評価時に @soundtouchjs を読み込まないため) */
let soundTouchRuntimePromise: Promise<{
    SoundTouchNode: SoundTouchNodeConstructor;
    processorUrl: string;
}> | null = null;


/**
 * SoundTouch をブラウザ上だけ動的 import する。
 * トップレベル import だと Remix SSR のモジュール評価段階で AudioWorkletNode 未定義エラーになる
 */
async function loadSoundTouchRuntime(): Promise<{
    SoundTouchNode: SoundTouchNodeConstructor;
    processorUrl: string;
}> {
    if (soundTouchRuntimePromise === null) {
        soundTouchRuntimePromise = (async () => {
            const [soundTouchModule, processorModule] = await Promise.all([
                import('@soundtouchjs/audio-worklet'),
                import('@soundtouchjs/audio-worklet/processor?url'),
            ]);
            return {
                SoundTouchNode: soundTouchModule.SoundTouchNode as SoundTouchNodeConstructor,
                processorUrl: processorModule.default,
            };
        })();
    }
    return soundTouchRuntimePromise;
}


/**
 * SoundTouch の AudioWorklet を AudioContext に登録する
 */
async function ensureSoundTouchRegistered(context: AudioContext): Promise<SoundTouchNodeConstructor> {
    const runtime = await loadSoundTouchRuntime();
    if (isSoundTouchRegistered === true) {
        return runtime.SoundTouchNode;
    }
    await runtime.SoundTouchNode.register(context, runtime.processorUrl);
    isSoundTouchRegistered = true;
    return runtime.SoundTouchNode;
}


/**
 * BufferSource と SoundTouchNode の playbackRate / pitch を揃える。
 * source の rate でテンポを変え、SoundTouch がピッチを元に戻す
 */
function applyPlaybackRateToNodes(source: AudioBufferSourceNode, soundTouchNode: SoundTouchWorkletNode, rate: number): void {
    source.playbackRate.value = rate;
    soundTouchNode.playbackRate.value = rate;
    soundTouchNode.pitch.value = 1.0;
}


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
    const rate = playbackRate.value;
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
        // gain スケジュールは wall-clock 秒なので、ソース秒は playbackRate で割る
        gain.gain.setValueAtTime(1, contextStartTime + relativeStart / rate);
        gain.gain.setValueAtTime(0, contextStartTime + relativeEnd / rate);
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
    if (activeSoundTouchNode !== null) {
        try {
            activeSoundTouchNode.disconnect();
        } catch (error) {
            console.warn('SoundTouch node was already disconnected:', error);
        }
        activeSoundTouchNode = null;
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
    const SoundTouchNodeClass = await ensureSoundTouchRegistered(context);
    const source = context.createBufferSource();
    const soundTouchNode = new SoundTouchNodeClass({ context, outputChannelCount: 1 });
    const gain = context.createGain();
    source.buffer = buffer;
    applyPlaybackRateToNodes(source, soundTouchNode, playbackRate.value);
    source.connect(soundTouchNode);
    soundTouchNode.connect(gain);
    gain.connect(context.destination);
    applySoloAutomation(gain, safeOffsetSec, context.currentTime);
    source.start(0, safeOffsetSec);
    source.onended = () => {
        if (audioSourceSignal.value === source) {
            audioSourceSignal.value = null;
            if (activeSoundTouchNode !== null) {
                try {
                    activeSoundTouchNode.disconnect();
                } catch (error) {
                    console.warn('SoundTouch node was already disconnected:', error);
                }
                activeSoundTouchNode = null;
            }
            audioGainSignal.value = null;
            isPlaying.value = false;
            isPaused.value = true;
        }
    };

    audioSourceSignal.value = source;
    activeSoundTouchNode = soundTouchNode;
    audioGainSignal.value = gain;
    playbackStartedAt.value = context.currentTime;
    playbackOffsetSec.value = safeOffsetSec;
    isPlaying.value = true;
    isPaused.value = false;
}


/** 手動シーク時に連続ページめくりする最大回数 (異常なループ防止) */
const SCROLL_MAX_FLIPS_PER_SEEK = 64;


export type SeekOptions = {
    /** true なら REAPER 流の端ページめくりを行う (再生追随・キーボードシーク向け) */
    shouldFlipPage?: boolean;
};


type FlipScrollMetrics = {
    playheadPx: number;
    visibleWidthPx: number;
    maxScrollLeft: number;
    pageStartOffsetPx: number;
};


/**
 * ページめくり用の寸法を揃える
 */
function getFlipScrollMetrics(): FlipScrollMetrics | null {
    const visibleWidthPx = Math.max(0, viewportWidth.value - TRACK_HEADER_WIDTH);
    if (visibleWidthPx <= 0) {
        return null;
    }
    return {
        playheadPx: playheadSec.value * pixelsPerSecond.value,
        visibleWidthPx,
        maxScrollLeft: Math.max(0, TRACK_HEADER_WIDTH + timelineWidth.value - viewportWidth.value),
        pageStartOffsetPx: visibleWidthPx * SCROLL_PAGE_START_OFFSET_RATIO,
    };
}


/**
 * REAPER 流のページめくり。
 * playhead が可視領域の右端 / 左端に完全到達したときだけ scroll し、
 * めくり後は playhead を左端 (または右端) から一定距離の位置へ置く
 *
 * @param maxFlips 1 回の呼び出しで許可するページめくり回数 (再生中は 1、キーボードシークは複数可)
 */
function flipScrollTowardPlayhead(maxFlips: number): void {
    const metrics = getFlipScrollMetrics();
    if (metrics === null) {
        return;
    }
    const {
        playheadPx,
        visibleWidthPx,
        maxScrollLeft,
        pageStartOffsetPx,
    } = metrics;
    let newScrollLeft = scrollLeft.value;
    let flipCount = 0;

    while (flipCount < maxFlips) {
        const playheadScreenPx = playheadPx - newScrollLeft;

        // 右端に完全到達: 左端から pageStartOffsetPx の位置へ playhead を移す
        if (playheadScreenPx >= visibleWidthPx && newScrollLeft < maxScrollLeft) {
            const nextScrollLeft = Math.min(maxScrollLeft, playheadPx - pageStartOffsetPx);
            if (Math.abs(nextScrollLeft - newScrollLeft) < 1) {
                break;
            }
            newScrollLeft = nextScrollLeft;
            flipCount += 1;
            continue;
        }
        // 左端に完全到達: 右端から pageStartOffsetPx の位置へ playhead を移す
        if (playheadScreenPx <= 0 && newScrollLeft > 0) {
            const nextScrollLeft = Math.max(0, playheadPx - (visibleWidthPx - pageStartOffsetPx));
            if (Math.abs(nextScrollLeft - newScrollLeft) < 1) {
                break;
            }
            newScrollLeft = nextScrollLeft;
            flipCount += 1;
            continue;
        }
        break;
    }

    if (Math.abs(newScrollLeft - scrollLeft.value) > 0.5) {
        scrollLeft.value = newScrollLeft;
    }
}


/**
 * 再生中のページめくり。1 フレームにつき最大 1 ページだけ即ジャンプする
 */
export function syncScrollToPlayheadDuringPlayback(): void {
    flipScrollTowardPlayhead(1);
}


/**
 * 手動シーク後のページめくり。キーボードシーク等で遠方へジャンプしたときは連続ページめくりを一括適用する
 */
export function syncScrollToPlayheadAfterSeek(): void {
    flipScrollTowardPlayhead(SCROLL_MAX_FLIPS_PER_SEEK);
}


/**
 * シーク (タイムライン上の特定秒に移動)。
 * 再生中であれば、その位置から再生を継続する。
 * 停止中・一時停止中は編集カーソル (playbackStartSec) も同じ位置へ動かす
 *
 * クリック操作では shouldFlipPage を付けず scroll を変えない。
 * キーボードシーク・再生追随側だけ REAPER 流ページめくりを有効にする
 */
export function seek(second: number, options?: SeekOptions): void {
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
    extendActivePttRegions(nextSecond);
    if (options?.shouldFlipPage === true) {
        syncScrollToPlayheadAfterSeek();
    }
}


/** プロジェクト先頭 (0 秒) へ移動する */
export function seekToProjectStart(): void {
    seek(0, { shouldFlipPage: true });
}


/** プロジェクト末尾へ移動する */
export function seekToProjectEnd(): void {
    seek(durationSec.value, { shouldFlipPage: true });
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
 * 再生速度を変更する。
 * 再生中に速度を変えても playhead が飛ばないよう、現在位置で基準点を取り直してから playbackRate を更新する
 */
export function setPlaybackRate(rate: number): void {
    const nextRate = Math.max(MIN_PLAYBACK_RATE, Math.min(MAX_PLAYBACK_RATE, rate));
    const source = audioSourceSignal.value;
    const context = audioContextSignal.value;

    // 再生中は elapsed 計算に旧速度を使い、現在位置を確定してから新速度へ切り替える
    if (isPlaying.value === true && context !== null) {
        const elapsedSec = (context.currentTime - playbackStartedAt.value) * playbackRate.value;
        const currentSec = Math.min(durationSec.value, playbackOffsetSec.value + elapsedSec);
        playbackOffsetSec.value = currentSec;
        playbackStartedAt.value = context.currentTime;
        playheadSec.value = currentSec;
    }

    playbackRate.value = nextRate;
    if (source !== null && activeSoundTouchNode !== null) {
        applyPlaybackRateToNodes(source, activeSoundTouchNode, nextRate);
    }
    markProjectDirty();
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
