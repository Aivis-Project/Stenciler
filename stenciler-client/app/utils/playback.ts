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
    audioEventSegments,
    viewportWidth,
} from '~/stores/editor';
import { markProjectDirty } from '~/utils/project';
import { extendActivePttRegions } from '~/utils/regions';
import { estimateSoundTouchOutputDelaySec } from '~/utils/soundtouch-latency';


/** 速度変更時にピッチを保つ SoundTouch の AudioWorkletNode */
type SoundTouchWorkletNode = AudioWorkletNode;

/** `app/worklets/soundtouch-processor.ts` の `PROCESSOR_NAME` と同じ文字列 */
const SOUNDTOUCH_PROCESSOR_NAME = 'stenciler-soundtouch-processor';

/** SoundTouch AudioWorklet の登録済み AudioContext。各 Context へ1回だけ processor を登録する */
const soundTouchRegisteredContexts = new WeakSet<BaseAudioContext>();

/** 同じ AudioContext へ並行して processor を登録しないための進行中 Promise */
const soundTouchRegistrationPromises = new WeakMap<BaseAudioContext, Promise<void>>();

/**
 * 再生中のある時点から、source が一定の速度で音声を読み進めた区間
 * 音声上の位置 x の音が出力される時刻は「startedAt + outputDelaySec + (x - offsetSec) / rate」で、x を含む区間 (次の区間の offsetSec まで) の値で決まる
 */
type PlaybackFeedSegment = {
    /** この速度で読み始めた context.currentTime */
    startedAt: number;
    /** その時点で source が読んでいた音声上の位置 (秒) */
    offsetSec: number;
    /** source の playbackRate */
    rate: number;
    /** この区間で読んだ音が出力されるまでの遅れ (秒)。SoundTouch の遅れは速度で変わるので、区間ごとに持つ */
    outputDelaySec: number;
};

type PlaybackSession = {
    source: AudioBufferSourceNode;
    /** 速度変更時だけ経由するピッチ補正ノード。等倍再生では null (source を直接 gain へ繋ぐ) */
    soundTouchNode: SoundTouchWorkletNode | null;
    gain: GainNode;
    /** 現在の速度の区間で、source が読んだ音が出力されるまでの遅れ (秒)。SoundTouch の内部バッファの分で、SoundTouch を経由しないときは 0 */
    outputDelaySec: number;
    /** 再生中の速度変更より前の区間 (古い順)。遅れの分だけ前の時刻に出ている音は、変更前の速度で読んだ音なので残しておく */
    previousFeedSegments: PlaybackFeedSegment[];
    /** source が末尾まで読み終えたか。SoundTouch に残った音が出終わるまでは再生中のまま保つ */
    hasSourceEnded: boolean;
    isDisposed: boolean;
};

/** 末尾で SoundTouch の残りの音を待つときに、遅れに上乗せする余裕 (秒)。遅れは音声の内容で前後に揺れるので、揺れの分を見込む */
const SOUNDTOUCH_TAIL_MARGIN_SEC = 0.1;

/** 現在の再生を構成する Web Audio ノード一式 */
let activePlaybackSession: PlaybackSession | null = null;

/**
 * AudioContext ごとに 1 つだけ作って使い回す SoundTouch ノード。
 * 処理器は切断後も process() が true を返すので、Context が生きている限り音声スレッドで動き続ける。
 * 再生開始のたびに作り直すと、再生中のシーク (矢印キーの長押しやドラッグ中は毎フレーム) で溜まったノードが音声スレッドを圧迫し、約 2000 個で音声の生成が実時間の半分まで落ちる
 */
const persistentSoundTouchNodes = new WeakMap<AudioContext, SoundTouchWorkletNode>();

/** 非同期の再生開始要求を時系列で識別する世代番号 */
let playbackGeneration = 0;

/** SoundTouch 処理器の URL。SSR 評価時に Worklet を読み込まないため動的 import する */
let soundTouchProcessorUrlPromise: Promise<string> | null = null;


/**
 * SoundTouch 処理器のバンドル URL を返す
 */
async function loadSoundTouchProcessorUrl(): Promise<string> {
    if (soundTouchProcessorUrlPromise === null) {
        soundTouchProcessorUrlPromise = import('~/worklets/soundtouch-processor.ts?audio-worklet').then(
            (processorModule) => processorModule.default,
        );
    }
    return soundTouchProcessorUrlPromise;
}


/**
 * SoundTouch の AudioWorklet を AudioContext に登録する
 */
async function ensureSoundTouchRegistered(context: AudioContext): Promise<void> {
    if (soundTouchRegisteredContexts.has(context) === true) {
        return;
    }

    const existingRegistration = soundTouchRegistrationPromises.get(context);
    if (existingRegistration !== undefined) {
        await existingRegistration;
        return;
    }

    // 連続シークで同じ Context へ複数の startPlayback() が到達しても、processor 名を一度だけ登録する
    const registrationPromise = (async () => {
        const processorUrl = await loadSoundTouchProcessorUrl();
        await context.audioWorklet.addModule(processorUrl);
    })();
    soundTouchRegistrationPromises.set(context, registrationPromise);
    try {
        await registrationPromise;
    } catch (error) {
        // 読み込みに失敗した Context では次回の再生開始時に登録を再試行できる
        soundTouchRegistrationPromises.delete(context);
        throw error;
    }
    soundTouchRegisteredContexts.add(context);
}


/**
 * 等倍以外の速度で再生するときだけ SoundTouch を経由する。
 * 等倍では SoundTouch の内部バッファ (0.1 秒前後) の分だけ音が遅れて操作への反応も遅くなるだけなので、素通しにする
 * AudioWorklet は https か localhost の安全なコンテキストでしか使えず、LAN 内の別のマシンから http で開くと AudioContext の audioWorklet が定義されない (AudioWorkletNode のコンストラクタ自体は見えるので、そちらでは判定できない)。
 * その場合は SoundTouch を経由せず、source の playbackRate だけで速度を変えて再生を続ける (速度に合わせてピッチも変わる)。
 */
function shouldUseSoundTouch(rate: number): boolean {
    return Math.abs(rate - 1.0) > 1e-6 && 'audioWorklet' in BaseAudioContext.prototype;
}


/**
 * BufferSource と SoundTouch の playbackRate / pitch を揃える。
 * source の rate でテンポを変え、SoundTouch がピッチを元に戻す
 */
function applyPlaybackRateToNodes(source: AudioBufferSourceNode, soundTouchNode: SoundTouchWorkletNode | null, rate: number): void {
    source.playbackRate.value = rate;
    if (soundTouchNode !== null) {
        const nodePlaybackRate = soundTouchNode.parameters.get('playbackRate');
        const nodePitch = soundTouchNode.parameters.get('pitch');
        // 自前処理器が公開する AudioParam なので、登録直後のノードでは両方存在する
        if (nodePlaybackRate === undefined || nodePitch === undefined) {
            throw new Error('ピッチ補正の再生パラメータを取得できませんでした。');
        }
        nodePlaybackRate.value = rate;
        nodePitch.value = 1.0;
    }
}


/**
 * 永続 SoundTouch ノードの内部バッファと処理状態を捨てる。
 * 再接続前に呼び、新しい再生位置の音だけが出力される状態にする
 */
function resetPersistentSoundTouchNode(node: SoundTouchWorkletNode): void {
    node.port.postMessage({ type: 'reset' });
}


/**
 * Context に対応する SoundTouch ノードを返す (なければ生成して保持する)。
 * ノードは破棄せず使い回す。再利用時は内部バッファを捨ててから返し、新しい再生位置の音だけが出力される
 */
function getPersistentSoundTouchNode(context: AudioContext): SoundTouchWorkletNode {
    const existingNode = persistentSoundTouchNodes.get(context);
    // 使い回すノードは再接続前に内部バッファを捨て、新しい位置の音だけを出す
    if (existingNode !== undefined) {
        resetPersistentSoundTouchNode(existingNode);
        return existingNode;
    }
    const node = new AudioWorkletNode(context, SOUNDTOUCH_PROCESSOR_NAME, {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        channelCount: 2,
        // SoundTouch のパイプはステレオなので、出力も 2ch にして左右を別バッファへ書く
        outputChannelCount: [2],
    });
    persistentSoundTouchNodes.set(context, node);
    return node;
}


/**
 * 再生中のセッションの速度の区間を古い順に返す (最後が現在の速度の区間)
 *
 * @param session 再生中のセッション
 * @returns 速度の区間の列
 */
function getFeedSegments(session: PlaybackSession): PlaybackFeedSegment[] {
    return [
        ...session.previousFeedSegments,
        {
            startedAt: playbackStartedAt.value,
            offsetSec: playbackOffsetSec.value,
            rate: playbackRate.value,
            outputDelaySec: session.outputDelaySec,
        },
    ];
}


/**
 * 速度の区間の列から、時刻 contextTime に出力されている音の音声上の位置 (秒) を求める
 * 音が出始めている (startedAt + outputDelaySec が contextTime 以前の) 最も新しい区間を使い、位置はその区間の終わり (次の区間の offsetSec) で頭打ちにする
 * 区間の遅れは再生中に減らない (setPlaybackRate を参照) ので、新しい区間の遅れが長いと出力に隙間ができ、そこでは位置が止まるだけで戻らない
 *
 * @param segments 速度の区間の列 (古い順)
 * @param contextTime 位置を求める context.currentTime
 * @returns 出力中の音の位置 (秒)
 */
function getOutputPositionFromSegments(segments: PlaybackFeedSegment[], contextTime: number): number {
    let index = segments.length - 1;
    while (index > 0 && segments[index].startedAt + segments[index].outputDelaySec > contextTime) {
        index -= 1;
    }
    const segment = segments[index];
    const elapsedSec = Math.max(0, contextTime - segment.startedAt - segment.outputDelaySec);
    const positionSec = segment.offsetSec + elapsedSec * segment.rate;
    const nextSegment = segments[index + 1];
    return nextSegment === undefined ? positionSec : Math.min(positionSec, nextSegment.offsetSec);
}


/**
 * 速度の区間の列から、音声上の位置 positionSec の音が出力される context.currentTime を求める
 *
 * @param segments 速度の区間の列 (古い順)
 * @param positionSec 音声上の位置 (秒)
 * @returns その位置の音が出力される context.currentTime
 */
function getOutputTimeFromSegments(segments: PlaybackFeedSegment[], positionSec: number): number {
    let index = segments.length - 1;
    while (index > 0 && positionSec < segments[index].offsetSec) {
        index -= 1;
    }
    const segment = segments[index];
    return segment.startedAt + segment.outputDelaySec + (positionSec - segment.offsetSec) / segment.rate;
}


/**
 * 再生中の音声上の位置 (秒) を返す。
 * source が読んでいる位置ではなく、いま出力されている音の位置を返すので、SoundTouch の内部バッファで音が遅れる分を差し引く
 *
 * @param contextTime 位置を求める context.currentTime
 * @returns 出力中の音の位置 (秒)。再生していないときは playheadSec
 */
export function getPlaybackPositionSec(contextTime: number): number {
    const session = activePlaybackSession;
    if (session === null) {
        return playheadSec.value;
    }
    // 再生開始から遅れの分が経つまでは、まだ最初の音が出ていないので再生開始位置に留まる
    return Math.min(durationSec.value, getOutputPositionFromSegments(getFeedSegments(session), contextTime));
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
 * gain は SoundTouch の後ろにあるので、各境界の音が gain に届く時刻は、その境界を含む速度の区間の速度と遅れで求める
 * 再生中に速度を変えたときも、旧速度で読み込み済みの音の境界は旧速度の区間で、それより先の境界は新しい区間で求める
 *
 * @param gain 自動化を書き込む GainNode
 * @param segments 速度の区間の列 (古い順)
 * @param holdFromTime 予定を書き直し始める context.currentTime。この時刻に出力されている位置の値をここから保つ。SoundTouch を経由すると音は遅れの推定値の前後で届くので、推定の時刻より前から同じ値にしておく
 */
export function applySoloAutomation(gain: GainNode, segments: PlaybackFeedSegment[], holdFromTime: number): void {
    const masks = activeMaskRegions.value;
    const hasAnySolo = soloSpeakerIds.value.size > 0;
    const initialTime = holdFromTime;
    const startOffsetSec = getOutputPositionFromSegments(segments, holdFromTime);
    gain.gain.cancelScheduledValues(initialTime);

    // ソロ ON の話者が居ない: 全区間そのまま再生
    if (hasAnySolo === false) {
        gain.gain.setValueAtTime(1, initialTime);
        return;
    }

    // ソロ ON だがマスクが空: 全区間 mute
    if (masks.length === 0) {
        gain.gain.setValueAtTime(0, initialTime);
        return;
    }

    gain.gain.setValueAtTime(isMaskedSecond(startOffsetSec) ? 1 : 0, initialTime);
    for (const region of masks) {
        if (region.endSec <= startOffsetSec) {
            continue;
        }
        // gain スケジュールは wall-clock 秒なので、ソース秒の境界を、その音が gain に届く時刻へ換算する
        gain.gain.setValueAtTime(1, Math.max(initialTime, getOutputTimeFromSegments(segments, Math.max(region.startSec, startOffsetSec))));
        gain.gain.setValueAtTime(0, Math.max(initialTime, getOutputTimeFromSegments(segments, region.endSec)));
    }
}


/**
 * 一組の再生ノードを Web Audio グラフから外す。
 * SoundTouch ノードは Context ごとに使い回すので、このセッションの gain との接続だけを外して本体は残す。
 * AudioBufferSourceNode は再利用できず、停止済みかどうかでも例外を返す実装があるため、各破棄操作は一度だけ試行する
 */
function disposePlaybackSession(session: PlaybackSession, shouldStopSource: boolean): void {
    if (session.isDisposed === true) {
        return;
    }
    session.isDisposed = true;

    // stop() が onended を発火しても、このセッションが後続の再生状態へ触れないよう先に解除する
    session.source.onended = null;
    if (shouldStopSource === true) {
        try {
            session.source.stop();
        } catch {
            // 自然終了済み・未開始の source も同じ破棄経路へ集約する
        }
    }

    // source を外し、SoundTouch を経由していればこのセッションの gain との接続だけを外す
    try {
        session.source.disconnect();
    } catch {
        // 接続済みかどうかに依存せず、残りのノードも確実に破棄する
    }
    if (session.soundTouchNode !== null) {
        try {
            session.soundTouchNode.disconnect(session.gain);
        } catch {
            // 接続済みかどうかに依存せず、残りのノードも確実に破棄する
        }
    }
    try {
        session.gain.disconnect();
    } catch {
        // 接続済みかどうかに依存せず、再生グラフ全体を切り離す
    }

    if (activePlaybackSession === session) {
        activePlaybackSession = null;
        audioSourceSignal.value = null;
        audioGainSignal.value = null;
    }
}


/**
 * 再生を完全に止める。
 * keepPlayhead=true なら現在の playheadSec を保持 (= 一時停止)
 * keepPlayhead=false なら呼び出し側で別途 seek する想定
 */
export function stopPlayback(keepPlayhead = true): void {
    // await 中の再生開始要求も含めて失効させ、停止後に古い要求が再生を再開する余地をなくす
    playbackGeneration += 1;
    if (activePlaybackSession !== null) {
        disposePlaybackSession(activePlaybackSession, true);
    }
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

    // この要求より後の操作だけが再生ノードを確定できるよう、非同期境界をまたいで世代を照合する
    const requestedGeneration = playbackGeneration + 1;
    playbackGeneration = requestedGeneration;
    const requestedOffsetSec = offsetSec ?? playheadSec.value;
    // Web Audio の `start()` は duration と同じ offset でも例外を投げるため、終端からの再生は先頭に戻す
    const safeOffsetSec = requestedOffsetSec >= buffer.duration ? 0 : Math.max(0, requestedOffsetSec);
    playheadSec.value = safeOffsetSec;
    if (activePlaybackSession !== null) {
        disposePlaybackSession(activePlaybackSession, true);
    }
    isPlaying.value = false;
    isPaused.value = true;

    const context = await ensureAudioContext();
    if (playbackGeneration !== requestedGeneration) {
        return;
    }
    if (context.state === 'suspended') {
        await context.resume();
    }
    if (playbackGeneration !== requestedGeneration) {
        return;
    }
    // 等倍再生では SoundTouch を読み込まず、source を直接 gain へ繋ぐ
    let rate = playbackRate.value;
    let soundTouchNode: SoundTouchWorkletNode | null = null;
    if (shouldUseSoundTouch(rate) === true) {
        await ensureSoundTouchRegistered(context);
        if (playbackGeneration !== requestedGeneration) {
            return;
        }
        // 登録待ちのあいだに速度が変わっていることがあるので、最新の値で経由の要否を決め直す
        rate = playbackRate.value;
        // 等倍へ戻っていれば SoundTouch を外し、等倍以外なら永続ノードを再利用する
        if (shouldUseSoundTouch(rate) === true) {
            soundTouchNode = getPersistentSoundTouchNode(context);
        }
    }
    const outputDelaySec = soundTouchNode === null ? 0 : estimateSoundTouchOutputDelaySec(rate);
    const source = context.createBufferSource();
    const gain = context.createGain();
    const session: PlaybackSession = {
        source,
        soundTouchNode,
        gain,
        outputDelaySec,
        previousFeedSegments: [],
        hasSourceEnded: false,
        isDisposed: false,
    };
    try {
        source.buffer = buffer;
        applyPlaybackRateToNodes(source, soundTouchNode, rate);
        if (soundTouchNode !== null) {
            source.connect(soundTouchNode);
            soundTouchNode.connect(gain);
        } else {
            source.connect(gain);
        }
        gain.connect(context.destination);
        // gain は SoundTouch の後ろにあるので、再生開始位置の音が gain に届く遅れの分だけ予定を後ろへずらす
        // 遅れは推定値で実際の最初の音はそれより早く届くことがあるので、再生開始の値は今の時刻から保つ
        applySoloAutomation(gain, [{ startedAt: context.currentTime, offsetSec: safeOffsetSec, rate, outputDelaySec }], context.currentTime);
        source.onended = () => {
            // 古い source の自然終了は新しいセッションの信号や再生状態を変更しない
            if (activePlaybackSession !== session || playbackGeneration !== requestedGeneration) {
                return;
            }
            session.hasSourceEnded = true;
            const finishPlayback = () => {
                // 待っている間にシーク・停止・再生のやり直しがあれば、そちらの再生状態を変更しない
                if (activePlaybackSession !== session || playbackGeneration !== requestedGeneration) {
                    return;
                }
                disposePlaybackSession(session, false);
                isPlaying.value = false;
                isPaused.value = true;
            };
            // source が末尾まで読み終えても、SoundTouch の内部バッファには遅れの分の音が残っている
            // すぐに切断すると末尾の音が鳴らないので、残りが出終わるまで待ってから再生を終える
            if (session.soundTouchNode === null) {
                finishPlayback();
            } else {
                window.setTimeout(finishPlayback, (session.outputDelaySec + SOUNDTOUCH_TAIL_MARGIN_SEC) * 1000);
            }
        };
    } catch (error) {
        // 接続や自動化の途中で失敗しても、部分的に作成した再生グラフを残さない
        disposePlaybackSession(session, true);
        throw error;
    }

    // ノード作成中に別操作が入った場合も、作成済みの経路を同じ破棄手順で片付ける
    if (playbackGeneration !== requestedGeneration) {
        disposePlaybackSession(session, true);
        return;
    }

    activePlaybackSession = session;
    audioSourceSignal.value = session.source;
    audioGainSignal.value = session.gain;
    playbackStartedAt.value = context.currentTime;
    playbackOffsetSec.value = safeOffsetSec;
    isPlaying.value = true;
    isPaused.value = false;
    try {
        source.start(0, safeOffsetSec);
    } catch (error) {
        // 例外時もノードを残さず、呼び出し元には従来どおり再生開始失敗として伝える
        disposePlaybackSession(session, true);
        isPlaying.value = false;
        isPaused.value = true;
        throw error;
    }
}


/**
 * 再生開始の失敗をコンソールへ記録する。
 * `seek()` や速度変更は `void startPlayback()` で呼び出すので、失敗はここで受け取る
 */
function handlePlaybackStartFailure(error: unknown): void {
    console.error('Failed to start playback:', error);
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
        void startPlayback(nextSecond).catch(handlePlaybackStartFailure);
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
    void startPlayback(playheadSec.value).catch(handlePlaybackStartFailure);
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
    const context = audioContextSignal.value;

    // 再生中は source が旧速度で読み進めた位置を確定し、そこから新速度の区間を始める
    // SoundTouch の内部バッファには旧速度で読んだ音が残っていて、遅れの分だけ後に出力されるので、旧速度の区間は残しておく
    if (isPlaying.value === true && context !== null && activePlaybackSession !== null) {
        const session = activePlaybackSession;
        const now = context.currentTime;
        const fedSec = Math.min(durationSec.value, playbackOffsetSec.value + (now - playbackStartedAt.value) * playbackRate.value);
        session.previousFeedSegments.push({
            startedAt: playbackStartedAt.value,
            offsetSec: playbackOffsetSec.value,
            rate: playbackRate.value,
            outputDelaySec: session.outputDelaySec,
        });
        playbackOffsetSec.value = fedSec;
        playbackStartedAt.value = now;
        // SoundTouch の定常の遅れは窓の長さで決まり、窓の長さは速度で変わる
        // ただし処理器は 1 回の処理で入力と同じフレーム数までしか取り出さず、余った音はパイプに残し、足りない分は無音で埋める
        // そのため再生中の遅れは、新しい速度の定常の遅れより長ければ減らずに残り、短ければ無音を挟んで新しい速度の値まで伸びる
        // 新しい区間には、それまでの遅れと新しい速度の定常の遅れの長いほうを使い、旧速度の音を新速度の音が追い越さないようにする
        // 等倍との間で切り替わる (SoundTouch の有無が変わる) ときは、下で再生グラフごと組み直すので、この値は使われない
        session.outputDelaySec = session.soundTouchNode === null
            ? 0
            : Math.max(session.outputDelaySec, estimateSoundTouchOutputDelaySec(nextRate));
        // 次の区間の音がもう出始めている区間は参照されないので捨てる
        while (
            session.previousFeedSegments.length > 1
            && session.previousFeedSegments[1].startedAt + session.previousFeedSegments[1].outputDelaySec <= now
        ) {
            session.previousFeedSegments.shift();
        }
    }

    playbackRate.value = nextRate;
    // 現在の区間は playbackRate から読むので、新しい速度を入れてから今の位置を求める
    if (isPlaying.value === true && context !== null && activePlaybackSession !== null) {
        playheadSec.value = getPlaybackPositionSec(context.currentTime);
    }
    if (activePlaybackSession !== null) {
        // 等倍と等倍以外の間で切り替わるときは SoundTouch の有無が変わるので、再生グラフを組み直す
        const hasSoundTouch = activePlaybackSession.soundTouchNode !== null;
        if (hasSoundTouch !== shouldUseSoundTouch(nextRate)) {
            // 末尾まで読み終えて残りの音を待っている間は組み直さない (末尾から組み直すと先頭へ戻って再生が始まってしまう)
            if (isPlaying.value === true && activePlaybackSession.hasSourceEnded === false) {
                void startPlayback(playheadSec.value).catch(handlePlaybackStartFailure);
            }
        } else {
            applyPlaybackRateToNodes(
                activePlaybackSession.source,
                activePlaybackSession.soundTouchNode,
                nextRate,
            );
            // 速度だけ変えてグラフを組み直さないときは、旧速度で読み込み済みの音を含む区間の列から、今の時刻以降のソロの予定を書き直す
            if (isPlaying.value === true && context !== null) {
                applySoloAutomation(activePlaybackSession.gain, getFeedSegments(activePlaybackSession), context.currentTime);
            }
        }
    }
    markProjectDirty();
}


/**
 * 与えた秒数に最も近い音響イベント区間の境界へジャンプする。
 * Stop 解除後すぐ次の発話に戻りたい等の用途で使う想定 (現状は未使用、将来用に残す)
 */
export function snapNearestEventBoundary(second: number): number {
    if (isSnapEnabled.value === false || audioEventSegments.value.length === 0) {
        return second;
    }
    const candidates = audioEventSegments.value.flatMap((segment) => [segment.startSec, segment.endSec]);
    return candidates.reduce((best, candidate) => (
        Math.abs(candidate - second) < Math.abs(best - second) ? candidate : best
    ), second);
}
