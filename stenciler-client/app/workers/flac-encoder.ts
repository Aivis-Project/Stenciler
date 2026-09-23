/**
 * FLAC エンコードを受け持つ Web Worker。
 *
 * 設計意図: libFLAC の圧縮はサンプル数に比例して CPU を使い、メインスレッドで動かすと書き出しの間じゅう画面が固まる。
 * この Worker は 1 本の FLAC を「開始 → PCM の追加 (複数回) → 終了」の手順で受け取り、追加のたびに応答を返す。
 * メインスレッドは応答を待ってから次の PCM を切り出して送るので、同時に抱える PCM は 1 回分だけで済む。
 * 1 つの Worker が同時に扱う FLAC は 1 本だけで、並列化は呼び出し側が Worker を複数立てて行う
 */

import FLAC from 'libflacjs/dist/libflac.js';

import type { StreamMetadata } from 'libflacjs/dist/index.js';
import type { FLACEncoderRequest, FLACEncoderResponse } from '~/utils/flac';


/** Worker のグローバルスコープのうち、この Worker が使う部分 (DOM の型定義と衝突させないため最小限だけ宣言する) */
const workerScope = self as unknown as {
    onmessage: ((event: MessageEvent<FLACEncoderRequest>) => void) | null;
    postMessage: (message: FLACEncoderResponse, transfer?: Transferable[]) => void;
};

/** 無音を追加するときに一度に libFLAC へ渡すサンプル数 */
const SILENCE_CHUNK_SAMPLES = 65536;


/** エンコード中の 1 本分の状態 */
type EncoderSession = {
    encoderID: number;
    channelCount: number;
    /** float を整数 PCM へ戻す倍率 (2 のビット数 - 1 乗) */
    pcmScale: number;
    totalSamples: number;
    encodedChunks: Uint8Array[];
    streamMetadata: StreamMetadata | undefined;
};

/** 現在エンコード中の FLAC。開始前と終了後は null */
let session: EncoderSession | null = null;

/** libFLAC の初期化完了を待つ Promise。asm.js 版は同期で初期化されるが、準備完了の通知は非同期に届く */
const readyPromise = FLAC.isReady() === true
    ? Promise.resolve()
    : new Promise<void>((resolve) => { FLAC.on('ready', () => resolve()); });


/**
 * エンコード中の FLAC を破棄し、libFLAC 側の確保領域を返却する
 */
function disposeSession(): void {
    if (session !== null) {
        FLAC.FLAC__stream_encoder_delete(session.encoderID);
        session = null;
    }
}


/**
 * 新しい FLAC のエンコードを始める
 */
function beginSession(sampleRate: number, channelCount: number, bitDepth: 16 | 24, totalSamples: number): void {
    // 前回が途中で失敗していても、新しい 1 本は必ず空の状態から始める
    disposeSession();
    const encoderID = FLAC.create_libflac_encoder(sampleRate, channelCount, bitDepth, 8, totalSamples, true);
    if (encoderID === 0) {
        throw new Error('Failed to create FLAC encoder.');
    }
    const nextSession: EncoderSession = {
        encoderID,
        channelCount,
        pcmScale: 2 ** (bitDepth - 1),
        totalSamples,
        encodedChunks: [],
        streamMetadata: undefined,
    };
    session = nextSession;
    // コールバックで圧縮データと終了時の STREAMINFO を受け取り、1 つの FLAC へ集約する
    const initializeStatus = FLAC.init_encoder_stream(
        encoderID,
        (chunk) => { nextSession.encodedChunks.push(chunk); },
        (metadata) => { nextSession.streamMetadata = metadata; },
    );
    if (initializeStatus !== 0) {
        throw new Error(`Failed to initialize FLAC encoder. status: ${initializeStatus}`);
    }
}


/**
 * float の PCM をチャンネルごとに整数 PCM へ戻して libFLAC へ渡す
 */
function appendSamples(currentSession: EncoderSession, channels: Float32Array[]): void {
    const sampleCount = channels[0]?.length ?? 0;
    if (channels.length !== currentSession.channelCount || sampleCount === 0) {
        return;
    }
    // 正負とも同じ倍率で PCM へ戻し、元が整数 PCM なら丸めによる値の変化を生じさせない
    const scale = currentSession.pcmScale;
    const pcmChannels = channels.map((samples) => {
        const pcm = new Int32Array(samples.length);
        for (let index = 0; index < samples.length; index += 1) {
            pcm[index] = Math.max(-scale, Math.min(scale - 1, Math.round(samples[index] * scale)));
        }
        return pcm;
    });
    if (FLAC.FLAC__stream_encoder_process(currentSession.encoderID, pcmChannels, sampleCount) === false) {
        throw new Error(`Failed to encode FLAC. encoder state: ${FLAC.FLAC__stream_encoder_get_state(currentSession.encoderID)}`);
    }
}


/**
 * 無音を指定サンプル数だけ libFLAC へ渡す
 */
function appendSilence(currentSession: EncoderSession, sampleCount: number): void {
    const silence = new Int32Array(Math.min(SILENCE_CHUNK_SAMPLES, sampleCount));
    const silenceChannels = Array.from({ length: currentSession.channelCount }, () => silence);
    for (let remaining = sampleCount; remaining > 0; remaining -= silence.length) {
        const chunkSamples = Math.min(silence.length, remaining);
        const chunkChannels = chunkSamples === silence.length ? silenceChannels : silenceChannels.map((channel) => channel.subarray(0, chunkSamples));
        if (FLAC.FLAC__stream_encoder_process(currentSession.encoderID, chunkChannels, chunkSamples) === false) {
            throw new Error(`Failed to encode FLAC silence. encoder state: ${FLAC.FLAC__stream_encoder_get_state(currentSession.encoderID)}`);
        }
    }
}


/**
 * エンコードを終えて、独立した 1 つの FLAC バイナリを組み立てる
 */
function finishSession(currentSession: EncoderSession): Uint8Array {
    if (FLAC.FLAC__stream_encoder_finish(currentSession.encoderID) === false) {
        throw new Error(`Failed to finish FLAC. encoder state: ${FLAC.FLAC__stream_encoder_get_state(currentSession.encoderID)}`);
    }

    // libflacjs の出力チャンクを 1 つのファイルへ結合する
    const encodedLength = currentSession.encodedChunks.reduce((length, chunk) => length + chunk.length, 0);
    const encodedData = new Uint8Array(encodedLength);
    let writeOffset = 0;
    for (const chunk of currentSession.encodedChunks) {
        encodedData.set(chunk, writeOffset);
        writeOffset += chunk.length;
    }

    // ストリーム出力では先頭へ戻れないため、コールバックで確定した総サンプル数と MD5 を STREAMINFO へ書き戻す
    const streamMetadata = currentSession.streamMetadata;
    if (streamMetadata === undefined) {
        throw new Error('FLAC metadata was not generated.');
    }
    const totalSamples = currentSession.totalSamples;
    encodedData[21] = (encodedData[21] & 0xf0) | Math.floor(totalSamples / 0x1_0000_0000);
    encodedData[22] = (totalSamples >>> 24) & 0xff;
    encodedData[23] = (totalSamples >>> 16) & 0xff;
    encodedData[24] = (totalSamples >>> 8) & 0xff;
    encodedData[25] = totalSamples & 0xff;
    for (let index = 0; index < 16; index += 1) {
        encodedData[26 + index] = Number.parseInt(streamMetadata.md5sum.slice(index * 2, (index + 1) * 2), 16);
    }
    return encodedData;
}


/**
 * 1 件の要求を処理して応答を返す
 */
function handleRequest(request: FLACEncoderRequest): void {
    try {
        if (request.type === 'begin') {
            beginSession(request.sampleRate, request.channelCount, request.bitDepth, request.totalSamples);
            workerScope.postMessage({ type: 'done' });
            return;
        }
        const currentSession = session;
        if (currentSession === null) {
            throw new Error('FLAC encoding has not been started.');
        }
        if (request.type === 'append') {
            appendSamples(currentSession, request.channels);
            workerScope.postMessage({ type: 'done' });
        } else if (request.type === 'silence') {
            appendSilence(currentSession, request.sampleCount);
            workerScope.postMessage({ type: 'done' });
        } else {
            const data = finishSession(currentSession);
            disposeSession();
            workerScope.postMessage({ type: 'finished', data }, [data.buffer]);
        }
    } catch (error) {
        // 失敗した 1 本は捨て、次の開始要求を受け付けられる状態へ戻す
        disposeSession();
        workerScope.postMessage({ type: 'error', message: error instanceof Error ? error.message : String(error) });
    }
}


// 要求は届いた順に 1 件ずつ処理する (libFLAC の初期化前に届いた要求も順序を保って待たせる)
let requestQueue = readyPromise;
workerScope.onmessage = (event) => {
    requestQueue = requestQueue.then(() => handleRequest(event.data));
};
