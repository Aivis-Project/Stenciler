/** Worker へ送る要求。1 本の FLAC を begin → append / silence (複数回) → finish の順に送る */
export type FLACEncoderRequest =
    | { type: 'begin'; sampleRate: number; channelCount: number; bitDepth: 16 | 24; totalSamples: number }
    | { type: 'append'; channels: Float32Array[] }
    | { type: 'silence'; sampleCount: number }
    | { type: 'finish' };

/** Worker からの応答。要求 1 件につき 1 件返る */
export type FLACEncoderResponse =
    | { type: 'done' }
    | { type: 'finished'; data: Uint8Array }
    | { type: 'error'; message: string };


/**
 * 1 本の FLAC を構成する部品。
 * 元音声のサンプル範囲 [startFrame, endFrame) か、指定サンプル数の無音のどちらか
 */
export type FLACEncodePart =
    | { startFrame: number; endFrame: number }
    | { silenceFrames: number };


/** 1 回の追加要求で Worker へ送る最大サンプル数 (44.1kHz で約 24 秒)。長い区間でも一度に抱える PCM を抑える */
const MAX_APPEND_FRAMES = 1024 * 1024;

/** 同時に立てる Worker の上限。これ以上増やしても、ZIP へまとめる処理と CPU の取り合いになる */
const MAX_WORKER_COUNT = 4;


/**
 * 部品の並びから、出力される FLAC の総サンプル数を求める
 * @param parts FLAC を構成する部品
 * @returns 1 チャンネルあたりの総サンプル数
 */
export function countFLACEncodeFrames(parts: FLACEncodePart[]): number {
    return parts.reduce((total, part) => total + ('silenceFrames' in part ? part.silenceFrames : part.endFrame - part.startFrame), 0);
}


/**
 * 1 つの Worker と、その Worker へ送った要求の応答待ちをまとめる
 */
class FLACEncoderWorkerClient {

    /** 要求と応答をやり取りする Worker。dispose() で終了する */
    private readonly worker: Worker;

    /** 応答待ちの要求の完了処理。Worker は要求を 1 件ずつ処理するので、同時に待つのは 1 件だけ */
    private pending: { resolve: (response: FLACEncoderResponse) => void; reject: (error: Error) => void } | null = null;

    constructor() {
        // Vite はこの new URL() の形を見つけて Worker を別に束ねる (import 文ではないので ~/ エイリアスは使えない)
        this.worker = new Worker(new URL('../workers/flac-encoder.ts', import.meta.url), { type: 'module' });
        this.worker.onmessage = (event: MessageEvent<FLACEncoderResponse>) => {
            const pending = this.pending;
            this.pending = null;
            if (event.data.type === 'error') {
                pending?.reject(new Error(event.data.message));
            } else {
                pending?.resolve(event.data);
            }
        };
        this.worker.onerror = (event) => {
            const pending = this.pending;
            this.pending = null;
            pending?.reject(new Error(event.message));
        };
    }

    /**
     * 要求を送り、その応答を待つ
     * @param request 送る要求
     * @param transfer 所有権ごと渡す ArrayBuffer (コピーを避ける)
     * @returns Worker からの応答
     */
    async request(request: FLACEncoderRequest, transfer: Transferable[] = []): Promise<FLACEncoderResponse> {
        return await new Promise<FLACEncoderResponse>((resolve, reject) => {
            this.pending = { resolve, reject };
            this.worker.postMessage(request, transfer);
        });
    }

    /**
     * Worker を終了し、応答待ちの要求があれば失敗させる
     */
    dispose(): void {
        this.worker.terminate();
        this.pending?.reject(new Error('FLAC encoder worker was terminated.'));
        this.pending = null;
    }
}


/**
 * FLAC エンコード用の Worker を複数立て、FLAC 1 本ずつを空いている Worker へ割り振る。
 * 書き出し 1 回ごとに作り、終わったら dispose() で Worker ごと libFLAC の確保領域を解放する
 */
export class FLACEncoderPool {

    /** プールが所有する全 Worker。dispose() で全て終了する */
    private readonly clients: FLACEncoderWorkerClient[];

    /** 手の空いている Worker */
    private readonly idleClients: FLACEncoderWorkerClient[];

    /** Worker が空くのを待っている encode() の再開処理。空いた順に先頭から渡す */
    private readonly waiters: Array<{ resolve: (client: FLACEncoderWorkerClient) => void; reject: (error: Error) => void }> = [];

    /** dispose() 済みか。以降の encode() はすぐに失敗させる */
    private isDisposed = false;

    /**
     * @param workerCount 立てる Worker の数。省略時は CPU のコア数から決める (メインスレッド用に 1 コア残す)
     */
    constructor(workerCount?: number) {
        const count = workerCount ?? Math.max(1, Math.min(MAX_WORKER_COUNT, (navigator.hardwareConcurrency ?? 2) - 1));
        this.clients = Array.from({ length: count }, () => new FLACEncoderWorkerClient());
        this.idleClients = [...this.clients];
    }

    /**
     * 元音声の部品を並べた 1 本の FLAC をエンコードする。
     * 部品は送る直前に元音声から切り出すので、メインスレッドで同時に抱える PCM は 1 回の追加分だけになる
     * @param buffer 元音声
     * @param parts FLAC を構成する部品 (並べた順に出力される)
     * @param bitDepth 保存するビット深度
     * @param onFramesEncoded エンコードを終えたサンプル数を、追加のたびに受け取るコールバック
     * @returns FLAC バイナリ
     */
    async encode(
        buffer: AudioBuffer,
        parts: FLACEncodePart[],
        bitDepth: 16 | 24,
        onFramesEncoded?: (frameCount: number) => void,
    ): Promise<Uint8Array> {
        const client = await this.acquire();
        try {
            await client.request({
                type: 'begin',
                sampleRate: buffer.sampleRate,
                channelCount: buffer.numberOfChannels,
                bitDepth,
                totalSamples: countFLACEncodeFrames(parts),
            });
            for (const part of parts) {
                if ('silenceFrames' in part) {
                    if (part.silenceFrames > 0) {
                        await client.request({ type: 'silence', sampleCount: part.silenceFrames });
                        onFramesEncoded?.(part.silenceFrames);
                    }
                    continue;
                }
                // 長い区間は分けて送り、Worker への 1 回の受け渡しで抱える PCM の量を抑える
                for (let startFrame = part.startFrame; startFrame < part.endFrame; startFrame += MAX_APPEND_FRAMES) {
                    const endFrame = Math.min(part.endFrame, startFrame + MAX_APPEND_FRAMES);
                    // subarray() のまま送ると元音声のバッファ全体が複製されるため、slice() で範囲だけを切り出して所有権ごと渡す
                    const channels = Array.from({ length: buffer.numberOfChannels }, (_, channelIndex) => (
                        buffer.getChannelData(channelIndex).slice(startFrame, endFrame)
                    ));
                    await client.request({ type: 'append', channels }, channels.map((channel) => channel.buffer));
                    onFramesEncoded?.(endFrame - startFrame);
                }
            }
            const response = await client.request({ type: 'finish' });
            if (response.type !== 'finished') {
                throw new Error('FLAC encoder worker did not return the encoded data.');
            }
            return response.data;
        } finally {
            this.release(client);
        }
    }

    /**
     * 全 Worker を終了し、Worker の空きを待っている encode() を失敗させる
     */
    dispose(): void {
        this.isDisposed = true;
        for (const client of this.clients) {
            client.dispose();
        }
        for (const waiter of this.waiters.splice(0)) {
            waiter.reject(new Error('FLAC encoder pool was disposed.'));
        }
    }

    /**
     * 手の空いている Worker を 1 つ取り出す。全て使用中なら空くまで待つ
     */
    private async acquire(): Promise<FLACEncoderWorkerClient> {
        if (this.isDisposed === true) {
            throw new Error('FLAC encoder pool was disposed.');
        }
        const idleClient = this.idleClients.pop();
        if (idleClient !== undefined) {
            return idleClient;
        }
        return await new Promise<FLACEncoderWorkerClient>((resolve, reject) => {
            this.waiters.push({ resolve, reject });
        });
    }

    /**
     * 使い終わった Worker を、待っている encode() があればそこへ、なければ空きへ戻す
     */
    private release(client: FLACEncoderWorkerClient): void {
        if (this.isDisposed === true) {
            return;
        }
        const waiter = this.waiters.shift();
        if (waiter !== undefined) {
            waiter.resolve(client);
            return;
        }
        this.idleClients.push(client);
    }
}
