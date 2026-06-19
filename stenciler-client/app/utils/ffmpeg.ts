import { isFFmpegLoaded, isFFmpegLoading } from '~/stores/editor';
import Utils from '~/utils';

import type { FFmpeg } from '@ffmpeg/ffmpeg';
import type { SnackbarShow } from '~/utils/types';


// ffmpeg.wasm の単一インスタンスを保持する (Signals に包むと内部処理で再生成されて壊れる)
let ffmpegInstance: FFmpeg | null = null;
let ffmpegLoadPromise: Promise<void> | null = null;


/**
 * 現在ロード済みの FFmpeg インスタンスを返す (なければ null)
 */
export function getFFmpegInstance(): FFmpeg | null {
    return ffmpegInstance;
}


/**
 * ffmpeg.wasm を遅延ロードする (1度だけ実行)。
 * 起動時ロードと export 時の二重リクエストが起きないよう、同じ Promise を共有する
 */
export async function loadFFmpeg(showSnackbar: SnackbarShow): Promise<void> {
    if (isFFmpegLoaded.value === true) {
        return;
    }
    if (ffmpegLoadPromise !== null) {
        await ffmpegLoadPromise;
        return;
    }
    ffmpegLoadPromise = (async () => {
        isFFmpegLoading.value = true;
        try {
            // ffmpeg.wasm は Node.js 側で評価されると落ちるため、ブラウザ実行時だけ読み込む
            const [{ FFmpeg }, { toBlobURL }] = await Promise.all([
                import('@ffmpeg/ffmpeg'),
                import('@ffmpeg/util'),
            ]);
            ffmpegInstance = new FFmpeg();
            ffmpegInstance.on('log', ({ message }) => {
                console.log(`[ffmpeg] ${message}`);
            });
            const baseURL = 'https://unpkg.com/@ffmpeg/core@0.12.10/dist/esm';
            const coreURL = await toBlobURL(`${baseURL}/ffmpeg-core.js`, 'text/javascript');
            const wasmURL = await toBlobURL(`${baseURL}/ffmpeg-core.wasm`, 'application/wasm');
            await ffmpegInstance.load({ coreURL, wasmURL });
            isFFmpegLoaded.value = true;
        } catch (error) {
            console.error('Failed to load ffmpeg.wasm:', error);
            showSnackbar('error', 'FFmpeg のロードに失敗しました。ネットワーク接続を確認してください。');
        } finally {
            isFFmpegLoading.value = false;
            ffmpegLoadPromise = null;
        }
    })();
    await ffmpegLoadPromise;
}


/**
 * AudioBuffer の一部区間を 16bit PCM の WAV Blob として返す。
 * ffmpeg.wasm の前段として使い、最終的に FLAC へ変換する
 */
export function audioBufferToWAVBlob(buffer: AudioBuffer, startSec: number, endSec: number): Blob {
    const sampleRate = buffer.sampleRate;
    const channelCount = buffer.numberOfChannels;
    const startIndex = Math.max(0, Math.round(startSec * sampleRate));
    const endIndex = Math.min(buffer.length, Math.round(endSec * sampleRate));
    const sampleCount = Math.max(1, endIndex - startIndex);
    const bytesPerSample = 2;
    const blockAlign = channelCount * bytesPerSample;
    const dataByteLength = sampleCount * blockAlign;
    const wavBuffer = new ArrayBuffer(44 + dataByteLength);
    const view = new DataView(wavBuffer);

    const writeString = (offset: number, value: string) => {
        for (let index = 0; index < value.length; index += 1) {
            view.setUint8(offset + index, value.charCodeAt(index));
        }
    };

    writeString(0, 'RIFF');
    view.setUint32(4, 36 + dataByteLength, true);
    writeString(8, 'WAVE');
    writeString(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, channelCount, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * blockAlign, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, 16, true);
    writeString(36, 'data');
    view.setUint32(40, dataByteLength, true);

    // Web Audio はチャンネル別の planar 配列なので、WAV の interleaved PCM に並べ替える
    for (let index = 0; index < sampleCount; index += 1) {
        for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
            const channelData = buffer.getChannelData(channelIndex);
            const sample = Math.max(-1, Math.min(1, channelData[startIndex + index] ?? 0));
            const byteOffset = 44 + (index * channelCount + channelIndex) * bytesPerSample;
            view.setInt16(byteOffset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
        }
    }

    return new Blob([wavBuffer], { type: 'audio/wav' });
}


/**
 * WAV Blob を FFmpeg.wasm 経由で FLAC バイナリにエンコードする。
 * 仮想 FS の一時ファイルは終わったら必ず掃除する
 */
export async function encodeWAVBlobToFLAC(wavBlob: Blob, outputName: string): Promise<Uint8Array> {
    if (ffmpegInstance === null) {
        throw new Error('FFmpeg is not loaded.');
    }
    const { fetchFile } = await import('@ffmpeg/util');
    const inputName = `${Utils.createUUID()}.wav`;
    await ffmpegInstance.writeFile(inputName, await fetchFile(wavBlob));
    await ffmpegInstance.exec(['-i', inputName, '-vn', '-c:a', 'flac', outputName]);
    const data = await ffmpegInstance.readFile(outputName);

    // ffmpeg.wasm の仮想 FS は同じタブで使い続けるため、エクスポート単位の一時ファイルだけ片付ける
    await ffmpegInstance.deleteFile(inputName);
    await ffmpegInstance.deleteFile(outputName);
    return data as Uint8Array;
}
