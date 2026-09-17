import FLAC from 'libflacjs/dist/libflac.js';

import type { StreamMetadata } from 'libflacjs/dist/index.js';


/**
 * AudioBuffer の指定区間を独立した FLAC バイナリへエンコードする。
 * libFLAC の共有メモリ上で区間ごとのエンコーダーだけを開閉し、確保領域をその都度返却する。
 * @param buffer エンコード元の音声バッファ
 * @param startSec 区間の開始秒
 * @param endSec 区間の終了秒
 * @param bitDepth 保存するビット深度
 * @returns 指定区間だけを収録した FLAC バイナリ
 */
export function encodeAudioBufferToFLAC(
    buffer: AudioBuffer,
    startSec: number,
    endSec: number,
    bitDepth: 16 | 24 = 16,
): Uint8Array {
    const startIndex = Math.max(0, Math.round(startSec * buffer.sampleRate));
    const endIndex = Math.min(buffer.length, Math.round(endSec * buffer.sampleRate));
    // 正負とも同じ倍率で PCM へ戻し、元が整数 PCM なら丸めによる値の変化を生じさせない
    const pcmScale = 2 ** (bitDepth - 1);
    const channelData = Array.from({ length: buffer.numberOfChannels }, (_, channelIndex) => (
        Int32Array.from(buffer.getChannelData(channelIndex).slice(startIndex, endIndex), (sample) => (
            Math.max(-pcmScale, Math.min(pcmScale - 1, Math.round(sample * pcmScale)))
        ))
    ));

    // libFLAC 本体は使い回しつつ、独立ファイルごとに必要なエンコーダー状態だけを作成する
    const totalSamples = endIndex - startIndex;
    const encoderID = FLAC.create_libflac_encoder(
        buffer.sampleRate,
        buffer.numberOfChannels,
        bitDepth,
        8,
        totalSamples,
        true,
    );
    if (encoderID === 0) {
        throw new Error('Failed to create FLAC encoder.');
    }

    const encodedChunks: Uint8Array[] = [];
    let streamMetadata: StreamMetadata | undefined;
    try {
        // コールバックで圧縮データと終了時の STREAMINFO を受け取り、1つの FLAC へ集約する
        const initializeStatus = FLAC.init_encoder_stream(
            encoderID,
            (chunk) => { encodedChunks.push(chunk); },
            (metadata) => { streamMetadata = metadata; },
        );
        if (initializeStatus !== 0) {
            throw new Error(`Failed to initialize FLAC encoder. status: ${initializeStatus}`);
        }
        if (
            FLAC.FLAC__stream_encoder_process(encoderID, channelData, totalSamples) === false
            || FLAC.FLAC__stream_encoder_finish(encoderID) === false
        ) {
            throw new Error(`Failed to encode FLAC. encoder state: ${FLAC.FLAC__stream_encoder_get_state(encoderID)}`);
        }
    } finally {
        // ファイル固有のエンコーダー状態を即座に返却し、次の区間へメモリを再利用できる状態に戻す
        FLAC.FLAC__stream_encoder_delete(encoderID);
    }

    // libflacjs の出力チャンクを独立したファイルへ結合する
    const encodedLength = encodedChunks.reduce((length, chunk) => length + chunk.length, 0);
    const encodedData = new Uint8Array(encodedLength);
    let writeOffset = 0;
    for (const chunk of encodedChunks) {
        encodedData.set(chunk, writeOffset);
        writeOffset += chunk.length;
    }

    // コールバックで確定した総サンプル数と MD5 を STREAMINFO へ書き戻す
    if (streamMetadata === undefined) {
        throw new Error('FLAC metadata was not generated.');
    }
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
