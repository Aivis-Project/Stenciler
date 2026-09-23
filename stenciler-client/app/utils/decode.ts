/**
 * 編集用 AudioBuffer へのデコード。
 *
 * 設計意図: 数時間の音声を decodeAudioData() へ丸ごと渡すと、圧縮データのコピーと Chromium 内部の中間バッファが
 * 最終的な AudioBuffer と同時に確保され、メモリの少ない環境では "Unable to decode audio data" で失敗する。
 * また進捗を知る手段がなく、完了まで何も表示できない。
 * そこで FLAC と WAV は、最終的な長さの AudioBuffer を先に 1 本だけ確保し、ファイルを数 MB ずつ読みながら順に書き込む。
 * 同時に保持するのは最終バッファと 1 区切り分のデータだけになり、区切りごとに進捗を返せる。
 * 総サンプル数を事前に読めない形式 (MP3 など) だけ、従来どおりファイル全体をまとめてデコードする
 */


/**
 * デコードの進み具合を受け取るコールバック。
 * 引数は 0〜1 の割合で、全体量が事前に分からない形式では null
 */
export type DecodeProgressCallback = (ratio: number | null) => void;


/**
 * 編集用 AudioBuffer の確保に失敗したことを表すエラー。
 * 形式の誤りと区別し、画面ではメモリ不足として案内する
 */
export class AudioBufferAllocationError extends Error {
    constructor(cause: unknown) {
        super('Failed to allocate the AudioBuffer for editing.', { cause });
        this.name = 'AudioBufferAllocationError';
    }
}


/** FLAC を decodeAudioData() へ渡す 1 区切りの目安の大きさ (区切りはこの位置以降の最初のフレーム境界) */
const FLAC_PIECE_BYTES = 4 * 1024 * 1024;

/** フレーム境界を探すときに一度に読む大きさ。フレームは通常数十 KB 以下なので、次のフレームの先頭まで収まる */
const FLAC_FRAME_SEARCH_BYTES = 1024 * 1024;

/** WAV を 1 回に読んで変換するサンプルフレーム数 (44.1kHz で約 24 秒) */
const WAV_PIECE_FRAMES = 1024 * 1024;


/** FLAC の STREAMINFO から読み取る、分割デコードに必要な情報 */
type FLACStreamInfo = {
    sampleRate: number;
    channelCount: number;
    bitsPerSample: number;
    /** 1 チャンネルあたりの総サンプル数。0 は不明を表す */
    totalSamples: number;
    /** STREAMINFO に記録された最大フレーム長 (バイト)。0 は不明を表す */
    maxFrameBytes: number;
    /** 最初の音声フレームの開始位置 (バイト) */
    audioOffset: number;
    /** 各区切りの先頭に付ける、総サンプル数と MD5 を消した STREAMINFO だけのヘッダー */
    pieceHeader: Uint8Array;
};


/** WAV の fmt / data チャンクから読み取る、自前の変換に必要な情報 */
type WaveLayout = {
    sampleRate: number;
    channelCount: number;
    /** 1 サンプルあたりのバイト数 */
    bytesPerSample: number;
    /** 整数 PCM か浮動小数点か */
    sampleFormat: 'int' | 'float';
    /** 1 サンプルフレーム (全チャンネル分) のバイト数 */
    blockAlign: number;
    dataOffset: number;
    /** ファイル末尾で切れている場合は実際に読める長さへ詰めた値 */
    dataBytes: number;
};


// FLAC のフレームヘッダーは CRC-8 (多項式 0x07)、フレーム全体は CRC-16 (多項式 0x8005) で検査する
// ref: https://www.rfc-editor.org/rfc/rfc9639.html#name-frame-header
const CRC8_TABLE = Uint8Array.from({ length: 256 }, (_, index) => {
    let crc = index;
    for (let bit = 0; bit < 8; bit += 1) {
        crc = (crc & 0x80) !== 0 ? ((crc << 1) ^ 0x07) & 0xff : (crc << 1) & 0xff;
    }
    return crc;
});
const CRC16_TABLE = Uint16Array.from({ length: 256 }, (_, index) => {
    let crc = index << 8;
    for (let bit = 0; bit < 8; bit += 1) {
        crc = (crc & 0x8000) !== 0 ? ((crc << 1) ^ 0x8005) & 0xffff : (crc << 1) & 0xffff;
    }
    return crc;
});


/**
 * 元音声のサンプルレートを保った編集用 AudioBuffer へデコードする。
 * 再生デバイスへのリサンプルは AudioBufferSourceNode に任せ、書き出しに使う波形を保持する。
 * @param file 読み込む音声ファイル
 * @param onProgress デコードの進み具合を受け取るコールバック
 * @returns 元音声のサンプルレートで復号した音声バッファ
 */
export async function decodeAudio(file: File, onProgress?: DecodeProgressCallback): Promise<AudioBuffer> {
    const reportProgress = onProgress ?? (() => undefined);
    const header = new Uint8Array(await file.slice(0, 4).arrayBuffer());
    const signature = String.fromCharCode(...header);

    // FLAC は総サンプル数が STREAMINFO に記録されていれば分割してデコードする
    if (signature === 'fLaC') {
        const streamInfo = await readFLACStreamInfo(file);
        if (streamInfo !== null && streamInfo.totalSamples > 0) {
            return await decodeFLACInPieces(file, streamInfo, reportProgress);
        }
    }

    // 整数 PCM と浮動小数点の WAV は、decodeAudioData() を通さずに自前で読む
    if (signature === 'RIFF' || signature === 'RF64') {
        const layout = await readWaveLayout(file);
        if (layout !== null) {
            return await decodeWaveInPieces(file, layout, reportProgress);
        }
    }

    reportProgress(null);
    return await decodeWholeFile(file);
}


/**
 * 最終的な長さの AudioBuffer を確保する。
 * 確保できないときは、形式の誤りと区別できるよう AudioBufferAllocationError に変えて投げる
 * @param length 1 チャンネルあたりのサンプル数
 * @param numberOfChannels チャンネル数
 * @param sampleRate サンプルレート
 * @returns 無音で初期化された AudioBuffer
 */
function allocateAudioBuffer(length: number, numberOfChannels: number, sampleRate: number): AudioBuffer {
    try {
        return new AudioBuffer({ length, numberOfChannels, sampleRate });
    } catch (error) {
        throw new AudioBufferAllocationError(error);
    }
}


/**
 * FLAC のメタデータブロックを読み、STREAMINFO と最初の音声フレームの位置を返す。
 * @param file FLAC ファイル
 * @returns 分割デコードに必要な情報。STREAMINFO が壊れているときは null
 */
async function readFLACStreamInfo(file: File): Promise<FLACStreamInfo | null> {
    // 先頭のメタデータブロックは必ず STREAMINFO (本体 34 バイト)
    // ref: https://www.rfc-editor.org/rfc/rfc9639.html#name-streaminfo
    const head = new Uint8Array(await file.slice(0, 42).arrayBuffer());
    if (head.length < 42 || (head[4] & 0x7f) !== 0 || ((head[5] << 16) | (head[6] << 8) | head[7]) !== 34) {
        return null;
    }
    const info = head.subarray(8, 42);
    const maxFrameBytes = (info[7] << 16) | (info[8] << 8) | info[9];
    const sampleRate = (info[10] << 12) | (info[11] << 4) | (info[12] >> 4);
    const channelCount = ((info[12] >> 1) & 0x07) + 1;
    const bitsPerSample = (((info[12] & 0x01) << 4) | (info[13] >> 4)) + 1;
    // 総サンプル数は 36 ビットあるので、32 ビットを超える部分はビット演算を使わずに掛け算で足す
    const totalSamples = (info[13] & 0x0f) * 2 ** 32 + ((info[14] << 24) >>> 0) + (info[15] << 16) + (info[16] << 8) + info[17];

    // 各区切りを単体の FLAC として読ませるため、STREAMINFO だけを最後のメタデータブロックとして持つヘッダーを作る
    // 区切りの長さは元の総サンプル数と一致しないので、総サンプル数 (不明扱いの 0) と MD5 を消しておく
    const pieceHeader = new Uint8Array(42);
    pieceHeader.set(head);
    pieceHeader[4] = 0x80;
    pieceHeader[8 + 13] &= 0xf0;
    pieceHeader.fill(0, 8 + 14, 42);

    // 残りのメタデータブロック (シークテーブルや埋め込み画像) を飛ばし、音声フレームの開始位置を求める
    let blockOffset = 4;
    for (;;) {
        const blockHeader = new Uint8Array(await file.slice(blockOffset, blockOffset + 4).arrayBuffer());
        if (blockHeader.length < 4) {
            return null;
        }
        const blockLength = (blockHeader[1] << 16) | (blockHeader[2] << 8) | blockHeader[3];
        blockOffset += 4 + blockLength;
        if ((blockHeader[0] & 0x80) !== 0) {
            break;
        }
    }
    return {
        sampleRate,
        channelCount,
        bitsPerSample,
        totalSamples,
        maxFrameBytes,
        audioOffset: blockOffset,
        pieceHeader,
    };
}


/**
 * バイト列の指定位置が FLAC のフレームヘッダーとして妥当なら、その長さを返す。
 * 同期コード・予約値・CRC-8 を検査するので、音声データ中の偶然の一致はほとんど弾ける
 * @param bytes 検査するバイト列
 * @param index フレームヘッダーの開始候補
 * @returns CRC-8 まで含めたヘッダーの長さ。ヘッダーでなければ -1
 */
function measureFLACFrameHeader(bytes: Uint8Array, index: number): number {
    if (index + 4 > bytes.length || bytes[index] !== 0xff || (bytes[index + 1] & 0xfe) !== 0xf8) {
        return -1;
    }
    const blockSizeCode = bytes[index + 2] >> 4;
    const sampleRateCode = bytes[index + 2] & 0x0f;
    const channelCode = bytes[index + 3] >> 4;
    const sampleSizeCode = (bytes[index + 3] >> 1) & 0x07;
    // 予約済みの値が使われていれば、フレームヘッダーではない
    if (blockSizeCode === 0 || sampleRateCode === 0x0f || channelCode > 10 || sampleSizeCode === 3 || (bytes[index + 3] & 0x01) !== 0) {
        return -1;
    }

    // フレーム番号 (またはサンプル番号) は UTF-8 と同じ可変長で、先頭バイトから続くバイト数が決まる
    let cursor = index + 4;
    if (cursor >= bytes.length) {
        return -1;
    }
    const leadByte = bytes[cursor];
    let continuationCount: number;
    if ((leadByte & 0x80) === 0) {
        continuationCount = 0;
    } else if ((leadByte & 0xe0) === 0xc0) {
        continuationCount = 1;
    } else if ((leadByte & 0xf0) === 0xe0) {
        continuationCount = 2;
    } else if ((leadByte & 0xf8) === 0xf0) {
        continuationCount = 3;
    } else if ((leadByte & 0xfc) === 0xf8) {
        continuationCount = 4;
    } else if ((leadByte & 0xfe) === 0xfc) {
        continuationCount = 5;
    } else if (leadByte === 0xfe) {
        continuationCount = 6;
    } else {
        return -1;
    }
    cursor += 1;
    for (let count = 0; count < continuationCount; count += 1) {
        if (cursor >= bytes.length || (bytes[cursor] & 0xc0) !== 0x80) {
            return -1;
        }
        cursor += 1;
    }

    // ブロック長とサンプルレートは、コードによってはヘッダーの末尾に実値が続く
    if (blockSizeCode === 6) {
        cursor += 1;
    } else if (blockSizeCode === 7) {
        cursor += 2;
    }
    if (sampleRateCode === 12) {
        cursor += 1;
    } else if (sampleRateCode === 13 || sampleRateCode === 14) {
        cursor += 2;
    }
    if (cursor >= bytes.length) {
        return -1;
    }

    let crc = 0;
    for (let position = index; position < cursor; position += 1) {
        crc = CRC8_TABLE[crc ^ bytes[position]];
    }
    return crc === bytes[cursor] ? cursor + 1 - index : -1;
}


/**
 * フレームヘッダー候補から始まるフレームを、フレーム末尾の CRC-16 で確かめる。
 * 次のフレームヘッダーの直前 2 バイトが、そこまでの CRC-16 と一致すれば本物のフレームと判断する
 * @param bytes 検査するバイト列
 * @param index フレームヘッダー候補の位置
 * @param headerLength 候補のヘッダー長
 * @param isFileEnd バイト列の末尾がファイルの末尾か
 * @returns 本物なら 'valid'、偽物なら 'invalid'、バイト列の中で判断できなければ 'need-more'
 */
function verifyFLACFrame(bytes: Uint8Array, index: number, headerLength: number, isFileEnd: boolean): 'valid' | 'invalid' | 'need-more' {
    let crc = 0;
    let crcEnd = index;
    for (let nextIndex = index + headerLength + 2; nextIndex <= bytes.length; nextIndex += 1) {
        // 次のフレーム候補の直前 2 バイトを除いた範囲まで CRC-16 を進める
        while (crcEnd < nextIndex - 2) {
            crc = ((crc << 8) & 0xffff) ^ CRC16_TABLE[(crc >> 8) ^ bytes[crcEnd]];
            crcEnd += 1;
        }
        const isBoundary = nextIndex === bytes.length ? isFileEnd : measureFLACFrameHeader(bytes, nextIndex) > 0;
        if (isBoundary === true && crc === ((bytes[nextIndex - 2] << 8) | bytes[nextIndex - 1])) {
            return 'valid';
        }
    }
    return isFileEnd === true ? 'invalid' : 'need-more';
}


/**
 * 指定位置以降で最初の FLAC フレームの開始位置を探す。
 * @param file FLAC ファイル
 * @param fromOffset 探し始める位置
 * @param streamInfo STREAMINFO の情報
 * @returns フレームの開始位置。見つからなければファイルの長さ
 */
async function findFLACFrameStart(file: File, fromOffset: number, streamInfo: FLACStreamInfo): Promise<number> {
    // 1 フレームと次のヘッダーが確実に収まる長さを読む
    const windowBytes = Math.max(FLAC_FRAME_SEARCH_BYTES, streamInfo.maxFrameBytes * 2 + 64);
    let windowStart = fromOffset;
    while (windowStart < file.size) {
        const windowEnd = Math.min(file.size, windowStart + windowBytes);
        const bytes = new Uint8Array(await file.slice(windowStart, windowEnd).arrayBuffer());
        const isFileEnd = windowEnd === file.size;
        let nextWindowStart = windowEnd;
        for (let index = 0; index < bytes.length; index += 1) {
            const headerLength = measureFLACFrameHeader(bytes, index);
            if (headerLength < 0) {
                continue;
            }
            const verification = verifyFLACFrame(bytes, index, headerLength, isFileEnd);
            if (verification === 'valid') {
                return windowStart + index;
            }
            // 読んだ範囲の終わりでフレームが切れているなら、候補の位置から読み直して確かめる
            // 読み直した範囲の先頭でも収まらない候補は、フレームとしては長すぎるので偽物として飛ばす
            if (verification === 'need-more' && index > 0) {
                nextWindowStart = windowStart + index;
                break;
            }
        }
        // ヘッダーの途中で読み込み範囲が切れていても、次の範囲で拾えるように少し重ねて進める
        windowStart = nextWindowStart === windowEnd && isFileEnd === false ? Math.max(windowStart + 1, windowEnd - 16) : nextWindowStart;
    }
    return file.size;
}


/**
 * FLAC をフレーム境界で数 MB ずつに分け、区切りごとに decodeAudioData() して 1 本の AudioBuffer へ書き込む。
 * FLAC のフレームは互いに独立して復号できるので、フレーム境界で分けても元の波形とサンプル単位で一致する
 * @param file FLAC ファイル
 * @param streamInfo STREAMINFO の情報
 * @param reportProgress 進捗を受け取るコールバック
 * @returns デコード済みの音声バッファ
 */
async function decodeFLACInPieces(file: File, streamInfo: FLACStreamInfo, reportProgress: DecodeProgressCallback): Promise<AudioBuffer> {
    const target = allocateAudioBuffer(streamInfo.totalSamples, streamInfo.channelCount, streamInfo.sampleRate);
    // decodeAudioData() は Context のサンプルレートへリサンプルするため、元音声と同じレートの Context を使い回す
    const context = new OfflineAudioContext(streamInfo.channelCount, 1, streamInfo.sampleRate);
    const audioBytes = file.size - streamInfo.audioOffset;
    let pieceStart = streamInfo.audioOffset;
    let writtenSamples = 0;
    reportProgress(0);

    while (pieceStart < file.size) {
        // 目安の大きさを超えた位置にある最初のフレーム境界で区切る
        const pieceEnd = pieceStart + FLAC_PIECE_BYTES >= file.size
            ? file.size
            : await findFLACFrameStart(file, pieceStart + FLAC_PIECE_BYTES, streamInfo);
        const frames = await file.slice(pieceStart, pieceEnd).arrayBuffer();
        const piece = new Uint8Array(streamInfo.pieceHeader.length + frames.byteLength);
        piece.set(streamInfo.pieceHeader);
        piece.set(new Uint8Array(frames), streamInfo.pieceHeader.length);
        const decoded = await context.decodeAudioData(piece.buffer);

        if (decoded.numberOfChannels !== streamInfo.channelCount || writtenSamples + decoded.length > streamInfo.totalSamples) {
            throw new Error('Decoded FLAC piece does not match the STREAMINFO.');
        }
        for (let channelIndex = 0; channelIndex < decoded.numberOfChannels; channelIndex += 1) {
            const samples = decoded.getChannelData(channelIndex);
            if (streamInfo.bitsPerSample === 16) {
                restoreSigned16BitScale(samples);
            }
            target.copyToChannel(samples, channelIndex, writtenSamples);
        }
        writtenSamples += decoded.length;
        pieceStart = pieceEnd;
        reportProgress((pieceStart - streamInfo.audioOffset) / audioBytes);
    }

    // 区切りの合計が STREAMINFO と合わなければ、フレーム境界の判定を誤っている
    if (writtenSamples !== streamInfo.totalSamples) {
        throw new Error(`Decoded FLAC length (${writtenSamples}) does not match the STREAMINFO (${streamInfo.totalSamples}).`);
    }
    return target;
}


/**
 * Chromium のデコーダが変換した符号付き 16bit PCM の値を、正負共通の倍率へ揃え直す。
 * Chromium は正側を 32767、負側を 32768 で割って float にするので、元の整数値を復元して 32768 で割り直す。
 * 16bit 素材の切り出しと 24bit 書き出しで値を変えないためである
 * ref: https://chromium.googlesource.com/chromium/src/+/refs/heads/main/media/base/audio_sample_types.h
 * @param samples 書き換えるチャンネルのサンプル列
 */
function restoreSigned16BitScale(samples: Float32Array): void {
    for (let sampleIndex = 0; sampleIndex < samples.length; sampleIndex += 1) {
        if (samples[sampleIndex] > 0) {
            samples[sampleIndex] = Math.round(samples[sampleIndex] * 32767) / 32768;
        }
    }
}


/**
 * WAV (RIFF / RF64) のチャンクをたどり、fmt と data の位置と形式を読む。
 * @param file WAV ファイル
 * @returns 自前で変換できる形式なら配置情報、それ以外は null
 */
async function readWaveLayout(file: File): Promise<WaveLayout | null> {
    const riffHeader = new DataView(await file.slice(0, 12).arrayBuffer());
    if (riffHeader.byteLength < 12 || riffHeader.getUint32(8) !== 0x57415645) {
        return null;
    }

    let sampleRate: number | undefined;
    let channelCount = 0;
    let bitsPerSample = 0;
    let sampleFormat: 'int' | 'float' | null = null;
    let blockAlign = 0;
    // RF64 は data チャンクの長さを ds64 チャンクの 64 ビット値で持つ
    // ref: https://tech.ebu.ch/docs/tech/tech3306v1_1.pdf
    let rf64DataBytes: number | undefined;

    for (let chunkOffset = 12; chunkOffset + 8 <= file.size;) {
        const chunkHeader = new DataView(await file.slice(chunkOffset, chunkOffset + 8).arrayBuffer());
        const chunkID = chunkHeader.getUint32(0);
        const chunkSize = chunkHeader.getUint32(4, true);
        const dataOffset = chunkOffset + 8;

        if (chunkID === 0x64733634 && chunkSize >= 16) {
            // ds64: RIFF 全体の長さ (8 バイト) に続く data チャンクの長さ
            const ds64 = new DataView(await file.slice(dataOffset, dataOffset + 16).arrayBuffer());
            rf64DataBytes = ds64.getUint32(8, true) + ds64.getUint32(12, true) * 2 ** 32;
        } else if (chunkID === 0x666d7420 && chunkSize >= 16) {
            // fmt チャンクの先頭 16 バイトは、通常の PCM と拡張形式で共通
            const format = new DataView(await file.slice(dataOffset, dataOffset + Math.min(chunkSize, 40)).arrayBuffer());
            let formatTag = format.getUint16(0, true);
            channelCount = format.getUint16(2, true);
            sampleRate = format.getUint32(4, true);
            blockAlign = format.getUint16(12, true);
            bitsPerSample = format.getUint16(14, true);
            // WAVE_FORMAT_EXTENSIBLE は、サブフォーマット GUID の先頭 2 バイトが実際の形式タグになる
            // ref: https://learn.microsoft.com/en-us/windows-hardware/drivers/audio/converting-between-format-tags-and-subformat-guids
            if (formatTag === 0xfffe && format.byteLength >= 40) {
                const subFormat = new Uint8Array(format.buffer, 24, 16);
                const isKnownGUID = [0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71]
                    .every((value, index) => subFormat[index + 2] === value);
                formatTag = isKnownGUID === true ? format.getUint16(24, true) : 0;
            }
            if (formatTag === 0x0001 && [8, 16, 24, 32].includes(bitsPerSample) === true) {
                sampleFormat = 'int';
            } else if (formatTag === 0x0003 && [32, 64].includes(bitsPerSample) === true) {
                sampleFormat = 'float';
            } else {
                return null;
            }
        } else if (chunkID === 0x64617461) {
            // data: fmt より前に来る壊れたファイルや、1 サンプルの大きさと合わない配置は扱わない
            if (sampleRate === undefined || sampleFormat === null || channelCount === 0 || blockAlign !== channelCount * (bitsPerSample / 8)) {
                return null;
            }
            const declaredBytes = chunkSize === 0xffffffff && rf64DataBytes !== undefined ? rf64DataBytes : chunkSize;
            return {
                sampleRate,
                channelCount,
                bytesPerSample: bitsPerSample / 8,
                sampleFormat,
                blockAlign,
                dataOffset,
                dataBytes: Math.min(declaredBytes, file.size - dataOffset),
            };
        }
        // 奇数長のチャンクに付く 1 バイトの余白も含めて次へ進む
        chunkOffset = dataOffset + chunkSize + chunkSize % 2;
    }
    return null;
}


/**
 * WAV の data チャンクを数 MB ずつ読み、float へ変換して 1 本の AudioBuffer へ書き込む。
 * 整数 PCM は正負共通の倍率 (2 のビット数 - 1 乗) で割り、書き出し時に同じ倍率で掛け戻せば元の整数値に戻るようにする
 * @param file WAV ファイル
 * @param layout fmt / data チャンクの情報
 * @param reportProgress 進捗を受け取るコールバック
 * @returns デコード済みの音声バッファ
 */
async function decodeWaveInPieces(file: File, layout: WaveLayout, reportProgress: DecodeProgressCallback): Promise<AudioBuffer> {
    const totalFrames = Math.floor(layout.dataBytes / layout.blockAlign);
    const target = allocateAudioBuffer(Math.max(1, totalFrames), layout.channelCount, layout.sampleRate);
    const pieceSamples = Array.from({ length: layout.channelCount }, () => new Float32Array(WAV_PIECE_FRAMES));
    reportProgress(0);

    for (let frameStart = 0; frameStart < totalFrames; frameStart += WAV_PIECE_FRAMES) {
        const frameCount = Math.min(WAV_PIECE_FRAMES, totalFrames - frameStart);
        const byteStart = layout.dataOffset + frameStart * layout.blockAlign;
        const view = new DataView(await file.slice(byteStart, byteStart + frameCount * layout.blockAlign).arrayBuffer());

        for (let channelIndex = 0; channelIndex < layout.channelCount; channelIndex += 1) {
            const samples = pieceSamples[channelIndex];
            let byteOffset = channelIndex * layout.bytesPerSample;
            // 形式ごとに分岐をループの外へ出し、サンプルごとの判定を避ける
            switch (layout.sampleFormat === 'float' ? -layout.bytesPerSample : layout.bytesPerSample) {
                case 1:
                    for (let frame = 0; frame < frameCount; frame += 1, byteOffset += layout.blockAlign) {
                        samples[frame] = (view.getUint8(byteOffset) - 128) / 128;
                    }
                    break;
                case 2:
                    for (let frame = 0; frame < frameCount; frame += 1, byteOffset += layout.blockAlign) {
                        samples[frame] = view.getInt16(byteOffset, true) / 32768;
                    }
                    break;
                case 3:
                    for (let frame = 0; frame < frameCount; frame += 1, byteOffset += layout.blockAlign) {
                        const value = view.getUint8(byteOffset) | (view.getUint8(byteOffset + 1) << 8) | (view.getInt8(byteOffset + 2) << 16);
                        samples[frame] = value / 8388608;
                    }
                    break;
                case 4:
                    for (let frame = 0; frame < frameCount; frame += 1, byteOffset += layout.blockAlign) {
                        samples[frame] = view.getInt32(byteOffset, true) / 2147483648;
                    }
                    break;
                case -4:
                    for (let frame = 0; frame < frameCount; frame += 1, byteOffset += layout.blockAlign) {
                        samples[frame] = view.getFloat32(byteOffset, true);
                    }
                    break;
                default:
                    for (let frame = 0; frame < frameCount; frame += 1, byteOffset += layout.blockAlign) {
                        samples[frame] = view.getFloat64(byteOffset, true);
                    }
                    break;
            }
            target.copyToChannel(samples.subarray(0, frameCount), channelIndex, frameStart);
        }
        reportProgress((frameStart + frameCount) / totalFrames);
    }
    return target;
}


/**
 * ファイル全体をまとめて decodeAudioData() する。
 * 総サンプル数を事前に読めない形式 (MP3 など) のためだけに残す経路
 * @param file 音声ファイル
 * @returns デコード済みの音声バッファ
 */
async function decodeWholeFile(file: File): Promise<AudioBuffer> {
    // メタデータの解析器は、この経路を通るときだけロードする
    const { parseBlob } = await import('music-metadata');
    const metadata = await parseBlob(file, { skipCovers: true });
    const sampleRate = metadata.format.sampleRate;
    if (sampleRate === undefined) {
        throw new Error('音声のサンプルレートを取得できませんでした。FLAC / WAV / MP3 の音声ファイルを選択してください。');
    }
    // デコードだけに使うため、レンダリング用の長さは最小限にする
    const context = new OfflineAudioContext(1, 1, sampleRate);
    const buffer = await context.decodeAudioData(await file.arrayBuffer());
    if (metadata.format.lossless === true && metadata.format.bitsPerSample === 16) {
        for (let channelIndex = 0; channelIndex < buffer.numberOfChannels; channelIndex += 1) {
            restoreSigned16BitScale(buffer.getChannelData(channelIndex));
        }
    }
    return buffer;
}
