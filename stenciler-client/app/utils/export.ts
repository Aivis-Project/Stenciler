import dayjs from 'dayjs';
import JSZip from 'jszip';

import {
    EXPORT_ADJACENT_MERGE_MAX_GAP_SEC,
    EXPORT_CONCATENATED_BETWEEN_UTTERANCE_SILENCE_SEC,
} from '~/constants';
import {
    audioBufferSignal,
    isExporting,
    orderedSpeakers,
    regions,
    speakers,
} from '~/stores/editor';
import Utils from '~/utils';
import { encodeAudioBufferToFLAC } from '~/utils/flac';
import { buildSegmentExportFilename, sanitizeExportFilenameStem } from '~/utils/format';
import { downloadBlob } from '~/utils/picker';
import { buildProjectFile } from '~/utils/project';

import type { Region } from '~/types';
import type { SnackbarShow } from '~/utils/types';


/** 音声書き出しダイアログで選べる 3 モード */
export type ExportMode = 'segments' | 'segments-strict' | 'concatenated';


/**
 * 書き出し対象を絞り込むためのフィルタ。
 * 話者 ID と「その話者ごとのタグ ID 集合 (`null` = タグなし)」を選択状態として保持する
 *
 * 設計意図: タグ機能の追加に伴い、ユーザーは「話者Aのタグなしだけ書き出す」「話者Bの歌唱だけ書き出す」などを
 * 1 回のエクスポート操作で行いたい。話者単位とタグ単位を分けず、`Map<speakerId, Set<tagIdOrNull>>` の 2 段
 * 構造に統一することで、UI のチェックボックスツリーとそのままマッピングできる
 */
export type ExportFilter = {
    /** key: speakerId、value: 当該話者で書き出し対象に含めるタグ ID 集合 (`null` がタグなし) */
    speakerTagSelections: Map<string, Set<string | null>>;
};


/** 区間分割書き出しの 1 出力単位 (厳密モードでは segments は常に 1 件) */
type SegmentExportUnit = {
    speakerId: string;
    tagId: string | null;
    segments: Array<{ startSec: number; endSec: number }>;
};


/** 他話者リージョンとの交差 1 件分 (manifest の overlaps 配列に記録する) */
type OverlapInterval = {
    speakerId: string;
    startSec: number;
    endSec: number;
};


/** 出力単位 1 件分のオーバーラップ集計結果 */
type UnitOverlapInfo = {
    /** 他話者リージョンとの交差リスト (時系列順)。空配列なら clean */
    overlaps: OverlapInterval[];
    /** 交差区間のユニオン合計秒数 (複数話者の同時被りを二重に数えない) */
    overlapTotalSec: number;
    /** ユニオン合計秒数 ÷ 出力単位の実音声合計秒数 (0.0〜1.0) */
    overlapRatio: number;
};


/** 書き出し zip に同梱する manifest の 1 ファイル分エントリ */
type ExportManifestFileEntry = {
    /** zip 内の相対パス */
    path: string;
    speakerId: string;
    speakerName: string;
    tagId: string | null;
    tagName: string | null;
    /** 元タイムライン上の出力範囲 (最初の子区間の開始〜最後の子区間の終了) */
    startSec: number;
    endSec: number;
    /** 出力を構成する子区間 (隣接マージ時は複数、厳密モードでは常に 1 件) */
    segments: Array<{ startSec: number; endSec: number }>;
    /** 他話者の声が 1 サンプルでも重なっているか (= overlapped フォルダ行きか) */
    isOverlapped: boolean;
    /** 被り相手の話者と交差区間のリスト */
    overlaps: Array<{ speakerId: string; speakerName: string; startSec: number; endSec: number }>;
    overlapTotalSec: number;
    overlapRatio: number;
};


/**
 * 出力単位の各子区間と、他話者リージョンとの時間交差を集計する。
 *
 * 設計意図: clean / overlapped の分類は手動ラベルでなく全話者マスクからの導出値とする。
 * 「音になっている人声はすべていずれかのトラックでマスクされている」運用が前提で、
 * 種別 (通常 / その他・ガヤ) を問わず自分以外の全リージョンを交差判定の相手にする。
 * 隣接マージのギャップ部分は無音置換されて他話者の声が混入しないため、判定対象は子区間のみとする
 *
 * @param unit 出力単位 (隣接マージ済みの場合は子区間が複数)
 * @param allRegions 全リージョン (フィルタ前の全体。書き出し対象外の話者のマスクも判定に使う)
 * @returns 交差リストとユニオン集計
 */
function computeUnitOverlap(unit: SegmentExportUnit, allRegions: Region[]): UnitOverlapInfo {
    // 子区間ごとに他話者リージョンとの交差を収集する
    const overlaps: OverlapInterval[] = [];
    for (const segment of unit.segments) {
        for (const region of allRegions) {
            if (region.speakerId === unit.speakerId) {
                continue;
            }
            const intersectStart = Math.max(segment.startSec, region.startSec);
            const intersectEnd = Math.min(segment.endSec, region.endSec);
            if (intersectEnd > intersectStart) {
                overlaps.push({
                    speakerId: region.speakerId,
                    startSec: Number(intersectStart.toFixed(3)),
                    endSec: Number(intersectEnd.toFixed(3)),
                });
            }
        }
    }
    overlaps.sort((a, b) => a.startSec - b.startSec);

    // 被り秒数は交差区間のユニオン長で数える (2 人同時に被った時間を 2 倍にしない)。
    // 初回は currentStart が -Infinity のままなので、確定済み区間があるときだけ加算する (Infinity 同士の減算は NaN になる)
    let unionTotalSec = 0;
    let currentStart = Number.NEGATIVE_INFINITY;
    let currentEnd = Number.NEGATIVE_INFINITY;
    for (const interval of overlaps) {
        if (interval.startSec > currentEnd) {
            if (Number.isFinite(currentStart) === true) {
                unionTotalSec += currentEnd - currentStart;
            }
            currentStart = interval.startSec;
            currentEnd = interval.endSec;
        } else {
            currentEnd = Math.max(currentEnd, interval.endSec);
        }
    }
    if (Number.isFinite(currentStart) === true) {
        unionTotalSec += currentEnd - currentStart;
    }

    // 被り率の分母は出力単位の実音声合計 (マージ時の無音ギャップは含めない)
    const totalDurationSec = unit.segments.reduce((sum, segment) => sum + (segment.endSec - segment.startSec), 0);
    return {
        overlaps,
        overlapTotalSec: Number(unionTotalSec.toFixed(3)),
        overlapRatio: totalDurationSec > 0 ? unionTotalSec / totalDurationSec : 0,
    };
}


/**
 * 被り率 (0.0〜1.0) をファイル名向けのパーセント整数へ変換する。
 * 微小な被りが `0%` と矛盾表記にならないよう切り上げで 1〜100 に収める
 *
 * @param overlapRatio 被り率
 * @returns 1〜100 のパーセント整数
 */
function formatOverlapPercent(overlapRatio: number): number {
    return Math.min(100, Math.max(1, Math.ceil(overlapRatio * 100)));
}


/**
 * リージョンがフィルタの選択に合致するか判定する。
 * 話者そのものが選択されていなければ false、話者は選択されているがタグが選択されていなければ false
 */
function isRegionIncluded(region: Region, filter: ExportFilter): boolean {
    const tagSelection = filter.speakerTagSelections.get(region.speakerId);
    if (tagSelection === undefined) {
        return false;
    }
    // タグなし (= 通常発話) は `null` キーで照合する。`Set` は値の同一性比較なので `null` キーで一意
    return tagSelection.has(region.tagId);
}


/**
 * 「全話者・全タグ」(タグなしを含む) を選択した状態のフィルタを作る。
 * ダイアログの初期状態と、未指定時のデフォルトに使う。
 * 種別が「その他 (ガヤ)」の話者はガヤ自体のセグメントが通常不要なため、初期選択から外す (空集合にする)
 */
export function buildDefaultExportFilter(): ExportFilter {
    const map = new Map<string, Set<string | null>>();
    for (const speaker of speakers.value) {
        const tagIds: Array<string | null> = speaker.kind === 'other'
            ? []
            : [null, ...speaker.tags.map((tag) => tag.id)];
        map.set(speaker.id, new Set<string | null>(tagIds));
    }
    return { speakerTagSelections: map };
}


/**
 * 話者 ID とタグ ID の組み合わせキーを作る。
 * 同一話者・同一タグのリージョンだけをまとめて隣接マージ対象にする
 */
function buildSpeakerTagGroupKey(speakerId: string, tagId: string | null): string {
    return `${speakerId}\0${tagId ?? '\0null'}`;
}


/**
 * 同一話者・同一タグ内で、短いギャップで隣接するリージョンを 1 出力単位にまとめる
 *
 * @param groupedRegions 話者+タグで既に分けられたリージョン (開始時刻昇順を前提としない)
 * @returns マージ後の出力単位配列
 */
function mergeAdjacentRegionsInGroup(groupedRegions: Region[]): SegmentExportUnit[] {
    if (groupedRegions.length === 0) {
        return [];
    }
    const sortedRegions = [...groupedRegions].sort((a, b) => a.startSec - b.startSec);
    const units: SegmentExportUnit[] = [];
    let currentSegments: Array<{ startSec: number; endSec: number }> = [{
        startSec: sortedRegions[0].startSec,
        endSec: sortedRegions[0].endSec,
    }];
    const speakerId = sortedRegions[0].speakerId;
    const tagId = sortedRegions[0].tagId;

    for (let index = 1; index < sortedRegions.length; index += 1) {
        const region = sortedRegions[index];
        const previousSegment = currentSegments[currentSegments.length - 1];
        const gapSec = region.startSec - previousSegment.endSec;
        // タグ違いはグループ分け済み。ギャップが短ければ「誤分割された 1 発話」とみなして連結対象にする
        if (gapSec >= 0 && gapSec <= EXPORT_ADJACENT_MERGE_MAX_GAP_SEC) {
            currentSegments.push({ startSec: region.startSec, endSec: region.endSec });
        } else {
            units.push({ speakerId, tagId, segments: currentSegments });
            currentSegments = [{ startSec: region.startSec, endSec: region.endSec }];
        }
    }
    units.push({ speakerId, tagId, segments: currentSegments });
    return units;
}


/**
 * フィルタ済みリージョンから、区間分割書き出し用の出力単位リストを組み立てる
 *
 * @param filteredRegions 書き出し対象リージョン
 * @param shouldMergeAdjacent 短いギャップの隣接区間を 1 ファイルにまとめるか
 */
function buildSegmentExportUnits(filteredRegions: Region[], shouldMergeAdjacent: boolean): SegmentExportUnit[] {
    if (shouldMergeAdjacent === false) {
        return filteredRegions.map((region) => ({
            speakerId: region.speakerId,
            tagId: region.tagId,
            segments: [{ startSec: region.startSec, endSec: region.endSec }],
        }));
    }

    const regionsBySpeakerAndTag = new Map<string, Region[]>();
    for (const region of filteredRegions) {
        const groupKey = buildSpeakerTagGroupKey(region.speakerId, region.tagId);
        const groupRegions = regionsBySpeakerAndTag.get(groupKey) ?? [];
        groupRegions.push(region);
        regionsBySpeakerAndTag.set(groupKey, groupRegions);
    }

    return Array.from(regionsBySpeakerAndTag.values()).flatMap((groupRegions) => mergeAdjacentRegionsInGroup(groupRegions));
}


/**
 * 複数区間を、区間間に元タイムラインと同長の無音を挿入しながら 1 つの AudioBuffer に連結する。
 * 厳密モード (segments が 1 件) では単区間切り出しと同じ結果になる
 *
 * @param buffer 元音声
 * @param segments 連結する区間 (時系列順)
 * @returns 連結済み AudioBuffer
 */
function concatenateSegmentsWithGapSilence(
    buffer: AudioBuffer,
    segments: Array<{ startSec: number; endSec: number }>,
): AudioBuffer {
    if (segments.length === 1) {
        const sampleRate = buffer.sampleRate;
        const channelCount = buffer.numberOfChannels;
        const startIndex = Math.round(segments[0].startSec * sampleRate);
        const endIndex = Math.round(segments[0].endSec * sampleRate);
        const sliceLength = endIndex - startIndex;
        const slicedBuffer = new OfflineAudioContext(channelCount, sliceLength, sampleRate).createBuffer(
            channelCount,
            sliceLength,
            sampleRate,
        );
        for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
            slicedBuffer.copyToChannel(
                buffer.getChannelData(channelIndex).slice(startIndex, endIndex) as unknown as Parameters<AudioBuffer['copyToChannel']>[0],
                channelIndex,
                0,
            );
        }
        return slicedBuffer;
    }

    const sampleRate = buffer.sampleRate;
    const channelCount = buffer.numberOfChannels;
    const chunksByChannel = Array.from({ length: channelCount }, () => [] as Float32Array[]);

    for (let segmentIndex = 0; segmentIndex < segments.length; segmentIndex += 1) {
        const segment = segments[segmentIndex];
        const startIndex = Math.round(segment.startSec * sampleRate);
        const endIndex = Math.round(segment.endSec * sampleRate);
        for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
            chunksByChannel[channelIndex].push(buffer.getChannelData(channelIndex).slice(startIndex, endIndex));
        }
        if (segmentIndex < segments.length - 1) {
            const gapSec = segments[segmentIndex + 1].startSec - segment.endSec;
            const silenceSamples = Math.max(0, Math.round(gapSec * sampleRate));
            if (silenceSamples > 0) {
                const silenceChunk = new Float32Array(silenceSamples);
                for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
                    chunksByChannel[channelIndex].push(silenceChunk);
                }
            }
        }
    }

    const totalSamples = chunksByChannel[0].reduce((total, chunk) => total + chunk.length, 0);
    const offlineContext = new OfflineAudioContext(channelCount, totalSamples, sampleRate);
    const concatenatedBuffer = offlineContext.createBuffer(channelCount, totalSamples, sampleRate);
    for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
        let cursor = 0;
        for (const chunk of chunksByChannel[channelIndex]) {
            concatenatedBuffer.copyToChannel(
                chunk as unknown as Parameters<AudioBuffer['copyToChannel']>[0],
                channelIndex,
                cursor,
            );
            cursor += chunk.length;
        }
    }
    return concatenatedBuffer;
}


/**
 * 複数の AudioBuffer を固定長無音でつないで 1 本にする。
 * 話者ごと連結で、別発話ブロック同士を 1.5 秒無音で区切るときに使う
 *
 * @param audioBuffers 連結するバッファ (同一 sampleRate / channelCount を前提)
 * @param betweenSilenceSec バッファ間に挿入する無音 (秒)
 */
function concatenateAudioBuffersWithSilence(audioBuffers: AudioBuffer[], betweenSilenceSec: number): AudioBuffer {
    if (audioBuffers.length === 0) {
        throw new Error('concatenateAudioBuffersWithSilence requires at least one AudioBuffer');
    }
    if (audioBuffers.length === 1) {
        return audioBuffers[0];
    }

    const sampleRate = audioBuffers[0].sampleRate;
    const channelCount = audioBuffers[0].numberOfChannels;
    const silenceSamples = Math.max(0, Math.round(betweenSilenceSec * sampleRate));
    const silenceChunk = silenceSamples > 0 ? new Float32Array(silenceSamples) : null;
    const chunksByChannel = Array.from({ length: channelCount }, () => [] as Float32Array[]);

    for (let bufferIndex = 0; bufferIndex < audioBuffers.length; bufferIndex += 1) {
        const audioBuffer = audioBuffers[bufferIndex];
        for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
            chunksByChannel[channelIndex].push(audioBuffer.getChannelData(channelIndex));
        }
        if (bufferIndex < audioBuffers.length - 1 && silenceChunk !== null) {
            for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
                chunksByChannel[channelIndex].push(silenceChunk);
            }
        }
    }

    const totalSamples = chunksByChannel[0].reduce((total, chunk) => total + chunk.length, 0);
    const offlineContext = new OfflineAudioContext(channelCount, totalSamples, sampleRate);
    const concatenatedBuffer = offlineContext.createBuffer(channelCount, totalSamples, sampleRate);
    for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
        let cursor = 0;
        for (const chunk of chunksByChannel[channelIndex]) {
            concatenatedBuffer.copyToChannel(
                chunk as unknown as Parameters<AudioBuffer['copyToChannel']>[0],
                channelIndex,
                cursor,
            );
            cursor += chunk.length;
        }
    }
    return concatenatedBuffer;
}


/**
 * 出力単位 (単区間または隣接マージ済み) を FLAC バイナリへエンコードする。
 * @param buffer 元音声
 * @param unit 切り出す区間
 * @param bitDepth 保存するビット深度
 * @returns FLAC バイナリ
 */
function encodeSegmentUnitToFLAC(buffer: AudioBuffer, unit: SegmentExportUnit, bitDepth: 16 | 24): Uint8Array {
    const concatenatedBuffer = concatenateSegmentsWithGapSilence(buffer, unit.segments);
    return encodeAudioBufferToFLAC(concatenatedBuffer, 0, concatenatedBuffer.duration, bitDepth);
}


/**
 * 話者ごとに、各リージョン (または隣接マージ済み区間) を FLAC ファイルとして切り出して zip にまとめる
 *
 * @param showSnackbar 通知表示用コールバック
 * @param filter 書き出し対象フィルタ。省略時は全話者・全タグを対象とする
 * @param mode `segments` は短ギャップ隣接区間を連結、`segments-strict` は 1 区間 1 ファイル
 * @param bitDepth 保存するビット深度
 */
export async function exportSegmentZip(
    showSnackbar: SnackbarShow,
    filter?: ExportFilter,
    mode: 'segments' | 'segments-strict' = 'segments',
    bitDepth: 16 | 24 = 16,
): Promise<void> {
    if (isExporting.value === true) {
        return;
    }
    const buffer = audioBufferSignal.value;
    if (buffer === null) {
        return;
    }

    isExporting.value = true;
    try {
        // FLAC エンコードがメインスレッドを長く占有する前に、書き出しボタンの処理中表示を画面へ出す
        await Utils.waitForNextPaint();

        // フィルタ未指定なら「全話者・全タグ」相当を使う
        const effectiveFilter = filter ?? buildDefaultExportFilter();
        const zip = new JSZip();
        const filteredRegions = regions.value
            .filter((region) => region.endSec > region.startSec && isRegionIncluded(region, effectiveFilter));

        if (filteredRegions.length === 0) {
            showSnackbar('warning', '選択条件に合致する選択範囲がありません。話者・タグの選択を見直してください。');
            return;
        }

        const shouldMergeAdjacent = mode === 'segments';
        const exportUnits = buildSegmentExportUnits(filteredRegions, shouldMergeAdjacent)
            .sort((a, b) => a.segments[0].startSec - b.segments[0].startSec);

        // 話者ごとに 1 から振り直す連番 (clean / overlapped とタグサブフォルダをまたいで共通。時系列で追える)
        const localIndexBySpeakerId = new Map<string, number>();
        // manifest に記録するファイルエントリ (zip への格納順 = 時系列順)
        const manifestFiles: ExportManifestFileEntry[] = [];
        // 話者 ID → 表示名の逆引き (manifest の overlaps に被り相手の名前を載せるのに使う)
        const speakerNameById = new Map(speakers.value.map((item) => [item.id, item.name]));
        let overlappedFileCount = 0;

        for (const unit of exportUnits) {
            const speaker = speakers.value.find((item) => item.id === unit.speakerId);
            if (speaker === undefined) {
                continue;
            }
            const nextLocalIndex = (localIndexBySpeakerId.get(unit.speakerId) ?? 0) + 1;
            localIndexBySpeakerId.set(unit.speakerId, nextLocalIndex);

            // 他話者マスクとの交差から clean / overlapped を自動分類する (フィルタ対象外の話者のマスクも判定に使う)
            const overlapInfo = computeUnitOverlap(unit, regions.value);
            const isOverlapped = overlapInfo.overlaps.length > 0;
            if (isOverlapped === true) {
                overlappedFileCount += 1;
            }

            const exportStartSec = unit.segments[0].startSec;
            const exportEndSec = unit.segments[unit.segments.length - 1].endSec;
            const speakerFolderName = `${String(speaker.order + 1).padStart(2, '0')}_${sanitizeExportFilenameStem(speaker.name, `speaker_${speaker.order + 1}`)}`;
            // 話者フォルダ直下を clean / overlapped で分け、「他話者混入なし」の保証をフォルダ名だけで読めるようにする
            const overlapFolderName = isOverlapped === true ? 'overlapped' : 'clean';
            const tagFolderName = resolveTagFolderName(speaker.id, unit.tagId);
            const finalFolderName = tagFolderName === null
                ? `${speakerFolderName}/${overlapFolderName}`
                : `${speakerFolderName}/${overlapFolderName}/${tagFolderName}`;
            // overlapped 側のファイル名には被り率を付け、フォルダをフラット化しても混入度合いが追えるようにする
            const overlapPercent = isOverlapped === true ? formatOverlapPercent(overlapInfo.overlapRatio) : null;
            const flacName = buildSegmentExportFilename(nextLocalIndex, exportStartSec, exportEndSec, overlapPercent);
            const flacData = encodeSegmentUnitToFLAC(buffer, unit, bitDepth);
            // 話者フォルダの中をさらにタグ別にサブフォルダ化することで、書き出し後の TTS 学習素材選別を機械化しやすくする
            zip.folder(finalFolderName)?.file(flacName, flacData);

            // manifest エントリを積む (被り相手の話者名も解決して機械処理と人間の目視の両方で追えるようにする)
            const tagName = unit.tagId !== null
                ? speaker.tags.find((tag) => tag.id === unit.tagId)?.name ?? null
                : null;
            manifestFiles.push({
                path: `${finalFolderName}/${flacName}`,
                speakerId: speaker.id,
                speakerName: speaker.name,
                tagId: unit.tagId,
                tagName,
                startSec: exportStartSec,
                endSec: exportEndSec,
                segments: unit.segments.map((segment) => ({ startSec: segment.startSec, endSec: segment.endSec })),
                isOverlapped,
                overlaps: overlapInfo.overlaps.map((interval) => ({
                    speakerId: interval.speakerId,
                    speakerName: speakerNameById.get(interval.speakerId) ?? '',
                    startSec: interval.startSec,
                    endSec: interval.endSec,
                })),
                overlapTotalSec: overlapInfo.overlapTotalSec,
                overlapRatio: Number(overlapInfo.overlapRatio.toFixed(4)),
            });
        }

        // manifest はプロジェクト JSON を無加工で埋め込み、書き出し由来の情報だけを files に追加するラッパー形式。
        // マスクの正本スキーマをプロジェクト JSON の 1 つに保ちながら、消費側が交差計算を再実装せずに済むようにする
        const manifest = {
            version: 1,
            exportedAt: dayjs().toISOString(),
            exportMode: mode,
            project: buildProjectFile(),
            files: manifestFiles,
        };
        zip.file('manifest.json', JSON.stringify(manifest, null, 2));

        const blob = await zip.generateAsync({ type: 'blob' });
        downloadBlob(blob, 'stenciler-segments.zip');
        // 書き出し結果の内訳 (混入なし / 重なりあり) を通知に含め、意図しない被りの見落としに気づけるようにする
        const cleanFileCount = manifestFiles.length - overlappedFileCount;
        const summaryText = `他話者との重なりなし ${cleanFileCount}件 / 重なりあり ${overlappedFileCount}件に分類しています。`;
        if (shouldMergeAdjacent === true) {
            showSnackbar('success', `区間ごとに分割した音声を書き出しました。${summaryText}`);
        } else {
            showSnackbar('success', `区間ごとに分割 (厳密) した音声を書き出しました。${summaryText}`);
        }
    } catch (error) {
        console.error('Failed to export segment FLAC zip:', error);
        showSnackbar('error', '分割音声の書き出しに失敗しました。選択範囲を確認して、もう一度書き出してください。');
    } finally {
        isExporting.value = false;
    }
}


/**
 * 現在のフィルタ選択とモードで書き出した場合の clean / overlapped 件数を事前集計する。
 * 書き出しダイアログのサマリ表示に使い、ズーム倍率によっては視認できない微小な被りにも書き出し前に気づけるようにする
 *
 * @param filter 書き出し対象フィルタ
 * @param mode 書き出しモード (segments-strict のみマージなしで数える。concatenated は連結前の発話まとまり単位)
 * @returns clean / overlapped それぞれの出力ファイル数
 */
export function summarizeExportOverlap(filter: ExportFilter, mode: ExportMode): { cleanCount: number; overlappedCount: number } {
    const filteredRegions = regions.value
        .filter((region) => region.endSec > region.startSec && isRegionIncluded(region, filter));
    const shouldMergeAdjacent = mode !== 'segments-strict';
    const exportUnits = buildSegmentExportUnits(filteredRegions, shouldMergeAdjacent);
    // 実際の書き出しと同じ交差判定で overlapped 件数を数える (FLAC エンコードはしないので軽量)
    let overlappedCount = 0;
    for (const unit of exportUnits) {
        const overlapInfo = computeUnitOverlap(unit, regions.value);
        if (overlapInfo.overlaps.length > 0) {
            overlappedCount += 1;
        }
    }
    return { cleanCount: exportUnits.length - overlappedCount, overlappedCount };
}


/**
 * 話者 ID とリージョン側 `tagId` から、書き出し時に使うサブフォルダ名を決める。
 * タグなしリージョンはサブフォルダを作らず話者フォルダ直下に置く方が一覧性が高いため `null` を返す
 *
 * @param speakerId 話者 ID
 * @param tagId リージョンの tagId
 * @returns サブフォルダ名。タグなしは `null`
 */
function resolveTagFolderName(speakerId: string, tagId: string | null): string | null {
    if (tagId === null) {
        return null;
    }
    const speaker = speakers.value.find((item) => item.id === speakerId);
    if (speaker === undefined) {
        return null;
    }
    const tag = speaker.tags.find((item) => item.id === tagId);
    if (tag === undefined) {
        return null;
    }
    return sanitizeExportFilenameStem(tag.name, 'tag');
}


/**
 * 話者ごとに全選択区間を 1 本の FLAC に連結して zip にまとめる。
 * 区間分割 (既定) と同じ基準で「1 発話まとまり」と判定したブロック内は元タイムラインと同長の無音を使い、
 * ブロック同士の間だけ固定無音 (`EXPORT_CONCATENATED_BETWEEN_UTTERANCE_SILENCE_SEC`) を挿入する
 *
 * @param showSnackbar 通知表示用コールバック
 * @param filter 書き出し対象フィルタ。省略時は全話者・全タグを対象とする
 * @param bitDepth 保存するビット深度
 */
export async function exportConcatenatedZip(
    showSnackbar: SnackbarShow,
    filter?: ExportFilter,
    bitDepth: 16 | 24 = 16,
): Promise<void> {
    if (isExporting.value === true) {
        return;
    }
    const buffer = audioBufferSignal.value;
    if (buffer === null) {
        return;
    }

    isExporting.value = true;
    try {
        // 複数話者の連結バッファ生成と FLAC エンコードより先に、書き出し中であることを画面へ知らせる
        await Utils.waitForNextPaint();

        const effectiveFilter = filter ?? buildDefaultExportFilter();
        const zip = new JSZip();
        let exportedSpeakerCount = 0;
        for (const speaker of orderedSpeakers.value) {
            const speakerRegions = regions.value
                .filter((region) => (
                    region.speakerId === speaker.id
                    && region.endSec > region.startSec
                    && isRegionIncluded(region, effectiveFilter)
                ))
                .sort((a, b) => a.startSec - b.startSec);
            if (speakerRegions.length === 0) {
                continue;
            }
            exportedSpeakerCount += 1;

            // 区間分割 (既定) と同じ隣接マージで「1 発話まとまり」単位を作り、時系列順に並べる
            const utteranceUnits = buildSegmentExportUnits(speakerRegions, true)
                .sort((a, b) => a.segments[0].startSec - b.segments[0].startSec);
            const utteranceBuffers = utteranceUnits.map((unit) => concatenateSegmentsWithGapSilence(buffer, unit.segments));
            const concatenatedBuffer = concatenateAudioBuffersWithSilence(
                utteranceBuffers,
                EXPORT_CONCATENATED_BETWEEN_UTTERANCE_SILENCE_SEC,
            );
            const outputName = `${String(speaker.order + 1).padStart(2, '0')}_${sanitizeExportFilenameStem(speaker.name, `speaker_${speaker.order + 1}`)}.flac`;
            const flacData = encodeAudioBufferToFLAC(concatenatedBuffer, 0, concatenatedBuffer.duration, bitDepth);
            zip.file(outputName, flacData);
        }
        if (exportedSpeakerCount === 0) {
            showSnackbar('warning', '選択条件に合致する選択範囲がありません。話者・タグの選択を見直してください。');
            return;
        }
        const blob = await zip.generateAsync({ type: 'blob' });
        downloadBlob(blob, 'stenciler-concatenated.zip');
        showSnackbar('success', '話者ごとに連結した音声を書き出しました。');
    } catch (error) {
        console.error('Failed to export concatenated FLAC zip:', error);
        showSnackbar('error', '連結音声の書き出しに失敗しました。選択範囲を確認して、もう一度書き出してください。');
    } finally {
        isExporting.value = false;
    }
}
