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
import { encodeAudioBufferToFLAC } from '~/utils/flac';
import { buildSegmentExportFilename, sanitizeExportFilenameStem } from '~/utils/format';
import { downloadBlob } from '~/utils/picker';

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
 * ダイアログの初期状態と、未指定時のデフォルトに使う
 */
export function buildDefaultExportFilter(): ExportFilter {
    const map = new Map<string, Set<string | null>>();
    for (const speaker of speakers.value) {
        const tagIds: Array<string | null> = [null, ...speaker.tags.map((tag) => tag.id)];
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
 * 出力単位 (単区間または隣接マージ済み) を FLAC バイナリへエンコードする
 */
function encodeSegmentUnitToFLAC(buffer: AudioBuffer, unit: SegmentExportUnit): Uint8Array {
    const concatenatedBuffer = concatenateSegmentsWithGapSilence(buffer, unit.segments);
    return encodeAudioBufferToFLAC(concatenatedBuffer, 0, concatenatedBuffer.duration);
}


/**
 * 話者ごとに、各リージョン (または隣接マージ済み区間) を FLAC ファイルとして切り出して zip にまとめる
 *
 * @param showSnackbar 通知表示用コールバック
 * @param filter 書き出し対象フィルタ。省略時は全話者・全タグを対象とする
 * @param mode `segments` は短ギャップ隣接区間を連結、`segments-strict` は 1 区間 1 ファイル
 */
export async function exportSegmentZip(
    showSnackbar: SnackbarShow,
    filter?: ExportFilter,
    mode: 'segments' | 'segments-strict' = 'segments',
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

        // 話者ごとに 1 から振り直す連番 (タグサブフォルダをまたいで共通)
        const localIndexBySpeakerId = new Map<string, number>();

        for (const unit of exportUnits) {
            const speaker = speakers.value.find((item) => item.id === unit.speakerId);
            if (speaker === undefined) {
                continue;
            }
            const nextLocalIndex = (localIndexBySpeakerId.get(unit.speakerId) ?? 0) + 1;
            localIndexBySpeakerId.set(unit.speakerId, nextLocalIndex);

            const exportStartSec = unit.segments[0].startSec;
            const exportEndSec = unit.segments[unit.segments.length - 1].endSec;
            const speakerFolderName = `${String(speaker.order + 1).padStart(2, '0')}_${sanitizeExportFilenameStem(speaker.name, `speaker_${speaker.order + 1}`)}`;
            const tagFolderName = resolveTagFolderName(speaker.id, unit.tagId);
            const finalFolderName = tagFolderName === null ? speakerFolderName : `${speakerFolderName}/${tagFolderName}`;
            const flacName = buildSegmentExportFilename(nextLocalIndex, exportStartSec, exportEndSec);
            const flacData = encodeSegmentUnitToFLAC(buffer, unit);
            // 話者フォルダの中をさらにタグ別にサブフォルダ化することで、書き出し後の TTS 学習素材選別を機械化しやすくする
            zip.folder(finalFolderName)?.file(flacName, flacData);
        }

        const blob = await zip.generateAsync({ type: 'blob' });
        downloadBlob(blob, 'stenciler-segments.zip');
        if (shouldMergeAdjacent === true) {
            showSnackbar('success', '区間ごとに分割した音声を書き出しました。短い無音で隣接する同一話者・同一タグの区間は 1 ファイルにまとめています。');
        } else {
            showSnackbar('success', '区間ごとに分割 (厳密) した音声を書き出しました。');
        }
    } catch (error) {
        console.error('Failed to export segment FLAC zip:', error);
        showSnackbar('error', '分割音声の書き出しに失敗しました。選択範囲を確認して、もう一度書き出してください。');
    } finally {
        isExporting.value = false;
    }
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
 */
export async function exportConcatenatedZip(showSnackbar: SnackbarShow, filter?: ExportFilter): Promise<void> {
    if (isExporting.value === true) {
        return;
    }
    const buffer = audioBufferSignal.value;
    if (buffer === null) {
        return;
    }

    isExporting.value = true;
    try {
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
            const flacData = await encodeAudioBufferToFLAC(concatenatedBuffer, 0, concatenatedBuffer.duration);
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
