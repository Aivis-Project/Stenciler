import JSZip from 'jszip';

import {
    audioBufferSignal,
    isExporting,
    isFFmpegLoaded,
    orderedSpeakers,
    regions,
    speakers,
} from '~/stores/editor';
import { audioBufferToWAVBlob, encodeWAVBlobToFLAC, loadFFmpeg } from '~/utils/ffmpeg';
import { formatTime, sanitizeExportFilenameStem } from '~/utils/format';
import { downloadBlob } from '~/utils/picker';

import type { Region } from '~/types';
import type { SnackbarShow } from '~/utils/types';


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
 * 話者ごとに、各リージョンを個別の FLAC ファイルとして切り出して zip にまとめる
 *
 * @param showSnackbar 通知表示用コールバック
 * @param filter 書き出し対象フィルタ。省略時は全話者・全タグを対象とする
 */
export async function exportSegmentZip(showSnackbar: SnackbarShow, filter?: ExportFilter): Promise<void> {
    if (isExporting.value === true) {
        return;
    }
    const buffer = audioBufferSignal.value;
    if (buffer === null) {
        return;
    }

    isExporting.value = true;
    try {
        // 初回ロード中も busy にしておくことで、単一の FFmpeg インスタンスへ複数 export が流れ込む状態を避ける
        if (isFFmpegLoaded.value === false) {
            showSnackbar('warning', 'FLAC エクスポートには FFmpeg の準備が必要です。');
            await loadFFmpeg(showSnackbar);
        }
        if (isFFmpegLoaded.value === false) {
            return;
        }

        // フィルタ未指定なら「全話者・全タグ」相当を使う
        const effectiveFilter = filter ?? buildDefaultExportFilter();
        const zip = new JSZip();
        const sortedRegions = regions.value
            .filter((region) => region.endSec > region.startSec && isRegionIncluded(region, effectiveFilter))
            .sort((a, b) => a.startSec - b.startSec);

        if (sortedRegions.length === 0) {
            showSnackbar('warning', '選択条件に合致する選択範囲がありません。話者・タグの選択を見直してください。');
            return;
        }

        for (const [index, region] of sortedRegions.entries()) {
            const speaker = speakers.value.find((item) => item.id === region.speakerId);
            if (speaker === undefined) {
                continue;
            }
            const wavBlob = audioBufferToWAVBlob(buffer, region.startSec, region.endSec);
            const flacName = `${String(index + 1).padStart(4, '0')}_${formatTime(region.startSec).replace(':', 'm').replace('.', 's')}.flac`;
            const flacData = await encodeWAVBlobToFLAC(wavBlob, flacName);
            // 話者フォルダの中をさらにタグ別にサブフォルダ化することで、書き出し後の TTS 学習素材選別を機械化しやすくする
            const speakerFolderName = `${String(speaker.order + 1).padStart(2, '0')}_${sanitizeExportFilenameStem(speaker.name, `speaker_${speaker.order + 1}`)}`;
            const tagFolderName = resolveTagFolderName(speaker.id, region.tagId);
            const finalFolderName = tagFolderName === null ? speakerFolderName : `${speakerFolderName}/${tagFolderName}`;
            zip.folder(finalFolderName)?.file(flacName, flacData);
        }

        const blob = await zip.generateAsync({ type: 'blob' });
        downloadBlob(blob, 'stenciler-segments.zip');
        showSnackbar('success', '区間ごとに分割した音声を書き出しました。');
    } catch (error) {
        console.error('Failed to export segment FLAC zip:', error);
        showSnackbar('error', '分割音声の書き出しに失敗しました。選択区間と FFmpeg のログを確認してください。');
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
 * 話者ごとに全選択区間を 1.5秒の無音で連結した FLAC を zip にまとめる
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
        // FFmpeg の仮想ファイルシステムは共有されるため、ロード完了前から export 全体を排他する
        if (isFFmpegLoaded.value === false) {
            showSnackbar('warning', 'FLAC エクスポートには FFmpeg の準備が必要です。');
            await loadFFmpeg(showSnackbar);
        }
        if (isFFmpegLoaded.value === false) {
            return;
        }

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

            const sampleRate = buffer.sampleRate;
            const channelCount = buffer.numberOfChannels;
            const silenceSamples = Math.round(sampleRate * 1.5);
            const chunksByChannel = Array.from({ length: channelCount }, () => [] as Float32Array[]);
            for (const region of speakerRegions) {
                const startIndex = Math.round(region.startSec * sampleRate);
                const endIndex = Math.round(region.endSec * sampleRate);
                // 直接開いたステレオ音声でも、書き出し時にチャンネル構成が変わらないよう全チャンネルを保持する
                for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
                    chunksByChannel[channelIndex].push(buffer.getChannelData(channelIndex).slice(startIndex, endIndex));
                    chunksByChannel[channelIndex].push(new Float32Array(silenceSamples));
                }
            }
            const totalSamples = chunksByChannel[0].reduce((total, chunk) => total + chunk.length, 0);
            const offlineContext = new OfflineAudioContext(channelCount, totalSamples, sampleRate);
            const concatenatedBuffer = offlineContext.createBuffer(channelCount, totalSamples, sampleRate);
            for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
                let cursor = 0;
                for (const chunk of chunksByChannel[channelIndex]) {
                    // copyToChannel の型は Float32Array<ArrayBuffer> を期待するが、
                    // 実体は ArrayBufferLike を許容するので any 経由で型衝突を回避する
                    concatenatedBuffer.copyToChannel(chunk as unknown as Parameters<AudioBuffer['copyToChannel']>[0], channelIndex, cursor);
                    cursor += chunk.length;
                }
            }
            const renderedBlob = audioBufferToWAVBlob(concatenatedBuffer, 0, totalSamples / sampleRate);
            const outputName = `${String(speaker.order + 1).padStart(2, '0')}_${sanitizeExportFilenameStem(speaker.name, `speaker_${speaker.order + 1}`)}.flac`;
            const flacData = await encodeWAVBlobToFLAC(renderedBlob, outputName);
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
        showSnackbar('error', '連結音声の書き出しに失敗しました。選択区間と FFmpeg のログを確認してください。');
    } finally {
        isExporting.value = false;
    }
}
