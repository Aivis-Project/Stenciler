import JSZip from 'jszip';

import {
    audioBufferSignal,
    isExporting,
    isFFmpegLoaded,
    orderedSpeakers,
    projectFileName,
    regions,
    speakers,
} from '~/stores/editor';
import { audioBufferToWAVBlob, encodeWAVBlobToFLAC, loadFFmpeg } from '~/utils/ffmpeg';
import { formatTime, sanitizeExportFilenameStem } from '~/utils/format';
import { downloadBlob } from '~/utils/picker';
import { buildProjectFile } from '~/utils/project';

import type { SnackbarShow } from '~/utils/types';


/**
 * プロジェクト JSON を別ファイルとして書き出す (上書き保存とは別の経路)
 */
export async function exportProjectJSON(showSnackbar: SnackbarShow): Promise<void> {
    downloadBlob(
        new Blob([JSON.stringify(buildProjectFile(), null, 2)], { type: 'application/json' }),
        projectFileName.value || 'stenciler-project.json',
    );
    showSnackbar('success', 'プロジェクト JSON をエクスポートしました。');
}


/**
 * 話者ごとに、各リージョンを個別の FLAC ファイルとして切り出して zip にまとめる
 */
export async function exportSegmentZip(showSnackbar: SnackbarShow): Promise<void> {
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

        const zip = new JSZip();
        const sortedRegions = regions.value
            .filter((region) => region.endSec > region.startSec)
            .sort((a, b) => a.startSec - b.startSec);

        for (const [index, region] of sortedRegions.entries()) {
            const speaker = speakers.value.find((item) => item.id === region.speakerId);
            if (speaker === undefined) {
                continue;
            }
            const wavBlob = audioBufferToWAVBlob(buffer, region.startSec, region.endSec);
            const flacName = `${String(index + 1).padStart(4, '0')}_${formatTime(region.startSec).replace(':', 'm').replace('.', 's')}.flac`;
            const flacData = await encodeWAVBlobToFLAC(wavBlob, flacName);
            const speakerFolderName = `${String(speaker.order + 1).padStart(2, '0')}_${sanitizeExportFilenameStem(speaker.name, `speaker_${speaker.order + 1}`)}`;
            zip.folder(speakerFolderName)?.file(flacName, flacData);
        }

        const blob = await zip.generateAsync({ type: 'blob' });
        downloadBlob(blob, 'stenciler-segments.zip');
        showSnackbar('success', '話者ごとのセグメント FLAC zip をエクスポートしました。');
    } catch (error) {
        console.error('Failed to export segment FLAC zip:', error);
        showSnackbar('error', 'セグメント FLAC zip のエクスポートに失敗しました。選択範囲と FFmpeg のログを確認してください。');
    } finally {
        isExporting.value = false;
    }
}


/**
 * 話者ごとに全選択区間を 1.5秒の無音で連結した FLAC を zip にまとめる
 */
export async function exportConcatenatedZip(showSnackbar: SnackbarShow): Promise<void> {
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

        const zip = new JSZip();
        for (const speaker of orderedSpeakers.value) {
            const speakerRegions = regions.value
                .filter((region) => region.speakerId === speaker.id && region.endSec > region.startSec)
                .sort((a, b) => a.startSec - b.startSec);
            if (speakerRegions.length === 0) {
                continue;
            }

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
        const blob = await zip.generateAsync({ type: 'blob' });
        downloadBlob(blob, 'stenciler-concatenated.zip');
        showSnackbar('success', '話者ごとの連結 FLAC zip をエクスポートしました。');
    } catch (error) {
        console.error('Failed to export concatenated FLAC zip:', error);
        showSnackbar('error', '連結 FLAC zip のエクスポートに失敗しました。選択範囲と FFmpeg のログを確認してください。');
    } finally {
        isExporting.value = false;
    }
}
