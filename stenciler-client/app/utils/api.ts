import { PREPROCESS_SUCCESS_SNACKBAR_TIMEOUT_SEC } from '~/constants';
import { clusterApi as clusterAPI, preprocessApi as preprocessAPI, vadapi as vadAPI } from '~/openapi';
import {
    audioBufferSignal,
    audioFile,
    audioFileHandle,
    clusteringSpeakerId,
    isLoadingProject,
    isPreprocessDialogOpen,
    isPreprocessing,
    playbackOffsetSec,
    playbackStartSec,
    playheadSec,
    preprocessFile,
    regions,
    vadSegments,
} from '~/stores/editor';
import { fileStem } from '~/utils/format';
import { pushHistory } from '~/utils/history';
import { castUploadFile, downloadBlob, isSupportedAudioFile } from '~/utils/picker';
import { decodeAudio, stopPlayback } from '~/utils/playback';
import { createRegionId } from '~/utils/regions';

import type {
    ClusterResponse as APIClusterResponse,
    RegionPayload as APIRegionPayload,
    VADSegment as APIVADSegment,
} from '~/openapi';
import type { FileSystemFileHandleLike, VADSegment } from '~/types';
import type { SnackbarShow } from '~/utils/types';


/**
 * VAD API を叩いて、発話区間一覧を取得する。
 * 失敗時は呼び出し側で握り潰すために throw する
 */
export async function loadVAD(file: File): Promise<VADSegment[]> {
    try {
        const response = await vadAPI({
            body: { audio: castUploadFile(file) },
            throwOnError: true,
        });
        // API payload は Python 側の命名に合わせて snake_case、画面内部は TS の慣例に合わせて lowerCamelCase に変換する
        return response.data.map((segment: APIVADSegment) => ({
            startSec: segment.start_sec,
            endSec: segment.end_sec,
            confidence: segment.confidence,
        }));
    } catch (error) {
        console.error('VAD API call failed:', error);
        throw error;
    }
}


/**
 * エディタ起動の準備処理で `loadEditorAudio` に渡すオプション
 */
export type LoadEditorAudioOptions = {
    /** あらかじめデコード済みの AudioBuffer (二重デコードを避ける) */
    decodedBuffer?: AudioBuffer;
    /** プロジェクト JSON に保存済みの VAD 結果 (条件を満たすときだけ渡す) */
    cachedVadSegments?: VADSegment[];
};


/**
 * エディタ起動の準備処理: 音声デコード + VAD 実行。
 * 両方の成功後にまとめて画面状態へ反映する (失敗時は古い音声がエディタに残らない)
 */
export async function loadEditorAudio(
    file: File,
    handle: FileSystemFileHandleLike | null,
    showSnackbar: SnackbarShow,
    options?: LoadEditorAudioOptions,
): Promise<void> {
    isLoadingProject.value = true;
    try {
        const decodedBuffer = options?.decodedBuffer ?? await decodeAudio(file);
        let detectedVADSegments: VADSegment[];
        if (options?.cachedVadSegments !== undefined) {
            detectedVADSegments = options.cachedVadSegments;
            showSnackbar('success', `保存済みの VAD 結果 (${detectedVADSegments.length}区間) を読み込みました。`);
        } else {
            detectedVADSegments = await loadVAD(file);
            showSnackbar('success', `FireRedVAD で${detectedVADSegments.length}区間を検出しました。`);
        }
        // 旧音声の再生が残ったまま波形だけ新しくなると、聞こえる音と編集位置がずれる
        stopPlayback(false);
        audioFile.value = file;
        audioFileHandle.value = handle;
        audioBufferSignal.value = decodedBuffer;
        vadSegments.value = detectedVADSegments;
        playheadSec.value = 0;
        playbackOffsetSec.value = 0;
        playbackStartSec.value = 0;
    } finally {
        isLoadingProject.value = false;
    }
}


/**
 * 与えられた話者に対してクラスタリング自動検出を実行する。
 * - 最低1つの手動アンカーが必要
 * - 重複を除いた追加分のみを regions に push する
 */
export async function runClusterForSpeaker(speakerId: string, showSnackbar: SnackbarShow): Promise<void> {
    const file = audioFile.value;
    if (file === null) {
        return;
    }
    const anchorCount = regions.value.filter((region) => region.speakerId === speakerId).length;
    if (anchorCount === 0) {
        showSnackbar('warning', '自動検出には、この話者の手動選択範囲が少なくとも1つ必要です。');
        return;
    }

    clusteringSpeakerId.value = speakerId;
    let payload: APIClusterResponse;
    try {
        const response = await clusterAPI({
            body: {
                audio: castUploadFile(file),
                regions: JSON.stringify(regions.value.map((region) => ({
                    speaker_id: region.speakerId,
                    start_sec: region.startSec,
                    end_sec: region.endSec,
                }))),
                vad_segments: JSON.stringify(vadSegments.value.map((segment) => ({
                    start_sec: segment.startSec,
                    end_sec: segment.endSec,
                    confidence: segment.confidence,
                }))),
            },
            throwOnError: true,
        });
        payload = response.data;
    } catch (error) {
        console.error('Cluster API call failed:', error);
        return;
    } finally {
        clusteringSpeakerId.value = null;
    }

    const proposedRegions = payload.regions_by_speaker[speakerId] ?? [];
    if (proposedRegions.length === 0) {
        showSnackbar('warning', 'この話者に追加できる自動検出区間はありませんでした。');
        return;
    }

    const existingSpeakerRegions = regions.value.filter((region) => region.speakerId === speakerId);
    const additions = proposedRegions
        .filter((region) => existingSpeakerRegions.some((existingRegion) => (
            existingRegion.startSec < region.end_sec && existingRegion.endSec > region.start_sec
        )) === false)
        .map((region: APIRegionPayload) => ({
            id: createRegionId(),
            speakerId: region.speaker_id,
            startSec: region.start_sec,
            endSec: region.end_sec,
            // クラスタリング自動検出で追加されるリージョンは常にタグなしから始める (タグ付与は手動)
            tagId: null,
        }));
    if (additions.length === 0) {
        showSnackbar('warning', '既存の選択範囲と重ならない自動検出区間はありませんでした。');
        return;
    }

    pushHistory();
    // 手動で調整したアンカーは消さず、自動検出で見つかった未選択区間だけを追加する
    regions.value = [
        ...regions.value,
        ...additions,
    ].sort((a, b) => a.startSec - b.startSec);
    showSnackbar('success', `${additions.length}区間を自動検出結果として追加しました。`);
}


/**
 * 前処理 API を叩いて、前処理済み FLAC をブラウザにダウンロードさせる。
 * 成功時は前処理ダイアログを自動で閉じ、選択ファイルもリセットする (次回開いたときに空の状態から始める)
 */
export async function runPreprocess(showSnackbar: SnackbarShow): Promise<void> {
    if (isPreprocessing.value === true) {
        return;
    }
    const file = preprocessFile.value;
    if (file === null) {
        showSnackbar('warning', '前処理する音声ファイルを選択してください。');
        return;
    }
    if (isSupportedAudioFile(file) === false) {
        showSnackbar('error', 'FLAC / WAV / MP3 の音声ファイルを選択してください。');
        return;
    }

    isPreprocessing.value = true;
    try {
        const response = await preprocessAPI({
            body: { audio: castUploadFile(file) },
            responseType: 'blob',
            throwOnError: true,
        });
        downloadBlob(response.data, `${fileStem(file.name)}_preprocessed.flac`);
        showSnackbar(
            'success',
            '前処理済み FLAC をダウンロードしました。この音声をエディタで開いて作業してください。',
            PREPROCESS_SUCCESS_SNACKBAR_TIMEOUT_SEC,
        );
        // 成功時は選択ファイルをリセットし、ダイアログも閉じる (Snackbar 自体は別系統なので残る)
        preprocessFile.value = null;
        isPreprocessDialogOpen.value = false;
    } catch (error) {
        console.error('Preprocess API call failed:', error);
    } finally {
        isPreprocessing.value = false;
    }
}
