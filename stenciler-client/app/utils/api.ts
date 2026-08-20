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
 * - 最低1つの手動アンカーが必要 (自動提案自身をアンカーにすると誤りが自己強化されるため、アンカーとして API に送るのは常に 'manual' リージョンだけに絞る)
 * - 実行前に、対象話者の「自動検出のまま (未編集)」のリージョンを削除してから新しい提案を反映する (判定アルゴリズムを改良して再検出しても、古い提案が残り続けないようにするため)
 * - 削除と追加は1回の履歴 (pushHistory) にまとめ、Undo 一発で元に戻せるようにする
 */
export async function runClusterForSpeaker(speakerId: string, showSnackbar: SnackbarShow): Promise<void> {
    const file = audioFile.value;
    if (file === null) {
        return;
    }
    const manualAnchorCount = regions.value.filter((region) => (
        region.speakerId === speakerId && region.origin === 'manual'
    )).length;
    if (manualAnchorCount === 0) {
        showSnackbar('warning', '自動検出には、この話者の手動選択範囲が少なくとも1つ必要です。');
        return;
    }

    // 要求時点の音声・アンカー(手動リージョン)・VAD の参照を保持しておく。
    // regions.value と vadSegments.value はどの編集操作でも新しい配列に丸ごと差し替える実装になっているため、参照が変わっていれば「処理中に何かが編集された」ことを検出できる
    const requestAudioFile = file;
    const requestRegionsSnapshot = regions.value;
    const requestVadSegmentsSnapshot = vadSegments.value;

    clusteringSpeakerId.value = speakerId;
    let payload: APIClusterResponse;
    try {
        const response = await clusterAPI({
            body: {
                audio: castUploadFile(file),
                regions: JSON.stringify(
                    regions.value
                        .filter((region) => region.origin === 'manual')
                        .map((region) => ({
                            speaker_id: region.speakerId,
                            start_sec: region.startSec,
                            end_sec: region.endSec,
                        })),
                ),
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

    // 処理中に音声を切り替えた (別プロジェクトを開いた)、アンカーを編集した、VAD が再実行された、のいずれかが起きていたら、応答は現在の状態と対応しなくなっているため破棄する
    if (
        audioFile.value !== requestAudioFile
        || regions.value !== requestRegionsSnapshot
        || vadSegments.value !== requestVadSegmentsSnapshot
    ) {
        showSnackbar('warning', '自動検出の処理中にプロジェクトの状態が変わったため、今回の提案は破棄しました。');
        return;
    }

    const proposedRegions = payload.regions_by_speaker[speakerId] ?? [];

    // 対象話者の未編集 (自動検出のまま) のリージョンを先に取り除き、以降はこの削除後の一覧を基準にする
    const remainingRegions = regions.value.filter((region) => (
        region.speakerId !== speakerId || region.origin !== 'auto'
    ));
    const removedAutoCount = regions.value.length - remainingRegions.length;
    const existingManualRegions = remainingRegions.filter((region) => region.speakerId === speakerId);

    // 同一話者の手動リージョンと時間交差する提案だけを除外する (他話者との交差は正当なオーバーラップ)
    const additions = proposedRegions
        .filter((region) => existingManualRegions.some((existingRegion) => (
            existingRegion.startSec < region.end_sec && existingRegion.endSec > region.start_sec
        )) === false)
        .map((region: APIRegionPayload) => ({
            id: createRegionId(),
            speakerId: region.speaker_id,
            startSec: region.start_sec,
            endSec: region.end_sec,
            // クラスタリング自動検出で追加されるリージョンは常にタグなしから始める (タグ付与は手動)
            tagId: null,
            origin: 'auto' as const,
            trust: region.trust,
        }));

    // 消える古い提案も新しい提案もない場合だけ、状態を変えずに終える
    if (removedAutoCount === 0 && additions.length === 0) {
        showSnackbar('warning', 'この話者に追加できる自動検出区間はありませんでした。');
        return;
    }

    pushHistory();
    regions.value = [
        ...remainingRegions,
        ...additions,
    ].sort((a, b) => a.startSec - b.startSec);

    if (additions.length === 0) {
        showSnackbar('warning', `新しい自動検出区間はありませんでしたが、未編集の旧提案${removedAutoCount}件を削除しました。`);
        return;
    }

    // 旧提案の置き換え件数があれば文言に足す
    let message = `${additions.length}区間を自動検出結果として追加しました。`;
    if (removedAutoCount > 0) {
        message += `(未編集だった旧提案${removedAutoCount}件を置き換えました)`;
    }
    showSnackbar('success', message);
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
