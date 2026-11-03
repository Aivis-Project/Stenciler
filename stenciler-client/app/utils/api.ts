import { PREPROCESS_SUCCESS_SNACKBAR_TIMEOUT_SEC } from '~/constants';
import { clusterApi as clusterAPI, detectApi as detectAPI, preprocessApi as preprocessAPI } from '~/openapi';
import {
    audioBufferSignal,
    audioEventSegments,
    audioFile,
    audioFileHandle,
    isClustering,
    isPreprocessDialogOpen,
    isPreprocessing,
    playbackOffsetSec,
    playbackStartSec,
    playheadSec,
    preprocessFile,
    regions,
    speakers,
} from '~/stores/editor';
import { decodeAudio } from '~/utils/decode';
import { fileStem } from '~/utils/format';
import { pushHistory } from '~/utils/history';
import { castUploadFile, downloadBlob, isSupportedAudioFile } from '~/utils/picker';
import { stopPlayback } from '~/utils/playback';
import { createRegionId } from '~/utils/regions';

import type {
    AudioEventSegment as APIAudioEventSegment,
    ClusterResponse as APIClusterResponse,
    RegionPayload as APIRegionPayload,
} from '~/openapi';
import type { AudioEventSegment, FileSystemFileHandleLike } from '~/types';
import type { SnackbarShow } from '~/utils/types';


/**
 * 検出 API を叩いて、発話と歌唱・音楽の区間一覧を取得する。
 * 失敗時は呼び出し側で握り潰すために throw する
 */
export async function loadAudioEventSegments(file: File): Promise<AudioEventSegment[]> {
    try {
        const response = await detectAPI({
            body: { audio: castUploadFile(file) },
            throwOnError: true,
        });
        // API payload は Python 側の命名に合わせて snake_case、画面内部は TS の慣例に合わせて lowerCamelCase に変換する
        return response.data.map((segment: APIAudioEventSegment) => ({
            event: segment.event,
            startSec: segment.start_sec,
            endSec: segment.end_sec,
            confidence: segment.confidence,
        }));
    } catch (error) {
        console.error('Detect API call failed:', error);
        throw error;
    }
}


/**
 * エディタ起動の準備処理で `loadEditorAudio` に渡すオプション
 */
export type LoadEditorAudioOptions = {
    /** あらかじめデコード済みの AudioBuffer (二重デコードを避ける) */
    decodedBuffer?: AudioBuffer;
    /** プロジェクト JSON に保存済みの検出結果 (条件を満たすときだけ渡す) */
    cachedAudioEventSegments?: AudioEventSegment[];
};


/**
 * エディタ起動の準備処理: 音声デコード + 音響イベント検出。
 * 両方の成功後にまとめて画面状態へ反映する (失敗時は古い音声がエディタに残らない)
 */
export async function loadEditorAudio(
    file: File,
    handle: FileSystemFileHandleLike | null,
    showSnackbar: SnackbarShow,
    options?: LoadEditorAudioOptions,
): Promise<void> {
    const decodedBuffer = options?.decodedBuffer ?? await decodeAudio(file);
    let detectedSegments: AudioEventSegment[];
    if (options?.cachedAudioEventSegments !== undefined) {
        detectedSegments = options.cachedAudioEventSegments;
        showSnackbar('success', `保存済みの検出結果 (${detectedSegments.length}区間) を読み込みました。`);
    } else {
        detectedSegments = await loadAudioEventSegments(file);
        const speechCount = detectedSegments.filter((segment) => segment.event === 'speech').length;
        const otherCount = detectedSegments.length - speechCount;
        showSnackbar('success', `発話${speechCount}区間、歌唱や音楽${otherCount}区間を検出しました。`);
    }
    // 旧音声の再生が残ったまま波形だけ新しくなると、聞こえる音と編集位置がずれる
    stopPlayback(false);
    audioFile.value = file;
    audioFileHandle.value = handle;
    audioBufferSignal.value = decodedBuffer;
    audioEventSegments.value = detectedSegments;
    playheadSec.value = 0;
    playbackOffsetSec.value = 0;
    playbackStartSec.value = 0;
}


// 自動検出が提案しなかった区間の理由 (API の unassigned_counts のキー) の表示名
const UNASSIGNED_REASON_LABELS: Record<string, string> = {
    low_margin: '話者の票が拮抗',
    below_floor: 'どの話者にも似ていない',
    competitor: '未登録の話者らしい',
    no_anchor: '手がかりなし',
};


/**
 * 手動リージョンをアンカーにして、全話者のリージョンをまとめて自動検出する。
 * - 割当は全話者のアンカーの間の投票で決まるので、話者ごとではなくエディタ全体で 1 回実行する
 * - アンカーとして API に送るのは常に 'manual' リージョンだけ (自動提案自身をアンカーにすると誤りが自己強化されるため)。手動リージョンのある話者にだけ提案が返る
 * - 実行前に、全話者の「自動検出のまま (未編集)」のリージョンを削除してから新しい提案を反映する (判定アルゴリズムを改良して再検出しても、古い提案が残り続けないようにするため)
 * - 削除と追加は1回の履歴 (pushHistory) にまとめ、Undo 一発で元に戻せるようにする
 */
/**
 * 区間から、重なる範囲を取り除いた残りの区間を返す。
 * 取り除いた後に残る、ごく短い (検出器の最小の長さ未満の) 切れ端は提案にしない。重なる範囲が無い区間は、長さにかかわらずそのまま返す。
 * @param startSec 区間の開始秒
 * @param endSec 区間の終了秒
 * @param ranges 取り除く範囲 (開始秒・終了秒)
 * @returns 残りの区間 (開始秒・終了秒) の一覧
 */
function subtractRanges(startSec: number, endSec: number, ranges: (readonly [number, number])[]): [number, number][] {
    const MIN_PIECE_SECONDS = 0.12;
    // 重なる範囲が無い区間は取り除きが起きないので、長さにかかわらずそのまま返す
    if (ranges.every(([rangeStartSec, rangeEndSec]) => rangeEndSec <= startSec || rangeStartSec >= endSec)) {
        return [[startSec, endSec]];
    }
    let pieces: [number, number][] = [[startSec, endSec]];
    for (const [rangeStartSec, rangeEndSec] of ranges) {
        pieces = pieces.flatMap(([pieceStartSec, pieceEndSec]): [number, number][] => {
            if (rangeEndSec <= pieceStartSec || rangeStartSec >= pieceEndSec) {
                return [[pieceStartSec, pieceEndSec]];
            }
            const rest: [number, number][] = [];
            if (rangeStartSec > pieceStartSec) {
                rest.push([pieceStartSec, rangeStartSec]);
            }
            if (rangeEndSec < pieceEndSec) {
                rest.push([rangeEndSec, pieceEndSec]);
            }
            return rest;
        });
    }
    return pieces.filter(([pieceStartSec, pieceEndSec]) => pieceEndSec - pieceStartSec >= MIN_PIECE_SECONDS);
}


export async function runCluster(showSnackbar: SnackbarShow): Promise<void> {
    const file = audioFile.value;
    if (file === null || isClustering.value === true) {
        return;
    }
    // 「その他」トラックは複数の声をまとめた区分で、話者の手本 (アンカー) にならないので、手動範囲の数には数えない
    const kindBySpeakerId = new Map(speakers.value.map((speaker) => [speaker.id, speaker.kind]));
    const manualCountBySpeaker = new Map<string, number>();
    for (const region of regions.value) {
        if (region.origin === 'manual' && kindBySpeakerId.get(region.speakerId) !== 'other') {
            manualCountBySpeaker.set(region.speakerId, (manualCountBySpeaker.get(region.speakerId) ?? 0) + 1);
        }
    }
    if (manualCountBySpeaker.size === 0) {
        showSnackbar('warning', '自動検出には、「その他」以外のいずれかの話者で手動で囲った範囲が少なくとも1つ必要です。');
        return;
    }
    // アンカーが 1 件だけの話者は、その 1 件が典型的な声でないときに割当全体が崩れることがあるため、実行はするが 2 件以上を促す
    const singleAnchorSpeakerNames = speakers.value
        .filter((speaker) => manualCountBySpeaker.get(speaker.id) === 1)
        .map((speaker) => speaker.name);
    if (singleAnchorSpeakerNames.length > 0) {
        showSnackbar('warning', `${singleAnchorSpeakerNames.join('・')}の手動選択範囲が1つだけです。2つ以上囲ってから自動検出すると提案が安定します。`);
    }

    // 要求時点の音声・アンカー(手動リージョン)・検出結果の参照を保持しておく。
    // regions.value と audioEventSegments.value はどの編集操作でも新しい配列に丸ごと差し替える実装になっているため、参照が変わっていれば「処理中に何かが編集された」ことを検出できる
    const requestAudioFile = file;
    const requestRegionsSnapshot = regions.value;
    const requestSegmentsSnapshot = audioEventSegments.value;

    isClustering.value = true;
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
                            // 「その他」トラックの範囲は、サーバーが話者の手本にせず、その範囲の発話を提案しない
                            speaker_kind: kindBySpeakerId.get(region.speakerId) ?? 'normal',
                        })),
                ),
                audio_event_segments: JSON.stringify(audioEventSegments.value.map((segment) => ({
                    event: segment.event,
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
        isClustering.value = false;
    }

    // 処理中に音声を切り替えた (別プロジェクトを開いた)、アンカーを編集した、検出をやり直した、のいずれかが起きていたら、応答は現在の状態と対応しなくなっているため破棄する
    if (
        audioFile.value !== requestAudioFile
        || regions.value !== requestRegionsSnapshot
        || audioEventSegments.value !== requestSegmentsSnapshot
    ) {
        showSnackbar('warning', '自動検出の処理中にプロジェクトの状態が変わったため、今回の提案は破棄しました。');
        return;
    }

    // 全話者の未編集 (自動検出のまま) のリージョンを先に取り除き、以降はこの削除後の一覧 (= 手動リージョンだけ) を基準にする
    const remainingRegions = regions.value.filter((region) => region.origin !== 'auto');
    const removedAutoCount = regions.value.length - remainingRegions.length;

    // 同一話者の手動リージョンと時間交差する部分だけを提案から除く (他話者との交差は正当なオーバーラップ)
    // 提案は手動リージョンをまたいで同じ話者の発話を結合していることがあるので、交差した提案を丸ごと捨てると、手動リージョンの外側の未編集部分まで消える
    const knownSpeakerIds = new Set(speakers.value.map((speaker) => speaker.id));
    const additions = Object.entries(payload.regions_by_speaker)
        .filter(([speakerId]) => knownSpeakerIds.has(speakerId))
        .flatMap(([speakerId, proposedRegions]) => proposedRegions
            .flatMap((region: APIRegionPayload) => subtractRanges(
                region.start_sec,
                region.end_sec,
                remainingRegions
                    .filter((existingRegion) => existingRegion.speakerId === speakerId)
                    .map((existingRegion) => [existingRegion.startSec, existingRegion.endSec] as const),
            ).map(([startSec, endSec]) => ({
                id: createRegionId(),
                speakerId: region.speaker_id,
                startSec,
                endSec,
                // クラスタリング自動検出で追加されるリージョンは常にタグなしから始める (タグ付与は手動)
                tagId: null,
                origin: 'auto' as const,
                trust: region.trust,
            }))));

    // 消える古い提案も新しい提案もない場合だけ、状態を変えずに終える
    if (removedAutoCount === 0 && additions.length === 0) {
        showSnackbar('warning', '追加できる自動検出区間はありませんでした。手動で囲った範囲を増やすと提案が出やすくなります。');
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

    // 話者ごとの件数を添え、旧提案の置き換え件数があれば文言に足す
    const countBySpeaker = speakers.value
        .map((speaker) => ({ name: speaker.name, count: additions.filter((region) => region.speakerId === speaker.id).length }))
        .filter((item) => item.count > 0)
        .map((item) => `${item.name} ${item.count}`)
        .join('・');
    let message = `${additions.length}区間を自動検出結果として追加しました (${countBySpeaker})。`;
    if (removedAutoCount > 0) {
        message += `未編集だった旧提案${removedAutoCount}件を置き換えました。`;
    }
    // 提案しなかった区間は理由ごとに件数を添え、手動で囲うべき箇所が残っていることを伝える
    const unassignedNote = Object.entries(payload.unassigned_counts ?? {})
        .filter(([, count]) => count > 0)
        .map(([reason, count]) => `${UNASSIGNED_REASON_LABELS[reason] ?? reason} ${count}`)
        .join('・');
    if (unassignedNote !== '') {
        message += `提案しなかった区間: ${unassignedNote}。手動で囲うと次回の手がかりになります。`;
    }
    // どの話者とも違う声らしい区間と、話者を決めきれなかった区間は、捨てずに要確認の枠で提案しているので、聞いて確かめるよう件数を添える
    // 手動リージョンと重なって追加しなかった提案は画面に出ないので、API の件数ではなく実際に追加した要確認の区間を数える
    const reviewCounts = payload.review_counts ?? {};
    const hasLowTrustReason = (reviewCounts.unknown_voice ?? 0) > 0 || (reviewCounts.uncertain_speaker ?? 0) > 0;
    const lowTrustCount = hasLowTrustReason === true ? additions.filter((region) => region.trust === 'low').length : 0;
    if (lowTrustCount > 0) {
        message += `話者を決めきれなかった区間や、登録済みのどの話者とも違う声らしい区間の${lowTrustCount}区間は、赤い枠で表示しています。聞いて正しい話者へ移すか、別の人の声なら削除するか新しい話者として囲い直してください。`;
    }
    // 話者を決めきれなかったが前後と同じ話者の文の途中にあった区間は、その話者の発話につないでいることを伝える
    const continuityCount = reviewCounts.continuity ?? 0;
    if (continuityCount > 0) {
        message += `前後と同じ話者の文の途中にあった${continuityCount}区間は、その話者の発話につないでいます。`;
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
