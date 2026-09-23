import { createDefaultSpeakers, DEFAULT_PLAYBACK_RATE } from '~/constants';
import {
    activeKeyRegions,
    audioBufferSignal,
    audioEventSegments,
    audioFile,
    audioFileHandle,
    historyRedoStack,
    historyUndoStack,
    isLoadingProject,
    isProjectDirty,
    isReturnStartDialogOpen,
    loadingProgress,
    playbackOffsetSec,
    playbackRate,
    playbackStartSec,
    playheadSec,
    projectFileHandle,
    projectFileName,
    regions,
    scrollLeft,
    speakers,
    startAudioFile,
    startAudioFileHandle,
    startProjectData,
    startProjectFile,
    startProjectFileHandle,
    startProjectMode,
} from '~/stores/editor';
import Utils from '~/utils';
import { loadEditorAudio } from '~/utils/api';
import { AudioBufferAllocationError, decodeAudio } from '~/utils/decode';
import { isPickerAbortError, isSupportedAudioFile, shouldShowLocalFileError } from '~/utils/picker';
import { stopPlayback } from '~/utils/playback';
import {
    applyProjectEditorSettings,
    applyProjectSnapshot,
    canUseProjectDetectionCache,
    createProjectSnapshotFromFile,
    isProjectDurationMatch,
    normalizeDurationSec,
    readProjectFile,
    resetEditorSettingsToDefaults,
} from '~/utils/project';
import { clearRegionSelection } from '~/utils/selection';

import type { FileSystemFileHandleLike } from '~/types';
import type { SnackbarShow } from '~/utils/types';


/**
 * スタート画面で「この音声で始める」と決めた状態にする。
 * ここではまだデコードしない (開始ボタン押下時にまとめてやる)
 */
export function selectStartAudio(file: File, handle: FileSystemFileHandleLike | null, showSnackbar: SnackbarShow): void {
    if (isSupportedAudioFile(file) === false) {
        showSnackbar('error', 'FLAC / WAV / MP3 の音声ファイルを選択してください。');
        return;
    }
    startAudioFile.value = file;
    startAudioFileHandle.value = handle;
    showSnackbar('success', '編集する音声ファイルを選択しました。');
}


/**
 * スタート画面で既存プロジェクト JSON を選んだ状態にする (検証あり)
 */
export async function selectStartProject(file: File, handle: FileSystemFileHandleLike | null, showSnackbar: SnackbarShow): Promise<void> {
    try {
        const project = await readProjectFile(file);
        startProjectMode.value = 'existing';
        startProjectFile.value = file;
        startProjectFileHandle.value = handle;
        startProjectData.value = project;
        showSnackbar('success', '既存プロジェクトを選択しました。エディタを開始できます。');
    } catch (error) {
        console.error('Failed to parse project file:', error);
        showSnackbar('error', 'プロジェクトファイルの読み込みに失敗しました。ファイル形式を確認してください。');
    }
}


/**
 * スタート画面で「新規プロジェクトで開始」を選択する
 */
export function selectNewProject(showSnackbar: SnackbarShow): void {
    startProjectMode.value = 'new';
    startProjectFile.value = null;
    startProjectFileHandle.value = null;
    startProjectData.value = null;
    showSnackbar('success', 'この音声で新規プロジェクトを作成する設定にしました。');
}


/**
 * File System Access API でスタート画面の音声を選ぶ。
 * 利用できない環境では呼び出し側で <input type=file> にフォールバックする
 */
export async function selectStartAudioWithPicker(showSnackbar: SnackbarShow): Promise<void> {
    if (Utils.canUseOpenFilePicker() === false) {
        return;
    }
    const openFilePicker = window.showOpenFilePicker;
    if (openFilePicker === undefined) {
        return;
    }
    try {
        const [handle] = await openFilePicker({
            multiple: false,
            types: [{ description: 'Audio', accept: { 'audio/*': ['.flac', '.wav', '.mp3'] } }],
        });
        const file = await handle.getFile();
        if (isSupportedAudioFile(file) === false) {
            showSnackbar('error', 'FLAC / WAV / MP3 の音声ファイルを選択してください。');
            return;
        }
        selectStartAudio(file, handle, showSnackbar);
    } catch (error) {
        if (isPickerAbortError(error) === true) {
            return;
        }
        console.error('Failed to open audio file:', error);
        if (shouldShowLocalFileError(error) === true) {
            showSnackbar('error', '音声ファイルの読み込みに失敗しました。ファイル形式を確認してください。');
        }
    }
}


/**
 * File System Access API でスタート画面のプロジェクト JSON を選ぶ
 */
export async function selectStartProjectWithPicker(showSnackbar: SnackbarShow): Promise<void> {
    if (Utils.canUseOpenFilePicker() === false) {
        return;
    }
    const openFilePicker = window.showOpenFilePicker;
    if (openFilePicker === undefined) {
        return;
    }
    try {
        const [handle] = await openFilePicker({
            multiple: false,
            types: [{ description: 'Stenciler Project', accept: { 'application/json': ['.json'] } }],
        });
        const file = await handle.getFile();
        await selectStartProject(file, handle, showSnackbar);
    } catch (error) {
        if (isPickerAbortError(error) === true) {
            return;
        }
        console.error('Failed to parse project file:', error);
        showSnackbar('error', 'プロジェクトファイルの読み込みに失敗しました。ファイル形式を確認してください。');
    }
}


/**
 * 「エディタを開始」: 音声ロード + 音響イベント検出 + プロジェクト反映を atomic に実行する
 */
export async function startEditorSession(showSnackbar: SnackbarShow): Promise<void> {
    const file = startAudioFile.value;
    if (file === null) {
        showSnackbar('warning', '編集する音声ファイルを選択してください。');
        return;
    }
    if (startProjectMode.value === 'none') {
        showSnackbar('warning', '既存プロジェクトを選ぶか、新規プロジェクトとして開始してください。');
        return;
    }

    const project = startProjectData.value;
    if (startProjectMode.value === 'existing' && project === null) {
        showSnackbar('warning', '既存プロジェクトをもう一度選択してください。');
        return;
    }

    isLoadingProject.value = true;
    try {
        // AudioBuffer のデコードやプロジェクト検証が描画を長く占有する前に、開始ボタンの処理中表示を画面へ出す
        await Utils.waitForNextPaint();

        // 既存プロジェクトの中身に問題がある場合は、音声状態を書き換える前にここで止める
        const parsedProject = project !== null ? createProjectSnapshotFromFile(project) : null;

        // デコードの進み具合を整数の割合に丸めて画面へ渡す (細かな更新で開始画面を再描画し続けないため)
        loadingProgress.value = { phase: 'decode', percent: 0 };
        const decodedBuffer = await decodeAudio(file, (ratio) => {
            const percent = ratio === null ? null : Math.floor(ratio * 100);
            if (loadingProgress.value?.percent !== percent) {
                loadingProgress.value = { phase: 'decode', percent };
            }
        });
        const actualDurationSec = normalizeDurationSec(decodedBuffer.duration);

        // 記録済みの音声長と一致しない場合は、別の音声ファイルを選んでいる
        if (startProjectMode.value === 'existing' && project !== null && project.durationSec !== undefined) {
            if (isProjectDurationMatch(project.durationSec, actualDurationSec) === false) {
                showSnackbar(
                    'error',
                    '選択した音声の長さが、プロジェクトファイルに記録された音声と一致しません。対応する音声ファイルを選び直してください。',
                );
                return;
            }
        }

        const cachedAudioEventSegments = project !== null && canUseProjectDetectionCache(project, file.name, actualDurationSec) === true
            ? project.audioEventSegments
            : undefined;

        // 検出はサーバー側で進むため割合は出せない。保存済みの検出結果を使うときは一瞬で終わるので切り替えない
        if (cachedAudioEventSegments === undefined) {
            loadingProgress.value = { phase: 'detect', percent: null };
        }
        await loadEditorAudio(file, startAudioFileHandle.value, showSnackbar, {
            decodedBuffer,
            cachedAudioEventSegments,
        });

        if (parsedProject !== null && project !== null) {
            applyProjectSnapshot(parsedProject);
            applyProjectEditorSettings(project);
            projectFileHandle.value = startProjectFileHandle.value;
            projectFileName.value = startProjectFile.value?.name ?? 'stenciler-project.json';
        } else {
            speakers.value = createDefaultSpeakers();
            regions.value = [];
            historyUndoStack.value = [];
            historyRedoStack.value = [];
            resetEditorSettingsToDefaults();
            projectFileHandle.value = null;
            projectFileName.value = `${file.name.replace(/\.[^.]+$/, '')}.stenciler.json`;
        }
    } catch (error) {
        console.error('Failed to start editor session:', error);
        // 形式の誤りではなくメモリ不足で展開できなかった場合は、選び直しではなく空きメモリの確保を案内する
        if (error instanceof AudioBufferAllocationError) {
            showSnackbar('error', 'この音声を展開するためのメモリを確保できませんでした。ほかのタブやアプリを閉じてから、もう一度開始してください。');
        } else if (shouldShowLocalFileError(error) === true) {
            showSnackbar('error', '音声ファイルの読み込みに失敗しました。前処理済みの FLAC / WAV / MP3 を選択してください。');
        }
        return;
    } finally {
        // 成功・失敗・途中終了のすべてで開始ボタンを再び操作できる状態へ戻す
        isLoadingProject.value = false;
        loadingProgress.value = null;
    }
    clearRegionSelection();
    isProjectDirty.value = false;
    showSnackbar('success', 'エディタを開始しました。プロジェクト保存と音声書き出しは右上のボタンから実行できます。');
}


/**
 * スタート画面の選択を全リセット
 */
export function resetStartSelections(): void {
    startAudioFile.value = null;
    startAudioFileHandle.value = null;
    startProjectMode.value = 'none';
    startProjectFile.value = null;
    startProjectFileHandle.value = null;
    startProjectData.value = null;
}


/**
 * エディタからスタート画面に戻る。
 * 音声・履歴・PTT 状態などを全消去し、選択リセットも実行する
 */
export function returnToStartScreen(): void {
    stopPlayback(false);
    audioFile.value = null;
    audioFileHandle.value = null;
    audioBufferSignal.value = null;
    audioEventSegments.value = [];
    playheadSec.value = 0;
    playbackOffsetSec.value = 0;
    playbackStartSec.value = 0;
    playbackRate.value = DEFAULT_PLAYBACK_RATE;
    scrollLeft.value = 0;
    clearRegionSelection();
    projectFileHandle.value = null;
    projectFileName.value = '';
    speakers.value = createDefaultSpeakers();
    regions.value = [];
    historyUndoStack.value = [];
    historyRedoStack.value = [];
    activeKeyRegions.value = {};
    resetEditorSettingsToDefaults();
    isProjectDirty.value = false;
    isReturnStartDialogOpen.value = false;
    resetStartSelections();
}
