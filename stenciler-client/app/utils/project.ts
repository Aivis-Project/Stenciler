import { DEFAULT_SPEAKERS } from '~/constants';
import {
    audioFile,
    historyRedoStack,
    historyUndoStack,
    isProjectDirty,
    isSaving,
    orderedSpeakers,
    projectFileHandle,
    projectFileName,
    regions,
    speakers,
} from '~/stores/editor';
import Utils from '~/utils';
import { downloadBlob, isPickerAbortError } from '~/utils/picker';
import { createRegionId } from '~/utils/regions';

import type { HistorySnapshot, ProjectFile } from '~/types';
import type { SnackbarShow } from '~/utils/types';


/**
 * 現在のエディタ状態を `ProjectFile` 形式に固める。
 * 保存にも出力にも同じ関数を使う
 */
export function buildProjectFile(): ProjectFile {
    return {
        version: 1,
        audioFileName: audioFile.value?.name ?? '',
        speakers: orderedSpeakers.value.map((speaker, order) => ({
            id: speaker.id,
            name: speaker.name,
            color: speaker.color,
            order,
        })),
        regions: regions.value
            .filter((region) => region.endSec > region.startSec)
            .map((region) => ({
                speakerId: region.speakerId,
                startSec: Number(region.startSec.toFixed(3)),
                endSec: Number(region.endSec.toFixed(3)),
            })),
    };
}


/**
 * JSON ファイルを読み込み、Stenciler プロジェクト形式に変換する。
 * 形式が違う場合はエラーで投げ返す (呼び出し側で catch して通知する)
 */
export async function readProjectFile(file: File): Promise<ProjectFile> {
    const rawProject = JSON.parse(await file.text()) as unknown;

    if (typeof rawProject !== 'object' || rawProject === null) {
        throw new Error('Project root must be an object.');
    }
    if ('version' in rawProject === false || 'speakers' in rawProject === false || 'regions' in rawProject === false) {
        throw new Error('Project file is missing required fields.');
    }
    if (Array.isArray(rawProject.speakers) === false || Array.isArray(rawProject.regions) === false) {
        throw new Error('Project speakers and regions must be arrays.');
    }

    return rawProject as ProjectFile;
}


/**
 * 読み込んだ JSON を `HistorySnapshot` 形式 (speakers + regions) に変換する。
 * 開始ボタン押下後にこれを使って一度に画面へ流し込む
 */
export function createProjectSnapshotFromFile(project: ProjectFile): HistorySnapshot {
    const loadedSpeakers = project.speakers
        .map((speaker) => ({ ...speaker, isSolo: false }))
        .sort((a, b) => a.order - b.order);

    return {
        speakers: loadedSpeakers.length > 0 ? loadedSpeakers : DEFAULT_SPEAKERS.map((speaker) => ({ ...speaker })),
        regions: project.regions
            .filter((region) => region.endSec > region.startSec)
            .map((region) => ({
                id: createRegionId(),
                speakerId: region.speakerId,
                startSec: region.startSec,
                endSec: region.endSec,
            })),
    };
}


/**
 * プロジェクト JSON を「名前を付けて保存」する。
 * File System Access API が無い環境はブラウザのダウンロードで代替する
 *
 * @returns 保存が完了した場合 true。ピッカーキャンセルや失敗時は false
 */
export async function saveProjectAs(showSnackbar: SnackbarShow): Promise<boolean> {
    if (Utils.canUseSaveFilePicker() === false) {
        downloadBlob(
            new Blob([JSON.stringify(buildProjectFile(), null, 2)], { type: 'application/json' }),
            projectFileName.value || 'stenciler-project.json',
        );
        isProjectDirty.value = false;
        showSnackbar('success', 'プロジェクト JSON をダウンロードしました。');
        return true;
    }
    const saveFilePicker = window.showSaveFilePicker;
    if (saveFilePicker === undefined) {
        return false;
    }
    try {
        const handle = await saveFilePicker({
            suggestedName: projectFileName.value || 'stenciler-project.json',
            types: [{ description: 'Stenciler Project', accept: { 'application/json': ['.json'] } }],
        });
        projectFileHandle.value = handle;
        projectFileName.value = (await handle.getFile()).name;
        return await saveProject(showSnackbar);
    } catch (error) {
        if (isPickerAbortError(error) === true) {
            return false;
        }
        console.error('Failed to select project save destination:', error);
        showSnackbar('error', '保存先の選択に失敗しました。もう一度保存を実行してください。');
        return false;
    }
}


/**
 * 既存ハンドルがあれば上書き保存。なければ `saveProjectAs` に流す
 *
 * @returns 保存が完了した場合 true。ピッカーキャンセルや失敗時は false
 */
export async function saveProject(showSnackbar: SnackbarShow): Promise<boolean> {
    isSaving.value = true;
    try {
        const json = JSON.stringify(buildProjectFile(), null, 2);
        const handle = projectFileHandle.value;
        if (handle === null) {
            return await saveProjectAs(showSnackbar);
        }
        try {
            const writable = await handle.createWritable();
            await writable.write(json);
            await writable.close();
            isProjectDirty.value = false;
            showSnackbar('success', 'プロジェクトを保存しました。Ctrl+S でいつでも上書き保存できます。');
            return true;
        } catch (error) {
            // ローカル保存は Axios interceptor の対象外なので、ファイルロックや容量不足はここでユーザーへ返す
            console.error('Failed to write project file:', error);
            showSnackbar('error', 'プロジェクトの保存に失敗しました。ファイルが使用中でないか確認してください。');
            return false;
        }
    } finally {
        isSaving.value = false;
    }
}


/**
 * 読み込んだプロジェクトをエディタ状態に適用する。
 * 履歴は積み直さずに新規開始扱い (空履歴) にする
 */
export function applyProjectSnapshot(snapshot: HistorySnapshot): void {
    speakers.value = snapshot.speakers;
    regions.value = snapshot.regions;
    historyUndoStack.value = [];
    historyRedoStack.value = [];
}
