import {
    AUDIO_EVENT_DETECTION_VERSION,
    createDefaultSpeakers,
    DEFAULT_IS_SNAP_ENABLED,
    DEFAULT_PIXELS_PER_SECOND,
    DEFAULT_PLAYBACK_RATE,
    DEFAULT_TRACK_HEIGHT,
    MAX_PIXELS_PER_SECOND,
    MAX_PLAYBACK_RATE,
    MAX_TRACK_HEIGHT,
    MIN_PIXELS_PER_SECOND,
    MIN_PLAYBACK_RATE,
    MIN_TRACK_HEIGHT,
} from '~/constants';
import {
    audioBufferSignal,
    audioFile,
    historyRedoStack,
    historyUndoStack,
    isProjectDirty,
    isSaving,
    isSnapEnabled,
    orderedSpeakers,
    pixelsPerSecond,
    playbackRate,
    projectFileHandle,
    projectFileName,
    regions,
    speakers,
    trackHeight,
    audioEventSegments,
} from '~/stores/editor';
import Utils from '~/utils';
import { downloadBlob, isPickerAbortError } from '~/utils/picker';
import { createRegionId } from '~/utils/regions';

import type { AudioEventSegment, AudioEventType, HistorySnapshot, ProjectEditorSettings, ProjectFile, SpeakerTag } from '~/types';
import type { SnackbarShow } from '~/utils/types';


/**
 * プロジェクト JSON に書き出す秒数表記へ丸める。
 * 浮動小数点の誤差で読み込み時の照合が外れないよう、regions と同じ 3 桁精度に揃える
 * @param durationSec 音声長 (秒)
 * @returns 小数第 3 位まで丸めた秒数
 */
export function normalizeDurationSec(durationSec: number): number {
    return Number(durationSec.toFixed(3));
}


/**
 * プロジェクトに記録された音声長と、実際にデコードした音声長が一致するか判定する
 * @param recordedDurationSec プロジェクト JSON の durationSec
 * @param actualDurationSec デコード後 AudioBuffer の duration
 * @returns 丸め後の値が一致すれば true
 */
export function isProjectDurationMatch(recordedDurationSec: number, actualDurationSec: number): boolean {
    return normalizeDurationSec(recordedDurationSec) === normalizeDurationSec(actualDurationSec);
}


/**
 * プロジェクト JSON に保存済みの検出結果をそのまま使えるか判定する。
 * 音声ファイル名・音声長・音響イベント配列・検出規則の版の 4 点が揃っていない場合は検出を再実行する
 * (歌唱や音楽の種別を持たない旧形式の保存結果も、種別の検証で弾かれて再実行される)
 * @param project 読み込んだプロジェクト JSON
 * @param audioFileName スタート画面で選んだ音声ファイル名
 * @param actualDurationSec デコード後の音声長 (秒)
 * @returns キャッシュ利用可能なら true
 */
export function canUseProjectDetectionCache(project: ProjectFile, audioFileName: string, actualDurationSec: number): boolean {
    if (project.audioEventSegments === undefined || Array.isArray(project.audioEventSegments) === false) {
        return false;
    }
    if (project.durationSec === undefined) {
        return false;
    }
    // 検出規則が変わった後に保存前の結果を使い続けると、規則の変更が既存プロジェクトへ反映されない
    if (project.detectionVersion !== AUDIO_EVENT_DETECTION_VERSION) {
        return false;
    }
    if (project.audioFileName !== audioFileName) {
        return false;
    }
    return isProjectDurationMatch(project.durationSec, actualDurationSec) === true;
}


/**
 * 数値を min/max の範囲内に収める
 * @param value 対象値
 * @param min 下限
 * @param max 上限
 * @returns クランプ後の値
 */
function clampNumber(value: number, min: number, max: number): number {
    return Math.min(max, Math.max(min, value));
}


/**
 * 音響イベント区間 1 件の形を検証する。
 * 種別を持たない旧形式の保存結果はここで弾き、検出をやり直させる
 * @param raw パース済み JSON の 1 要素
 * @returns 妥当な AudioEventSegment なら true
 */
function isValidAudioEventSegment(raw: unknown): raw is AudioEventSegment {
    if (typeof raw !== 'object' || raw === null) {
        return false;
    }
    const segment = raw as Record<string, unknown>;
    const eventTypes: AudioEventType[] = ['speech', 'singing', 'music'];
    return eventTypes.includes(segment.event as AudioEventType)
        && typeof segment.startSec === 'number'
        && typeof segment.endSec === 'number'
        && typeof segment.confidence === 'number'
        && segment.startSec >= 0
        && segment.endSec >= segment.startSec
        && segment.confidence >= 0
        && segment.confidence <= 1;
}


/**
 * editorSettings の形を検証する
 * @param raw パース済み JSON の editorSettings
 * @returns 妥当な ProjectEditorSettings なら true
 */
function isValidEditorSettings(raw: unknown): raw is ProjectEditorSettings {
    if (typeof raw !== 'object' || raw === null) {
        return false;
    }
    const settings = raw as Record<string, unknown>;
    return typeof settings.pixelsPerSecond === 'number'
        && typeof settings.trackHeight === 'number'
        && typeof settings.playbackRate === 'number'
        && typeof settings.isSnapEnabled === 'boolean';
}


/**
 * 話者タグ 1 件分の形を検証する。
 * `id` と `name` が文字列であることだけを確認する (rename に耐える設計なので構造は最小)
 *
 * @param raw パース済み JSON のタグオブジェクト
 * @returns 妥当な SpeakerTag なら true
 */
function isValidSpeakerTag(raw: unknown): raw is SpeakerTag {
    if (typeof raw !== 'object' || raw === null) {
        return false;
    }
    const tag = raw as Record<string, unknown>;
    return typeof tag.id === 'string'
        && tag.id.length > 0
        && typeof tag.name === 'string';
}


/**
 * プロジェクト JSON の任意フィールドを検証する (旧形式は必須以外を省略可)
 * @param rawProject パース直後のオブジェクト
 */
function validateOptionalProjectFields(rawProject: Record<string, unknown>): void {
    if ('durationSec' in rawProject && rawProject.durationSec !== undefined) {
        if (typeof rawProject.durationSec !== 'number' || rawProject.durationSec < 0) {
            throw new Error('Project durationSec must be a non-negative number.');
        }
    }
    if ('audioEventSegments' in rawProject && rawProject.audioEventSegments !== undefined) {
        if (Array.isArray(rawProject.audioEventSegments) === false) {
            throw new Error('Project audioEventSegments must be an array.');
        }
        for (const segment of rawProject.audioEventSegments) {
            if (isValidAudioEventSegment(segment) === false) {
                throw new Error('Project audioEventSegments contains an invalid segment.');
            }
        }
    }
    if ('detectionVersion' in rawProject && rawProject.detectionVersion !== undefined) {
        if (typeof rawProject.detectionVersion !== 'number') {
            throw new Error('Project detectionVersion must be a number.');
        }
    }
    if ('editorSettings' in rawProject && rawProject.editorSettings !== undefined) {
        if (isValidEditorSettings(rawProject.editorSettings) === false) {
            throw new Error('Project editorSettings is invalid.');
        }
    }
}


/**
 * エディタ UI 設定を既定値へ戻す。
 * 新規プロジェクト開始時とスタート画面へ戻るときに使う
 */
export function resetEditorSettingsToDefaults(): void {
    pixelsPerSecond.value = DEFAULT_PIXELS_PER_SECOND;
    trackHeight.value = DEFAULT_TRACK_HEIGHT;
    playbackRate.value = DEFAULT_PLAYBACK_RATE;
    isSnapEnabled.value = DEFAULT_IS_SNAP_ENABLED;
}


/**
 * プロジェクト JSON に保存された UI 設定を signal へ反映する。
 * 欠落している旧形式 JSON は既定値のままにする
 * @param project 読み込んだプロジェクト JSON
 */
export function applyProjectEditorSettings(project: ProjectFile): void {
    const settings = project.editorSettings;
    if (settings === undefined) {
        resetEditorSettingsToDefaults();
        return;
    }
    pixelsPerSecond.value = clampNumber(settings.pixelsPerSecond, MIN_PIXELS_PER_SECOND, MAX_PIXELS_PER_SECOND);
    trackHeight.value = clampNumber(settings.trackHeight, MIN_TRACK_HEIGHT, MAX_TRACK_HEIGHT);
    playbackRate.value = clampNumber(settings.playbackRate, MIN_PLAYBACK_RATE, MAX_PLAYBACK_RATE);
    isSnapEnabled.value = settings.isSnapEnabled;
}


/**
 * プロジェクト JSON へ保存する UI 設定を現在の signal から組み立てる
 * @returns editorSettings オブジェクト
 */
function buildProjectEditorSettings(): ProjectEditorSettings {
    return {
        pixelsPerSecond: pixelsPerSecond.value,
        trackHeight: trackHeight.value,
        playbackRate: playbackRate.value,
        isSnapEnabled: isSnapEnabled.value,
    };
}


/**
 * プロジェクト JSON へ保存する検出結果を現在の signal から組み立てる
 * @returns 音響イベント区間配列
 */
function buildProjectAudioEventSegments(): AudioEventSegment[] {
    return audioEventSegments.value.map((segment) => ({
        event: segment.event,
        startSec: Number(segment.startSec.toFixed(3)),
        endSec: Number(segment.endSec.toFixed(3)),
        confidence: Number(segment.confidence.toFixed(4)),
    }));
}


/**
 * プロジェクトに未保存の変更があることを記録する。
 * UI 設定 (ズーム・速度・スナップ) の変更でも保存対象になる
 */
export function markProjectDirty(): void {
    isProjectDirty.value = true;
}


/**
 * 現在のエディタ状態を `ProjectFile` 形式に固める。
 * 保存にも出力にも同じ関数を使う
 */
export function buildProjectFile(): ProjectFile {
    return {
        version: 1,
        audioFileName: audioFile.value?.name ?? '',
        durationSec: normalizeDurationSec(audioBufferSignal.value?.duration ?? 0),
        speakers: orderedSpeakers.value.map((speaker, order) => ({
            id: speaker.id,
            name: speaker.name,
            color: speaker.color,
            order,
            // 種別 (通常 / その他・ガヤ) も永続化し、書き出し分類や後続のデータ処理で機械可読にする
            kind: speaker.kind,
            // タグ定義 (id, name の最小ペア) は話者と一緒に永続化する
            tags: speaker.tags.map((tag) => ({ id: tag.id, name: tag.name })),
        })),
        regions: regions.value
            .filter((region) => region.endSec > region.startSec)
            .map((region) => ({
                speakerId: region.speakerId,
                startSec: Number(region.startSec.toFixed(3)),
                endSec: Number(region.endSec.toFixed(3)),
                // タグなしリージョンは tagId: null として保存し、復元時の判定をシンプルに保つ
                tagId: region.tagId,
                // 出自 (手動 / 自動検出のまま) も永続化し、再度プロジェクトを開いても未検収の自動提案を見分けられるようにする
                origin: region.origin,
                // trust は自動検出の分割照合でのみ付与される値なので、無ければ書き出さない
                ...(region.trust !== undefined ? { trust: region.trust } : {}),
            })),
        audioEventSegments: buildProjectAudioEventSegments(),
        detectionVersion: AUDIO_EVENT_DETECTION_VERSION,
        editorSettings: buildProjectEditorSettings(),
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

    validateOptionalProjectFields(rawProject as Record<string, unknown>);
    return rawProject as ProjectFile;
}


/**
 * 読み込んだ JSON を `HistorySnapshot` 形式 (speakers + regions) に変換する。
 * 開始ボタン押下後にこれを使って一度に画面へ流し込む
 *
 * 後方互換: 旧形式の JSON は `tags` / `tagId` を持たないので、欠落時は空配列・null として補う。
 * これによりタグ機能を導入する前のプロジェクトファイルもそのまま読み込める
 */
export function createProjectSnapshotFromFile(project: ProjectFile): HistorySnapshot {
    const loadedSpeakers = project.speakers
        .map((speaker) => {
            // tags が無い (旧形式) もしくは形が違うものは安全側で空配列にフォールバック
            const rawTags = Array.isArray(speaker.tags) ? speaker.tags : [];
            const validatedTags: SpeakerTag[] = rawTags
                .filter(isValidSpeakerTag)
                .map((tag) => ({ id: tag.id, name: tag.name }));
            return {
                id: speaker.id,
                name: speaker.name,
                color: speaker.color,
                order: speaker.order,
                isSolo: false,
                // 種別導入前の旧形式 JSON や不正値は normal (通常の話者) として読む
                kind: speaker.kind === 'other' ? 'other' as const : 'normal' as const,
                tags: validatedTags,
            };
        })
        .sort((a, b) => a.order - b.order);

    const fallbackSpeakers = loadedSpeakers.length > 0 ? loadedSpeakers : createDefaultSpeakers();
    // 話者ごとの有効タグ ID 集合を引いておき、リージョン側の tagId が孤児参照になっていないか検証する
    // (タグが削除された後にプロジェクトを開いた場合や、外部編集で不整合になった JSON を救済する)
    const validTagIdsBySpeaker = new Map(
        fallbackSpeakers.map((speaker) => [speaker.id, new Set(speaker.tags.map((tag) => tag.id))]),
    );

    return {
        speakers: fallbackSpeakers,
        regions: project.regions
            .filter((region) => region.endSec > region.startSec)
            .map((region) => {
                // 旧形式は tagId フィールド自体が無いので null として扱う。
                // 空文字列も無効値として null に正規化する (isValidSpeakerTag の `id.length > 0` と整合)
                const rawTagId = typeof region.tagId === 'string' && region.tagId.length > 0
                    ? region.tagId
                    : null;
                // 親話者の有効タグに含まれない孤児 tagId は null に降格して、UI と永続化の両方でゴミを残さない
                const validTags = validTagIdsBySpeaker.get(region.speakerId);
                const resolvedTagId = rawTagId !== null && validTags?.has(rawTagId) === true
                    ? rawTagId
                    : null;
                return {
                    id: createRegionId(),
                    speakerId: region.speakerId,
                    startSec: region.startSec,
                    endSec: region.endSec,
                    tagId: resolvedTagId,
                    // 出自管理導入前の旧形式 JSON や不正値は、人間が確認済みの 'manual' として安全側に読む
                    origin: region.origin === 'auto' ? 'auto' as const : 'manual' as const,
                    // trust は 'high' | 'mid' | 'low' 以外の値なら無視し、undefined (手動相当) に落とす
                    trust: region.trust === 'high' || region.trust === 'mid' || region.trust === 'low'
                        ? region.trust
                        : undefined,
                };
            }),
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
