import {
    Button,
    Modal,
    ModalBody,
    ModalContent,
    ModalFooter,
    ModalHeader,
    Slider,
    Switch,
    Tooltip,
} from '@heroui/react';
import { Icon } from '@iconify-icon/react';
import { computed, signal } from '@preact/signals-react';
import { isAxiosError } from 'axios';
import JSZip from 'jszip';
import { useEffect, useRef } from 'react';

import SpeakerDefinitionDialog from '~/components/SpeakerDefinitionDialog';
import { useSnackbar } from '~/contexts/snackbar';
import { clusterApi as clusterAPI, preprocessApi as preprocessAPI, vadapi as vadAPI } from '~/openapi';
import Utils from '~/utils';

import type { FFmpeg } from '@ffmpeg/ffmpeg';
import type {
    ClusterResponse as APIClusterResponse,
    RegionPayload as APIRegionPayload,
    VADSegment as APIVADSegment,
} from '~/openapi';


type Speaker = {
    id: string;
    name: string;
    color: string;
    order: number;
    isSolo: boolean;
};

type Region = {
    id: string;
    speakerId: string;
    startSec: number;
    endSec: number;
};

type VADSegment = {
    startSec: number;
    endSec: number;
    confidence: number;
};

type ProjectFile = {
    version: 1;
    audioFileName: string;
    speakers: Array<Pick<Speaker, 'id' | 'name' | 'color' | 'order'>>;
    regions: Array<Pick<Region, 'speakerId' | 'startSec' | 'endSec'>>;
};

type HistorySnapshot = {
    speakers: Speaker[];
    regions: Region[];
};

type ActiveKeyRegion = {
    speakerId: string;
    regionId: string;
    startSec: number;
};

type FileSystemFileHandleLike = {
    getFile: () => Promise<File>;
    createWritable: () => Promise<{
        write: (data: Blob | string) => Promise<void>;
        close: () => Promise<void>;
    }>;
};

type FileSystemWritableFileStreamLike = Awaited<ReturnType<FileSystemFileHandleLike['createWritable']>>;
type SnackbarShow = ReturnType<typeof useSnackbar>['show'];
type StartProjectMode = 'none' | 'new' | 'existing';

declare global {
    interface Window {
        chrome?: unknown;
        showOpenFilePicker?: (options?: unknown) => Promise<FileSystemFileHandleLike[]>;
        showSaveFilePicker?: (options?: unknown) => Promise<FileSystemFileHandleLike>;
    }
}

const DEFAULT_SPEAKERS: Speaker[] = [
    { id: 'speaker1', name: '話者A', color: '#41A2EC', order: 0, isSolo: false },
    { id: 'speaker2', name: '話者B', color: '#F5A623', order: 1, isSolo: false },
    { id: 'speaker3', name: '話者C', color: '#FBEEEA', order: 2, isSolo: false },
];

const SPEAKER_COLOR_PRESETS = ['#41A2EC', '#F5A623', '#FBEEEA', '#48C78E', '#F14668', '#B47CFF'];
const TRACK_HEADER_WIDTH = 188;
const DEFAULT_TRACK_HEIGHT = 118;
const MIN_TRACK_HEIGHT = 84;
const MAX_TRACK_HEIGHT = 180;
const TOOLBAR_HEIGHT = 82;
const MIN_PIXELS_PER_SECOND = 12;
const MAX_PIXELS_PER_SECOND = 360;

let ffmpegInstance: FFmpeg | null = null;
let ffmpegLoadPromise: Promise<void> | null = null;
const isFFmpegLoaded = signal(false);
const isFFmpegLoading = signal(false);
const isChromiumSupported = signal(true);
const isStartDropActive = signal(false);
const isPreprocessDropActive = signal(false);
const isPreprocessDialogOpen = signal(false);
const isSpeakerDialogOpen = signal(false);
const isExportDialogOpen = signal(false);
const isReturnStartDialogOpen = signal(false);
const isExporting = signal(false);
const isPreprocessing = signal(false);
const isLoadingProject = signal(false);
const isSaving = signal(false);
const isProjectDirty = signal(false);
const isPlaying = signal(false);
const isPaused = signal(false);
const isSnapEnabled = signal(true);
const isSkipUnselectedEnabled = signal(false);
const audioFile = signal<File | null>(null);
const audioFileHandle = signal<FileSystemFileHandleLike | null>(null);
const projectFileHandle = signal<FileSystemFileHandleLike | null>(null);
const projectFileName = signal('');
const startAudioFile = signal<File | null>(null);
const startAudioFileHandle = signal<FileSystemFileHandleLike | null>(null);
const startProjectMode = signal<StartProjectMode>('none');
const startProjectFile = signal<File | null>(null);
const startProjectFileHandle = signal<FileSystemFileHandleLike | null>(null);
const startProjectData = signal<ProjectFile | null>(null);
const audioBufferSignal = signal<AudioBuffer | null>(null);
const audioContextSignal = signal<AudioContext | null>(null);
const audioSourceSignal = signal<AudioBufferSourceNode | null>(null);
const audioGainSignal = signal<GainNode | null>(null);
const playbackStartedAt = signal(0);
const playbackOffsetSec = signal(0);
const playheadSec = signal(0);
const scrollLeft = signal(0);
const viewportWidth = signal(1024);
const trackHeight = signal(DEFAULT_TRACK_HEIGHT);
const pixelsPerSecond = signal(48);
const speakers = signal<Speaker[]>(DEFAULT_SPEAKERS);
const regions = signal<Region[]>([]);
const vadSegments = signal<VADSegment[]>([]);
const selectedRegionId = signal<string | null>(null);
const historyUndoStack = signal<HistorySnapshot[]>([]);
const historyRedoStack = signal<HistorySnapshot[]>([]);
const activeKeyRegions = signal<Record<string, ActiveKeyRegion>>({});
const editingSpeakers = signal<Speaker[]>(DEFAULT_SPEAKERS);
const preprocessFile = signal<File | null>(null);

const orderedSpeakers = computed(() => [...speakers.value].sort((a, b) => a.order - b.order));
const durationSec = computed(() => audioBufferSignal.value?.duration ?? 0);
const timelineWidth = computed(() => Math.max(viewportWidth.value, durationSec.value * pixelsPerSecond.value));
const timelineCanvasWidth = computed(() => Math.max(320, viewportWidth.value - TRACK_HEADER_WIDTH));
const isEditorReady = computed(() => audioBufferSignal.value !== null && audioFile.value !== null);
const canStartEditor = computed(() => (
    startAudioFile.value !== null && (startProjectMode.value === 'new' || startProjectData.value !== null)
));
const soloSpeakerIds = computed(() => new Set(speakers.value.filter((speaker) => speaker.isSolo).map((speaker) => speaker.id)));
const activeMaskRegions = computed(() => {
    const soloIds = soloSpeakerIds.value;
    if (soloIds.size === 0) {
        return [];
    }
    const sortedMasks = regions.value
        .filter((region) => soloIds.has(region.speakerId))
        .map((region) => ({ startSec: region.startSec, endSec: region.endSec }))
        .sort((a, b) => a.startSec - b.startSec);

    // Web Audio のゲイン自動化は時刻順の点列なので、重なったソロ区間を先に結合してミュート点の衝突をなくす
    return sortedMasks.reduce<Array<{ startSec: number; endSec: number }>>((mergedMasks, region) => {
        const previousRegion = mergedMasks.at(-1);
        if (previousRegion !== undefined && region.startSec <= previousRegion.endSec) {
            previousRegion.endSec = Math.max(previousRegion.endSec, region.endSec);
            return mergedMasks;
        }
        mergedMasks.push({ ...region });
        return mergedMasks;
    }, []);
});

function createRegionId(): string {
    return `region-${Utils.createUUID()}`;
}

function formatTime(seconds: number): string {
    const totalMilliseconds = Math.max(0, Math.round(seconds * 1000));
    const minutes = Math.floor(totalMilliseconds / 60000);
    const restMilliseconds = totalMilliseconds - minutes * 60000;
    const secs = Math.floor(restMilliseconds / 1000);
    const millis = restMilliseconds - secs * 1000;
    return `${minutes}:${String(secs).padStart(2, '0')}.${String(millis).padStart(3, '0')}`;
}

function snapshot(): HistorySnapshot {
    return {
        speakers: speakers.value.map((speaker) => ({ ...speaker })),
        regions: regions.value.map((region) => ({ ...region })),
    };
}

function restoreSnapshot(snapshot: HistorySnapshot): void {
    speakers.value = snapshot.speakers.map((speaker) => ({ ...speaker }));
    regions.value = snapshot.regions.map((region) => ({ ...region }));
    selectedRegionId.value = null;
}

function pushHistory(): void {
    // 編集操作の直前状態を積むことで、undo は「いま行った操作だけ」を戻す
    historyUndoStack.value = [...historyUndoStack.value.slice(-80), snapshot()];
    historyRedoStack.value = [];
    isProjectDirty.value = true;
}

function undo(): void {
    const previous = historyUndoStack.value.at(-1);
    if (previous === undefined) {
        return;
    }
    historyUndoStack.value = historyUndoStack.value.slice(0, -1);
    historyRedoStack.value = [...historyRedoStack.value, snapshot()];
    restoreSnapshot(previous);
    isProjectDirty.value = true;
}

function redo(): void {
    const next = historyRedoStack.value.at(-1);
    if (next === undefined) {
        return;
    }
    historyRedoStack.value = historyRedoStack.value.slice(0, -1);
    historyUndoStack.value = [...historyUndoStack.value, snapshot()];
    restoreSnapshot(next);
    isProjectDirty.value = true;
}

function isEditableShortcutTarget(target: EventTarget | null): boolean {
    // 入力中の文字をアプリ全体のショートカットとして扱うと、話者名編集やファイル選択の操作を壊してしまう
    if (target instanceof HTMLElement === false) {
        return false;
    }

    // ボタンやリンクにフォーカスがある場合は、Space / Delete などをその部品本来の操作へ渡す
    if (target.closest('button, a[href], [role="button"], [role="menuitem"], [role="switch"]') !== null) {
        return true;
    }

    // `contenteditable` は親要素に付くことがあるため、直近の編集可能コンテナまで遡って判定する
    if (target.closest('[contenteditable=""], [contenteditable="true"]') !== null) {
        return true;
    }

    // 標準フォーム部品にフォーカスがある間は、キー入力をブラウザ本来の編集操作へ渡す
    return target instanceof HTMLInputElement
        || target instanceof HTMLTextAreaElement
        || target instanceof HTMLSelectElement;
}

function buildProjectFile(): ProjectFile {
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

async function readProjectFile(file: File): Promise<ProjectFile> {
    const rawProject = JSON.parse(await file.text()) as unknown;

    // ここで最低限の構造を見てから、以降の読み込み処理を ProjectFile として進める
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

function createProjectSnapshotFromFile(project: ProjectFile): HistorySnapshot {
    const loadedSpeakers = project.speakers
        .map((speaker) => ({
            ...speaker,
            isSolo: false,
        }))
        .sort((a, b) => a.order - b.order);

    return {
        // 既存プロジェクトに話者定義がない場合は、作業を始められる既定話者を残す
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

function parseProjectFile(project: ProjectFile): void {
    const parsedProject = createProjectSnapshotFromFile(project);

    speakers.value = parsedProject.speakers;
    regions.value = parsedProject.regions;
    historyUndoStack.value = [];
    historyRedoStack.value = [];
}

async function ensureAudioContext(): Promise<AudioContext> {
    const existingContext = audioContextSignal.value;
    if (existingContext !== null) {
        return existingContext;
    }
    const context = new AudioContext();
    audioContextSignal.value = context;
    return context;
}

async function decodeAudio(file: File): Promise<AudioBuffer> {
    const context = await ensureAudioContext();
    const arrayBuffer = await file.arrayBuffer();
    return await context.decodeAudioData(arrayBuffer.slice(0));
}

function castUploadFile(file: File): string {
    // FastAPI/Pydantic の OpenAPI 3.1 は multipart のバイナリを `contentMediaType` 付き string として出す
    // 生成クライアントはその型を string として扱うが、実際の送信処理は Blob/File を FormData に入れられる
    return file as unknown as string;
}

function isSupportedAudioFile(file: File): boolean {
    // サーバー側の `soundfile` が読める形式だけを入口で許可し、ブラウザだけ読める M4A/AAC はここで弾く
    return /\.(flac|wav|mp3)$/i.test(file.name);
}

function isPickerAbortError(error: unknown): boolean {
    // File System Access API のキャンセルは正常操作なので、エラー通知やログを出さない
    return error instanceof DOMException && error.name === 'AbortError';
}

function shouldShowLocalFileError(error: unknown): boolean {
    // API 由来の失敗は root の Axios interceptor が detail を読むため、ここではローカル処理の失敗だけ通知する
    return isAxiosError(error) === false;
}

async function loadVAD(file: File): Promise<VADSegment[]> {
    try {
        const response = await vadAPI({
            body: {
                audio: castUploadFile(file),
            },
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

async function loadEditorAudio(file: File, handle: FileSystemFileHandleLike | null, showSnackbar: SnackbarShow): Promise<void> {
    isLoadingProject.value = true;
    try {
        // 音声と VAD は同じファイルに由来する必要があるため、両方の読み込み成功後にまとめて画面へ反映する
        const decodedBuffer = await decodeAudio(file);
        const detectedVADSegments = await loadVAD(file);
        // 旧音声の再生が残ったまま波形だけ新しくなると、聞こえる音と編集位置がずれる
        stopPlayback(false);
        audioFile.value = file;
        audioFileHandle.value = handle;
        audioBufferSignal.value = decodedBuffer;
        vadSegments.value = detectedVADSegments;
        playheadSec.value = 0;
        playbackOffsetSec.value = 0;
        showSnackbar('success', `FireRedVAD で${detectedVADSegments.length}区間を検出しました。`);
    } finally {
        isLoadingProject.value = false;
    }
}

function selectStartAudio(file: File, handle: FileSystemFileHandleLike | null, showSnackbar: SnackbarShow): void {
    if (isSupportedAudioFile(file) === false) {
        showSnackbar('error', 'FLAC / WAV / MP3 の音声ファイルを選択してください。');
        return;
    }

    // 音声はエディタ開始時までデコードせず、開始画面で「この音声で始める」意思決定だけを保持する
    startAudioFile.value = file;
    startAudioFileHandle.value = handle;
    showSnackbar('success', '前処理済み音声として使用するファイルを選択しました。');
}

function selectPreprocessFile(file: File, showSnackbar: SnackbarShow): void {
    if (isSupportedAudioFile(file) === false) {
        showSnackbar('error', 'FLAC / WAV / MP3 の音声ファイルを選択してください。');
        return;
    }

    // 前処理はエディタとは独立した入口なので、ここでは処理対象ファイルだけを保持する
    preprocessFile.value = file;
    showSnackbar('success', '前処理する音声ファイルを選択しました。');
}

async function selectStartProject(file: File, handle: FileSystemFileHandleLike | null, showSnackbar: SnackbarShow): Promise<void> {
    try {
        // 既存プロジェクトは選択時点で検証し、開始ボタンを押してから形式エラーで戻される体験を避ける
        const project = await readProjectFile(file);
        startProjectMode.value = 'existing';
        startProjectFile.value = file;
        startProjectFileHandle.value = handle;
        startProjectData.value = project;
        showSnackbar('success', '既存プロジェクトを選択しました。音声と組み合わせて開始できます。');
    } catch (error) {
        console.error('Failed to parse project file:', error);
        showSnackbar('error', 'プロジェクトファイルの読み込みに失敗しました。ファイル形式を確認してください。');
    }
}

async function selectStartAudioWithPicker(showSnackbar: SnackbarShow): Promise<void> {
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

async function selectStartProjectWithPicker(showSnackbar: SnackbarShow): Promise<void> {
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

function selectNewProject(showSnackbar: SnackbarShow): void {
    // 新規作成は「単独操作」ではなく、開始時に使うプロジェクト種別として扱う
    startProjectMode.value = 'new';
    startProjectFile.value = null;
    startProjectFileHandle.value = null;
    startProjectData.value = null;
    showSnackbar('success', 'この音声で新規プロジェクトを作成する設定にしました。');
}

async function startEditorSession(showSnackbar: SnackbarShow): Promise<void> {
    const file = startAudioFile.value;
    if (file === null) {
        showSnackbar('warning', '前処理済み音声を選択してください。');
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

    try {
        // 既存プロジェクトの中身に問題がある場合は、音声状態を書き換える前にここで止める
        const parsedProject = project !== null ? createProjectSnapshotFromFile(project) : null;

        // 開始操作は音声とプロジェクト状態を同時に確定し、途中の半端なエディタ状態を画面へ出さない
        await loadEditorAudio(file, startAudioFileHandle.value, showSnackbar);
        if (parsedProject !== null) {
            speakers.value = parsedProject.speakers;
            regions.value = parsedProject.regions;
            historyUndoStack.value = [];
            historyRedoStack.value = [];
            projectFileHandle.value = startProjectFileHandle.value;
            projectFileName.value = startProjectFile.value?.name ?? 'stenciler-project.json';
        } else {
            speakers.value = DEFAULT_SPEAKERS.map((speaker) => ({ ...speaker }));
            regions.value = [];
            historyUndoStack.value = [];
            historyRedoStack.value = [];
            projectFileHandle.value = null;
            projectFileName.value = `${file.name.replace(/\.[^.]+$/, '')}-stenciler.json`;
        }
    } catch (error) {
        console.error('Failed to start editor session:', error);
        if (shouldShowLocalFileError(error) === true) {
            showSnackbar('error', '音声ファイルの読み込みに失敗しました。前処理済みの FLAC / WAV / MP3 を選択してください。');
        }
        return;
    }
    selectedRegionId.value = null;
    isProjectDirty.value = false;
    showSnackbar('success', 'エディタを開始しました。プロジェクト保存と出力は右上のボタンから実行できます。');
}

function resetStartSelections(): void {
    startAudioFile.value = null;
    startAudioFileHandle.value = null;
    startProjectMode.value = 'none';
    startProjectFile.value = null;
    startProjectFileHandle.value = null;
    startProjectData.value = null;
}

function returnToStartScreen(): void {
    stopPlayback(false);
    audioFile.value = null;
    audioFileHandle.value = null;
    audioBufferSignal.value = null;
    vadSegments.value = [];
    playheadSec.value = 0;
    playbackOffsetSec.value = 0;
    scrollLeft.value = 0;
    selectedRegionId.value = null;
    projectFileHandle.value = null;
    projectFileName.value = '';
    speakers.value = DEFAULT_SPEAKERS.map((speaker) => ({ ...speaker }));
    regions.value = [];
    historyUndoStack.value = [];
    historyRedoStack.value = [];
    activeKeyRegions.value = {};
    isProjectDirty.value = false;
    isReturnStartDialogOpen.value = false;
    resetStartSelections();
}

async function saveProjectAs(showSnackbar: SnackbarShow): Promise<void> {
    if (Utils.canUseSaveFilePicker() === false) {
        downloadBlob(new Blob([JSON.stringify(buildProjectFile(), null, 2)], { type: 'application/json' }), projectFileName.value || 'stenciler-project.json');
        isProjectDirty.value = false;
        showSnackbar('success', 'プロジェクト JSON をダウンロードしました。');
        return;
    }
    const saveFilePicker = window.showSaveFilePicker;
    if (saveFilePicker === undefined) {
        return;
    }
    try {
        const handle = await saveFilePicker({
            suggestedName: projectFileName.value || 'stenciler-project.json',
            types: [{ description: 'Stenciler Project', accept: { 'application/json': ['.json'] } }],
        });
        projectFileHandle.value = handle;
        projectFileName.value = (await handle.getFile()).name;
        await saveProject(showSnackbar);
    } catch (error) {
        if (isPickerAbortError(error) === true) {
            return;
        }
        console.error('Failed to select project save destination:', error);
        showSnackbar('error', '保存先の選択に失敗しました。もう一度保存を実行してください。');
    }
}

async function saveProject(showSnackbar: SnackbarShow): Promise<void> {
    isSaving.value = true;
    try {
        const json = JSON.stringify(buildProjectFile(), null, 2);
        const handle = projectFileHandle.value;
        if (handle === null) {
            await saveProjectAs(showSnackbar);
            return;
        }
        try {
            const writable: FileSystemWritableFileStreamLike = await handle.createWritable();
            await writable.write(json);
            await writable.close();
            isProjectDirty.value = false;
            showSnackbar('success', 'プロジェクトを保存しました。Ctrl+S でいつでも上書き保存できます。');
        } catch (error) {
            // ローカル保存は Axios interceptor の対象外なので、ファイルロックや容量不足はここでユーザーへ返す
            console.error('Failed to write project file:', error);
            showSnackbar('error', 'プロジェクトの保存に失敗しました。ファイルが使用中でないか確認してください。');
        }
    } finally {
        isSaving.value = false;
    }
}

function downloadBlob(blob: Blob, filename: string): void {
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    URL.revokeObjectURL(url);
}

function sanitizeExportFilenameStem(value: string, fallback: string): string {
    // FFmpeg の仮想ファイルシステムと zip entry の両方で安全に扱える文字へ絞る
    const normalizedStem = value
        .trim()
        .replace(/[\\/:*?"<>|]+/g, '_')
        .replace(/\s+/g, '_')
        .replace(/_+/g, '_')
        .replace(/^_+|_+$/g, '');

    // 話者名が記号だけの場合でも export 自体を続けられる名前を使う
    return normalizedStem.length > 0 ? normalizedStem : fallback;
}

function isMaskedSecond(second: number): boolean {
    const masks = activeMaskRegions.value;
    if (masks.length === 0) {
        return true;
    }
    return masks.some((region) => second >= region.startSec && second <= region.endSec);
}

function applySoloAutomation(gain: GainNode, startOffsetSec: number, contextStartTime: number): void {
    const masks = activeMaskRegions.value;
    gain.gain.cancelScheduledValues(contextStartTime);

    // ソロがない場合は全区間をそのまま再生する
    if (masks.length === 0) {
        gain.gain.setValueAtTime(1, contextStartTime);
        return;
    }

    gain.gain.setValueAtTime(isMaskedSecond(startOffsetSec) ? 1 : 0, contextStartTime);
    for (const region of masks) {
        if (region.endSec <= startOffsetSec) {
            continue;
        }
        const relativeStart = Math.max(0, region.startSec - startOffsetSec);
        const relativeEnd = Math.max(0, region.endSec - startOffsetSec);
        gain.gain.setValueAtTime(1, contextStartTime + relativeStart);
        gain.gain.setValueAtTime(0, contextStartTime + relativeEnd);
    }
}

function stopPlayback(keepPlayhead = true): void {
    const source = audioSourceSignal.value;
    if (source !== null) {
        try {
            source.stop();
        } catch (error) {
            // 自然終了後の `onended` と手動停止が近いタイミングで重なる場合は、停止済みの source を破棄するだけでよい
            console.warn('Audio source was already stopped:', error);
        }
        audioSourceSignal.value = null;
    }
    audioGainSignal.value = null;
    isPlaying.value = false;
    isPaused.value = keepPlayhead;
}

async function startPlayback(offsetSec = playheadSec.value): Promise<void> {
    const buffer = audioBufferSignal.value;
    if (buffer === null) {
        return;
    }

    // Web Audio の `start()` は duration と同じ offset でも例外を投げるため、終端からの再生は先頭に戻す
    const safeOffsetSec = offsetSec >= buffer.duration ? 0 : Math.max(0, offsetSec);
    playheadSec.value = safeOffsetSec;
    stopPlayback(true);
    const context = await ensureAudioContext();
    if (context.state === 'suspended') {
        await context.resume();
    }

    const source = context.createBufferSource();
    const gain = context.createGain();
    source.buffer = buffer;
    source.connect(gain);
    gain.connect(context.destination);
    applySoloAutomation(gain, safeOffsetSec, context.currentTime);
    source.start(0, safeOffsetSec);
    source.onended = () => {
        if (audioSourceSignal.value === source) {
            audioSourceSignal.value = null;
            audioGainSignal.value = null;
            isPlaying.value = false;
            isPaused.value = true;
        }
    };

    audioSourceSignal.value = source;
    audioGainSignal.value = gain;
    playbackStartedAt.value = context.currentTime;
    playbackOffsetSec.value = safeOffsetSec;
    isPlaying.value = true;
    isPaused.value = false;
}

function seek(second: number): void {
    const nextSecond = Math.min(Math.max(second, 0), durationSec.value);
    playheadSec.value = nextSecond;
    playbackOffsetSec.value = nextSecond;
    if (isPlaying.value === true) {
        void startPlayback(nextSecond);
    }
}

function togglePlay(): void {
    if (isPlaying.value === true) {
        stopPlayback(true);
        return;
    }
    void startPlayback(playheadSec.value);
}

function pausePlayback(): void {
    stopPlayback(true);
}

function toggleSolo(speakerId: string): void {
    speakers.value = speakers.value.map((speaker) => (
        speaker.id === speakerId ? { ...speaker, isSolo: !speaker.isSolo } : speaker
    ));
    if (isPlaying.value === true) {
        void startPlayback(playheadSec.value);
    }
}

function snapSecond(second: number): number {
    if (isSnapEnabled.value === false || vadSegments.value.length === 0) {
        return second;
    }

    const snapCandidates = vadSegments.value.flatMap((segment) => [segment.startSec, segment.endSec]);
    const thresholdSec = Math.max(0.03, 12 / pixelsPerSecond.value);
    let bestSecond = second;
    let bestDistance = thresholdSec;
    for (const candidate of snapCandidates) {
        const distance = Math.abs(candidate - second);
        if (distance < bestDistance) {
            bestSecond = candidate;
            bestDistance = distance;
        }
    }
    return bestSecond;
}

function addRegion(speakerId: string, startSec: number, endSec: number): void {
    // スナップ後の長さで判定しないと、画面には見えるのに保存時に落ちるゼロ長リージョンが残ってしまう
    const snappedStart = Math.min(durationSec.value, Math.max(0, snapSecond(Math.min(startSec, endSec))));
    const snappedEnd = Math.min(durationSec.value, Math.max(0, snapSecond(Math.max(startSec, endSec))));
    if (snappedEnd - snappedStart < 0.04) {
        return;
    }
    pushHistory();
    const region: Region = {
        id: createRegionId(),
        speakerId,
        startSec: Number(snappedStart.toFixed(3)),
        endSec: Number(snappedEnd.toFixed(3)),
    };
    regions.value = [
        ...regions.value.filter((item) => item.speakerId !== speakerId || item.endSec <= region.startSec || item.startSec >= region.endSec),
        region,
    ].sort((a, b) => a.startSec - b.startSec);
    selectedRegionId.value = region.id;
}

function deleteSelectedRegion(): void {
    const id = selectedRegionId.value;
    if (id === null) {
        return;
    }
    pushHistory();
    regions.value = regions.value.filter((region) => region.id !== id);
    selectedRegionId.value = null;
}

function beginPushToTalk(key: string): void {
    const index = Number(key) - 1;
    const speaker = orderedSpeakers.value[index];
    if (speaker === undefined || isPlaying.value === false) {
        return;
    }
    if (activeKeyRegions.value[key] !== undefined) {
        return;
    }

    pushHistory();
    const regionId = createRegionId();
    const startSec = playheadSec.value;
    regions.value = [
        ...regions.value.filter((region) => region.speakerId !== speaker.id || !(startSec >= region.startSec && startSec <= region.endSec)),
        { id: regionId, speakerId: speaker.id, startSec, endSec: startSec },
    ];
    activeKeyRegions.value = {
        ...activeKeyRegions.value,
        [key]: { speakerId: speaker.id, regionId, startSec },
    };
    selectedRegionId.value = regionId;
}

function endPushToTalk(key: string): void {
    const active = activeKeyRegions.value[key];
    if (active === undefined) {
        return;
    }

    const endSec = Math.max(active.startSec, playheadSec.value);
    const finalEndSec = Number(snapSecond(endSec).toFixed(3));
    regions.value = regions.value
        .map((region) => (
            region.id === active.regionId
                ? { ...region, endSec: finalEndSec }
                : region
        ))
        .filter((region) => {
            // push-to-talk は再生中に終端が伸びるため、確定後に同一話者の重複をまとめて取り除く
            if (region.endSec - region.startSec < 0.04) {
                return false;
            }
            if (region.id === active.regionId || region.speakerId !== active.speakerId) {
                return true;
            }
            return region.endSec <= active.startSec || region.startSec >= finalEndSec;
        });

    const nextActive = { ...activeKeyRegions.value };
    delete nextActive[key];
    activeKeyRegions.value = nextActive;
}

function zoomBy(delta: number): void {
    const next = Math.min(MAX_PIXELS_PER_SECOND, Math.max(MIN_PIXELS_PER_SECOND, pixelsPerSecond.value + delta));
    pixelsPerSecond.value = next;
}

async function runClusterForSpeaker(speakerId: string, showSnackbar: SnackbarShow): Promise<void> {
    const file = audioFile.value;
    if (file === null) {
        return;
    }
    const anchorCount = regions.value.filter((region) => region.speakerId === speakerId).length;
    if (anchorCount === 0) {
        showSnackbar('warning', '自動検出には、この話者の手動選択範囲が少なくとも1つ必要です。');
        return;
    }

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

async function loadFFmpeg(showSnackbar: SnackbarShow): Promise<void> {
    if (isFFmpegLoaded.value === true) {
        return;
    }
    // 起動時ロードと手動 export が重なる場合は、同じ Promise を待って二重初期化を避ける
    if (ffmpegLoadPromise !== null) {
        await ffmpegLoadPromise;
        return;
    }
    ffmpegLoadPromise = (async () => {
        isFFmpegLoading.value = true;
        try {
            // ffmpeg.wasm は Node.js 側で評価されると落ちるため、ブラウザ実行時だけ読み込む
            const [{ FFmpeg }, { toBlobURL }] = await Promise.all([
                import('@ffmpeg/ffmpeg'),
                import('@ffmpeg/util'),
            ]);
            ffmpegInstance = new FFmpeg();
            ffmpegInstance.on('log', ({ message }) => {
                console.log(`[ffmpeg] ${message}`);
            });
            const baseURL = 'https://unpkg.com/@ffmpeg/core@0.12.10/dist/esm';
            const coreURL = await toBlobURL(`${baseURL}/ffmpeg-core.js`, 'text/javascript');
            const wasmURL = await toBlobURL(`${baseURL}/ffmpeg-core.wasm`, 'application/wasm');
            await ffmpegInstance.load({ coreURL, wasmURL });
            isFFmpegLoaded.value = true;
        } catch (error) {
            console.error('Failed to load ffmpeg.wasm:', error);
            showSnackbar('error', 'FFmpeg のロードに失敗しました。ネットワーク接続を確認してください。');
        } finally {
            isFFmpegLoading.value = false;
            ffmpegLoadPromise = null;
        }
    })();
    await ffmpegLoadPromise;
}

function audioBufferToWAVBlob(buffer: AudioBuffer, startSec: number, endSec: number): Blob {
    const sampleRate = buffer.sampleRate;
    const channelCount = buffer.numberOfChannels;
    const startIndex = Math.max(0, Math.round(startSec * sampleRate));
    const endIndex = Math.min(buffer.length, Math.round(endSec * sampleRate));
    const sampleCount = Math.max(1, endIndex - startIndex);
    const bytesPerSample = 2;
    const blockAlign = channelCount * bytesPerSample;
    const dataByteLength = sampleCount * blockAlign;
    const wavBuffer = new ArrayBuffer(44 + dataByteLength);
    const view = new DataView(wavBuffer);

    const writeString = (offset: number, value: string) => {
        for (let index = 0; index < value.length; index += 1) {
            view.setUint8(offset + index, value.charCodeAt(index));
        }
    };

    writeString(0, 'RIFF');
    view.setUint32(4, 36 + dataByteLength, true);
    writeString(8, 'WAVE');
    writeString(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, channelCount, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * blockAlign, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, 16, true);
    writeString(36, 'data');
    view.setUint32(40, dataByteLength, true);

    // Web Audio はチャンネル別の planar 配列なので、WAV の interleaved PCM に並べ替える
    for (let index = 0; index < sampleCount; index += 1) {
        for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
            const channelData = buffer.getChannelData(channelIndex);
            const sample = Math.max(-1, Math.min(1, channelData[startIndex + index] ?? 0));
            const byteOffset = 44 + (index * channelCount + channelIndex) * bytesPerSample;
            view.setInt16(byteOffset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
        }
    }

    return new Blob([wavBuffer], { type: 'audio/wav' });
}

async function encodeWAVBlobToFLAC(wavBlob: Blob, outputName: string): Promise<Uint8Array> {
    if (ffmpegInstance === null) {
        throw new Error('FFmpeg is not loaded.');
    }
    const { fetchFile } = await import('@ffmpeg/util');
    const inputName = `${Utils.createUUID()}.wav`;
    await ffmpegInstance.writeFile(inputName, await fetchFile(wavBlob));
    await ffmpegInstance.exec(['-i', inputName, '-vn', '-c:a', 'flac', outputName]);
    const data = await ffmpegInstance.readFile(outputName);

    // ffmpeg.wasm の仮想 FS は同じタブで使い続けるため、エクスポート単位の一時ファイルだけ片付ける
    await ffmpegInstance.deleteFile(inputName);
    await ffmpegInstance.deleteFile(outputName);
    return data as Uint8Array;
}

async function exportProjectJSON(showSnackbar: SnackbarShow): Promise<void> {
    downloadBlob(
        new Blob([JSON.stringify(buildProjectFile(), null, 2)], { type: 'application/json' }),
        projectFileName.value || 'stenciler-project.json',
    );
    showSnackbar('success', 'プロジェクト JSON をエクスポートしました。');
}

async function exportSegmentZip(showSnackbar: SnackbarShow): Promise<void> {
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

async function exportConcatenatedZip(showSnackbar: SnackbarShow): Promise<void> {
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
                    concatenatedBuffer.copyToChannel(chunk, channelIndex, cursor);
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

async function runPreprocess(showSnackbar: SnackbarShow): Promise<void> {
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
            body: {
                audio: castUploadFile(file),
            },
            responseType: 'blob',
            throwOnError: true,
        });
        downloadBlob(response.data, `${file.name.replace(/\.[^.]+$/, '')}_preprocessed.flac`);
        showSnackbar('success', '前処理済み FLAC をダウンロードしました。この音声をエディタで開いて作業してください。');
    } catch (error) {
        console.error('Preprocess API call failed:', error);
    } finally {
        isPreprocessing.value = false;
    }
}

function applySpeakerEdits(): void {
    pushHistory();
    const nextSpeakers = editingSpeakers.value.map((speaker, order) => ({ ...speaker, order }));
    const nextSpeakerIds = new Set(nextSpeakers.map((speaker) => speaker.id));

    // 削除済み話者のリージョンは画面にも書き出しにも出せなくなるため、適用時に同時に除外する
    regions.value = regions.value.filter((region) => nextSpeakerIds.has(region.speakerId));
    speakers.value = nextSpeakers;
    isSpeakerDialogOpen.value = false;
}

function openSpeakerDialog(): void {
    editingSpeakers.value = orderedSpeakers.value.map((speaker) => ({ ...speaker }));
    isSpeakerDialogOpen.value = true;
}

function drawWaveform(canvas: HTMLCanvasElement, speakerId: string): void {
    const buffer = audioBufferSignal.value;
    const context = canvas.getContext('2d');
    if (buffer === null || context === null) {
        return;
    }

    const devicePixelRatio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.floor(canvas.clientWidth * devicePixelRatio));
    const height = Math.max(1, Math.floor(canvas.clientHeight * devicePixelRatio));
    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }

    const visibleStartSec = scrollLeft.value / pixelsPerSecond.value;
    const visibleDurationSec = canvas.clientWidth / pixelsPerSecond.value;
    const visibleEndSec = visibleStartSec + visibleDurationSec;
    const channel = buffer.getChannelData(0);
    const sampleRate = buffer.sampleRate;
    const speaker = speakers.value.find((item) => item.id === speakerId);
    const color = speaker?.color ?? '#41A2EC';

    context.clearRect(0, 0, width, height);
    context.scale(devicePixelRatio, devicePixelRatio);
    context.fillStyle = 'rgba(32, 35, 39, 0.92)';
    context.fillRect(0, 0, canvas.clientWidth, canvas.clientHeight);

    // DAW らしい時間グリッドを先に描き、波形と選択範囲の目盛りを読みやすくする
    const majorStepSec = pixelsPerSecond.value > 100 ? 1 : pixelsPerSecond.value > 36 ? 5 : 15;
    context.strokeStyle = 'rgba(255, 255, 255, 0.13)';
    context.lineWidth = 1;
    for (let second = Math.floor(visibleStartSec / majorStepSec) * majorStepSec; second <= visibleEndSec; second += majorStepSec) {
        const x = second * pixelsPerSecond.value - scrollLeft.value;
        context.beginPath();
        context.moveTo(x, 0);
        context.lineTo(x, canvas.clientHeight);
        context.stroke();
    }

    context.strokeStyle = `${color}80`;
    for (const segment of vadSegments.value) {
        if (segment.endSec < visibleStartSec || segment.startSec > visibleEndSec) {
            continue;
        }
        for (const second of [segment.startSec, segment.endSec]) {
            const x = second * pixelsPerSecond.value - scrollLeft.value;
            context.beginPath();
            context.moveTo(x, 0);
            context.lineTo(x, canvas.clientHeight);
            context.stroke();
        }
    }

    context.strokeStyle = 'rgba(251, 238, 234, 0.72)';
    context.lineWidth = 1;
    context.beginPath();
    const centerY = canvas.clientHeight / 2;
    for (let x = 0; x < canvas.clientWidth; x += 1) {
        const startSample = Math.floor((visibleStartSec + x / pixelsPerSecond.value) * sampleRate);
        const endSample = Math.min(channel.length, Math.floor((visibleStartSec + (x + 1) / pixelsPerSecond.value) * sampleRate));
        let min = 0;
        let max = 0;
        for (let index = startSample; index < endSample; index += 1) {
            const sample = channel[index] ?? 0;
            min = Math.min(min, sample);
            max = Math.max(max, sample);
        }
        context.moveTo(x, centerY + min * centerY * 0.9);
        context.lineTo(x, centerY + max * centerY * 0.9);
    }
    context.stroke();

    const playheadX = playheadSec.value * pixelsPerSecond.value - scrollLeft.value;
    context.strokeStyle = 'rgba(65, 162, 236, 0.95)';
    context.lineWidth = 2;
    context.beginPath();
    context.moveTo(playheadX, 0);
    context.lineTo(playheadX, canvas.clientHeight);
    context.stroke();
    context.setTransform(1, 0, 0, 1, 0, 0);
}

/** @useSignals */
function TrackRow({ speaker, showSnackbar }: { speaker: Speaker; showSnackbar: SnackbarShow }) {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const dragStartSec = useRef<number | null>(null);

    useEffect(() => {
        const draw = () => {
            const canvas = canvasRef.current;
            if (canvas !== null) {
                drawWaveform(canvas, speaker.id);
            }
        };
        draw();
        const interval = window.setInterval(draw, 120);
        return () => window.clearInterval(interval);
    }, [speaker.id]);

    const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
        const rect = event.currentTarget.getBoundingClientRect();
        // トラック本体の矩形は横スクロール後の位置なので、表示座標との差分だけでタイムライン上の絶対位置になる
        const second = snapSecond((event.clientX - rect.left) / pixelsPerSecond.value);
        dragStartSec.current = second;
        seek(second);
    };

    const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
        const startSec = dragStartSec.current;
        if (startSec === null) {
            return;
        }
        const rect = event.currentTarget.getBoundingClientRect();
        // pointerdown と同じ座標系で終端を計算し、スクロール後もリージョンの始点と終点を一致させる
        const endSec = snapSecond((event.clientX - rect.left) / pixelsPerSecond.value);
        addRegion(speaker.id, startSec, endSec);
        dragStartSec.current = null;
    };

    return (
        <div className="grid border-t border-app" style={{ gridTemplateColumns: `${TRACK_HEADER_WIDTH}px 1fr`, height: trackHeight.value }}>
            <aside className="sticky left-0 z-20 flex min-w-0 flex-col justify-between border-r border-app bg-app-light/95 px-3 py-3">
                <div className="min-w-0">
                    <div className="flex items-center gap-2">
                        <span className="h-3 w-3 shrink-0 rounded-full" style={{ backgroundColor: speaker.color }} />
                        <span className="truncate text-sm font-bold">{speaker.name}</span>
                        <span className="ml-auto text-xs text-app-placeholder">{speaker.order + 1}</span>
                    </div>
                    <div className="mt-2 flex gap-2">
                        <Tooltip content="ソロ再生">
                            <Button size="sm" isIconOnly color={speaker.isSolo ? 'primary' : 'default'} onPress={() => toggleSolo(speaker.id)}>
                                <Icon icon="solar:volume-loud-bold" width={18} />
                            </Button>
                        </Tooltip>
                        <Tooltip content="自動検出">
                            <Button size="sm" isIconOnly variant="flat" onPress={() => void runClusterForSpeaker(speaker.id, showSnackbar)}>
                                <Icon icon="solar:magic-stick-3-bold" width={18} />
                            </Button>
                        </Tooltip>
                    </div>
                </div>
                <div className="text-xs text-app-placeholder">Push {speaker.order + 1}</div>
            </aside>
            <div
                role="button"
                tabIndex={0}
                className="relative overflow-hidden bg-app-dark"
                onPointerDown={onPointerDown}
                onPointerUp={onPointerUp}
                onContextMenu={(event) => {
                    event.preventDefault();
                    deleteSelectedRegion();
                }}
            >
                <div className="relative h-full" style={{ width: timelineWidth.value }}>
                    <canvas
                        ref={canvasRef}
                        className="absolute top-0 h-full"
                        style={{
                            left: scrollLeft.value,
                            width: timelineCanvasWidth.value,
                        }}
                    />
                    {regions.value.filter((region) => region.speakerId === speaker.id).map((region) => (
                        <button
                            key={region.id}
                            type="button"
                            className={[
                                'absolute top-3 h-[calc(100%-24px)] rounded-md border transition',
                                selectedRegionId.value === region.id ? 'border-app-highlight' : 'border-white/20',
                            ].join(' ')}
                            style={{
                                left: region.startSec * pixelsPerSecond.value,
                                width: Math.max(4, (region.endSec - region.startSec) * pixelsPerSecond.value),
                                backgroundColor: `${speaker.color}66`,
                            }}
                            onPointerDown={(event) => {
                                event.stopPropagation();
                            }}
                            onPointerUp={(event) => {
                                event.stopPropagation();
                            }}
                            onClick={(event) => {
                                event.stopPropagation();
                                selectedRegionId.value = region.id;
                            }}
                            onContextMenu={(event) => {
                                event.preventDefault();
                                event.stopPropagation();
                                selectedRegionId.value = region.id;
                            }}
                        />
                    ))}
                </div>
            </div>
        </div>
    );
}

/** @useSignals */
export default function Index() {
    const { show: showSnackbar } = useSnackbar();
    const timelineRef = useRef<HTMLDivElement | null>(null);
    const audioInputRef = useRef<HTMLInputElement | null>(null);
    const projectInputRef = useRef<HTMLInputElement | null>(null);
    const preprocessInputRef = useRef<HTMLInputElement | null>(null);

    useEffect(() => {
        isChromiumSupported.value = /Chrome|Chromium|Edg\//.test(navigator.userAgent) && /Mobile|Android|iPhone|iPad/.test(navigator.userAgent) === false;
        void loadFFmpeg(showSnackbar);

        const updateViewport = () => {
            viewportWidth.value = Math.max(320, timelineRef.current?.clientWidth ?? window.innerWidth);
        };
        updateViewport();
        window.addEventListener('resize', updateViewport);

        const animation = window.setInterval(async () => {
            try {
                const context = audioContextSignal.value;
                if (isPlaying.value === true && context !== null) {
                    const nextSec = Math.min(durationSec.value, playbackOffsetSec.value + (context.currentTime - playbackStartedAt.value));
                    if (isSkipUnselectedEnabled.value === true && activeMaskRegions.value.length > 0 && isMaskedSecond(nextSec) === false) {
                        const nextMask = activeMaskRegions.value.find((region) => region.startSec > nextSec);
                        if (nextMask !== undefined) {
                            await startPlayback(nextMask.startSec);
                            playheadSec.value = nextMask.startSec;
                            return;
                        }
                    }
                    playheadSec.value = nextSec;
                    for (const [key, active] of Object.entries(activeKeyRegions.value)) {
                        regions.value = regions.value.map((region) => (
                            region.id === active.regionId ? { ...region, endSec: nextSec } : region
                        ));
                        if (nextSec >= durationSec.value) {
                            endPushToTalk(key);
                        }
                    }
                }
            } catch (error) {
                console.error('Playback update failed:', error);
            }
        }, 50);

        const onKeyDown = (event: KeyboardEvent) => {
            // モーダル表示中は、背景のタイムライン編集ショートカットを全て止める
            if (
                isSpeakerDialogOpen.value === true
                || isPreprocessDialogOpen.value === true
                || isExportDialogOpen.value === true
                || isReturnStartDialogOpen.value === true
            ) {
                return;
            }
            const isMeta = event.ctrlKey || event.metaKey;
            const isEditableTarget = isEditableShortcutTarget(event.target);
            if (isEditableTarget === true && event.key !== 'Escape') {
                return;
            }
            // 開始画面ではファイル選択と前処理だけを操作対象にし、編集ショートカットを受け取らない
            if (isEditorReady.value === false) {
                return;
            }
            if (event.code === 'Space' && isMeta === true) {
                event.preventDefault();
                pausePlayback();
                return;
            }
            if (event.code === 'Space') {
                event.preventDefault();
                togglePlay();
                return;
            }
            if (isMeta === true && event.key.toLowerCase() === 's') {
                event.preventDefault();
                void saveProject(showSnackbar);
                return;
            }
            if (isMeta === true && event.shiftKey === true && event.key.toLowerCase() === 'z') {
                event.preventDefault();
                redo();
                return;
            }
            if (isMeta === true && event.key.toLowerCase() === 'z') {
                event.preventDefault();
                undo();
                return;
            }
            if (event.key === 'Delete' || event.key === 'Backspace') {
                event.preventDefault();
                deleteSelectedRegion();
                return;
            }
            if (event.key === '+' || event.key === '=') {
                zoomBy(12);
                return;
            }
            if (event.key === '-') {
                zoomBy(-12);
                return;
            }
            if (/^[1-9]$/.test(event.key)) {
                beginPushToTalk(event.key);
            }
        };
        const onKeyUp = (event: KeyboardEvent) => {
            if (
                isSpeakerDialogOpen.value === true
                || isPreprocessDialogOpen.value === true
                || isExportDialogOpen.value === true
                || isReturnStartDialogOpen.value === true
            ) {
                // モーダルが開く直前から押されていた push-to-talk だけは、取り残すと区間が伸び続ける
                if (/^[1-9]$/.test(event.key) && activeKeyRegions.value[event.key] !== undefined) {
                    endPushToTalk(event.key);
                }
                return;
            }
            // 入力欄で数字を打っただけで push-to-talk が終了扱いになると、編集中の状態が混ざる
            if (isEditableShortcutTarget(event.target) === true) {
                return;
            }
            if (/^[1-9]$/.test(event.key)) {
                endPushToTalk(event.key);
            }
        };

        window.addEventListener('keydown', onKeyDown);
        window.addEventListener('keyup', onKeyUp);
        return () => {
            window.removeEventListener('resize', updateViewport);
            window.removeEventListener('keydown', onKeyDown);
            window.removeEventListener('keyup', onKeyUp);
            window.clearInterval(animation);
        };
    }, [showSnackbar]);

    const onDrop = async (event: React.DragEvent<HTMLElement>) => {
        event.preventDefault();
        isStartDropActive.value = false;
        if (isEditorReady.value === true) {
            showSnackbar('warning', '別の音声やプロジェクトを開く場合は、開始画面に戻ってください。');
            return;
        }
        const files = Array.from(event.dataTransfer.files);
        const droppedAudio = files.find((file) => isSupportedAudioFile(file));
        const droppedProject = files.find((file) => file.name.endsWith('.json'));
        try {
            if (droppedAudio !== undefined) {
                selectStartAudio(droppedAudio, null, showSnackbar);
            }
            if (droppedProject !== undefined) {
                await selectStartProject(droppedProject, null, showSnackbar);
            }
            if (droppedAudio === undefined && droppedProject === undefined) {
                showSnackbar('warning', '前処理済み音声または Stenciler プロジェクト JSON をドロップしてください。');
            }
        } catch (error) {
            console.error('Failed to load dropped files:', error);
            if (shouldShowLocalFileError(error) === true) {
                showSnackbar('error', 'ドロップされたファイルの読み込みに失敗しました。ファイル形式を確認してください。');
            }
        }
    };

    return (
        <main
            className="h-screen overflow-hidden bg-app-normal text-app-normal"
            onDragOver={(event) => {
                event.preventDefault();
                if (isEditorReady.value === false) {
                    isStartDropActive.value = true;
                }
            }}
            onDragLeave={() => {
                isStartDropActive.value = false;
            }}
            onDrop={(event) => void onDrop(event)}
        >
            {isChromiumSupported.value === false && (
                <div className="fixed inset-0 z-50 flex items-center justify-center bg-app-dark/95 px-6">
                    <div className="max-w-xl rounded-lg border border-app-light bg-app-light p-8 shadow-card">
                        <Icon icon="solar:monitor-bold" width={44} className="text-app-primary" />
                        <h1 className="mt-4 text-2xl font-bold">Chromium 系ブラウザで開いてください</h1>
                        <p className="mt-3 text-sm leading-7 text-app-light">
                            Stenciler は File System Access API と Web Audio API を使うデスクトップ向けツールです。Chrome または Edge で利用してください。
                        </p>
                    </div>
                </div>
            )}

            <header className={[
                'flex h-[82px] items-center gap-3 border-b border-app bg-app-dark/95 px-4 transition-opacity',
                isEditorReady.value === false ? 'pointer-events-none opacity-45' : '',
            ].join(' ')}>
                <input
                    ref={audioInputRef}
                    aria-label="音声ファイル入力"
                    type="file"
                    accept=".flac,.wav,.mp3"
                    className="absolute h-px w-px opacity-0"
                    onChange={(event) => {
                        const file = event.target.files?.[0] ?? null;
                        if (file !== null) {
                            selectStartAudio(file, null, showSnackbar);
                        }
                        event.currentTarget.value = '';
                    }}
                />
                <input
                    ref={projectInputRef}
                    aria-label="プロジェクトファイル入力"
                    type="file"
                    accept="application/json,.json"
                    className="absolute h-px w-px opacity-0"
                    onChange={(event) => {
                        const file = event.target.files?.[0] ?? null;
                        if (file !== null) {
                            void selectStartProject(file, null, showSnackbar);
                        }
                        event.currentTarget.value = '';
                    }}
                />
                <Button isIconOnly color="primary" onPress={togglePlay} isDisabled={isEditorReady.value === false}>
                    <Icon icon={isPlaying.value ? 'solar:stop-bold' : 'solar:play-bold'} width={22} />
                </Button>
                <Button isIconOnly variant="flat" onPress={pausePlayback} isDisabled={isEditorReady.value === false}>
                    <Icon icon="solar:pause-bold" width={22} />
                </Button>
                <div className="min-w-[240px] rounded-lg bg-app-light px-4 py-2">
                    <div className="font-mono text-2xl">{formatTime(playheadSec.value)}</div>
                    <div className="text-xs text-app-placeholder">/ {formatTime(durationSec.value)}</div>
                </div>
                <div className="flex items-center gap-2 rounded-lg bg-app-light px-3 py-2">
                    <Switch size="sm" isDisabled={isEditorReady.value === false} isSelected={isSnapEnabled.value} onValueChange={(value) => { isSnapEnabled.value = value; }}>スナップ</Switch>
                    <Switch size="sm" isDisabled={isEditorReady.value === false} isSelected={isSkipUnselectedEnabled.value} onValueChange={(value) => { isSkipUnselectedEnabled.value = value; }}>選択区間だけ</Switch>
                </div>
                <div className="flex items-center gap-1">
                    <Button isIconOnly variant="flat" isDisabled={isEditorReady.value === false} onPress={() => zoomBy(-12)}>
                        <Icon icon="solar:magnifer-zoom-out-bold" width={20} />
                    </Button>
                    <Button isIconOnly variant="flat" isDisabled={isEditorReady.value === false} onPress={() => zoomBy(12)}>
                        <Icon icon="solar:magnifer-zoom-in-bold" width={20} />
                    </Button>
                    <Button isIconOnly variant="flat" isDisabled={isEditorReady.value === false} onPress={undo}>
                        <Icon icon="solar:undo-left-bold" width={20} />
                    </Button>
                    <Button isIconOnly variant="flat" isDisabled={isEditorReady.value === false} onPress={redo}>
                        <Icon icon="solar:undo-right-bold" width={20} />
                    </Button>
                </div>
                <div className="flex w-48 items-center gap-2 rounded-lg bg-app-light px-3 py-2">
                    <Icon icon="solar:posts-carousel-vertical-bold" width={18} />
                    <Slider
                        aria-label="トラック高さ"
                        size="sm"
                        minValue={MIN_TRACK_HEIGHT}
                        maxValue={MAX_TRACK_HEIGHT}
                        step={4}
                        isDisabled={isEditorReady.value === false}
                        value={trackHeight.value}
                        onChange={(value) => {
                            // HeroUI の Slider は範囲選択時だけ配列を返すため、単一値 UI では数値だけを反映する
                            if (typeof value === 'number') {
                                trackHeight.value = value;
                            }
                        }}
                    />
                </div>
                <div className="ml-auto flex items-center gap-2">
                    {isEditorReady.value === true && (
                        <>
                            <Button variant="flat" startContent={<Icon icon="solar:restart-bold" width={18} />} onPress={() => {
                                if (isProjectDirty.value === true) {
                                    isReturnStartDialogOpen.value = true;
                                } else {
                                    returnToStartScreen();
                                }
                            }}>開始画面へ戻る</Button>
                            <Button color="primary" startContent={isSaving.value === true ? undefined : <Icon icon="solar:diskette-bold" width={18} />} isLoading={isSaving.value} onPress={() => void saveProject(showSnackbar)}>プロジェクトを保存</Button>
                            <Button variant="flat" startContent={<Icon icon="solar:export-bold" width={18} />} onPress={() => { isExportDialogOpen.value = true; }}>出力</Button>
                            <Button isIconOnly variant="flat" onPress={openSpeakerDialog}>
                                <Icon icon="solar:settings-bold" width={20} />
                            </Button>
                        </>
                    )}
                </div>
            </header>

            {isEditorReady.value === false ? (
                <section className="h-[calc(100vh-82px)] overflow-auto p-4">
                    <div className={[
                        'mx-auto w-full max-w-5xl rounded-lg border border-dashed p-6 transition',
                        isStartDropActive.value ? 'border-app-primary bg-app-primary/10' : 'border-app-light bg-app-light/40',
                    ].join(' ')}>
                        <div className="flex items-center justify-center gap-4 text-center">
                            <Icon icon="solar:soundwave-bold" width={54} className="shrink-0 text-app-primary" />
                            <div>
                                <h1 className="text-3xl font-bold">Stenciler</h1>
                                <p className="mt-2 max-w-3xl text-sm leading-6 text-app-light">
                                    ここでは編集前の準備を行います。前処理していない音声は先に前処理を行ってください。<br/>
                                    前処理を終えたら、前処理済み音声と既存プロジェクト、または新規プロジェクトを選んでから開始してください。
                                </p>
                            </div>
                        </div>

                        <div className="mt-5 grid items-stretch gap-4 lg:grid-cols-[0.9fr_1.1fr]">
                            <div className="flex h-full flex-col rounded-lg border border-app bg-app-dark/50 p-4 text-center">
                                <div className="flex flex-1 flex-col items-center justify-center">
                                    <Icon icon="solar:magic-stick-3-bold" width={30} className="text-app-primary" />
                                    <h2 className="mt-3 font-bold">前処理済み音声を用意</h2>
                                    <p className="mt-3 max-w-md text-sm leading-6 text-app-light">
                                        音声がまだ前処理済みでない場合は、必ず先に前処理してから、その出力 FLAC をエディタで使用してください。
                                    </p>
                                    <Button className="mt-8 w-full justify-center" color="primary" startContent={<Icon icon="solar:download-bold" width={18} />} onPress={() => { isPreprocessDialogOpen.value = true; }}>
                                        前処理して FLAC を作成
                                    </Button>
                                </div>
                            </div>

                            <div className="rounded-lg border border-app bg-app-dark/50 p-4">
                                <div className="flex items-start gap-3">
                                    <Icon icon="solar:folder-open-bold" width={24} className="mt-1 shrink-0 text-app-primary" />
                                    <div>
                                        <h2 className="font-bold">音声とプロジェクトを選択</h2>
                                        <p className="mt-2 text-sm leading-6 text-app-light">
                                            音声とプロジェクト開始方法をそろえると、エディタを開始できます。<br/>
                                            ファイルはこの枠内へまとめてドロップしても選択できます。
                                        </p>
                                    </div>
                                </div>

                                <div className="mt-4 grid gap-3">
                                    <div className={[
                                        'rounded-lg border p-3 transition',
                                        startAudioFile.value === null ? 'border-transparent bg-app-light' : 'border-app-primary bg-app-primary/10 ring-1 ring-app-primary',
                                    ].join(' ')}>
                                        <div className="flex items-center gap-3">
                                            <Icon icon="solar:music-note-3-bold" width={22} className="text-app-primary" />
                                            <div className="min-w-0 flex-1">
                                                <div className="text-sm font-bold">前処理済み音声</div>
                                                <div className={[
                                                    'truncate text-xs',
                                                    startAudioFile.value === null ? 'text-app-placeholder' : 'text-app-primary',
                                                ].join(' ')}>{startAudioFile.value?.name ?? '未選択'}</div>
                                            </div>
                                            {startAudioFile.value !== null && <Icon icon="solar:check-circle-bold" width={20} className="shrink-0 text-app-primary" />}
                                            <Button size="sm" color={startAudioFile.value === null ? 'primary' : 'default'} variant={startAudioFile.value === null ? 'solid' : 'flat'} startContent={<Icon icon="solar:folder-open-bold" width={16} />} onPress={() => {
                                                if (Utils.canUseOpenFilePicker() === true) {
                                                    void selectStartAudioWithPicker(showSnackbar);
                                                } else {
                                                    audioInputRef.current?.click();
                                                }
                                            }}>音声を選択</Button>
                                        </div>
                                    </div>

                                    <div className="grid grid-cols-2 gap-3">
                                        <button
                                            type="button"
                                            className={[
                                                'rounded-lg border p-3 text-left transition',
                                                startProjectMode.value === 'existing' ? 'border-app-primary bg-app-primary/10 ring-1 ring-app-primary' : 'border-app bg-app-light hover:border-app-light',
                                            ].join(' ')}
                                            onClick={() => {
                                                if (Utils.canUseOpenFilePicker() === true) {
                                                    void selectStartProjectWithPicker(showSnackbar);
                                                } else {
                                                    projectInputRef.current?.click();
                                                }
                                            }}
                                        >
                                            <div className="flex items-center gap-2 text-sm font-bold">
                                                <Icon icon="solar:document-bold" width={18} />
                                                既存プロジェクトを使う
                                                {startProjectMode.value === 'existing' && <Icon icon="solar:check-circle-bold" width={18} className="ml-auto text-app-primary" />}
                                            </div>
                                            <div className={[
                                                'mt-2 truncate text-xs',
                                                startProjectMode.value === 'existing' ? 'text-app-primary' : 'text-app-placeholder',
                                            ].join(' ')}>{startProjectFile.value?.name ?? 'JSON 未選択'}</div>
                                        </button>
                                        <button
                                            type="button"
                                            className={[
                                                'rounded-lg border p-3 text-left transition',
                                                startProjectMode.value === 'new' ? 'border-app-primary bg-app-primary/10 ring-1 ring-app-primary' : 'border-app bg-app-light hover:border-app-light',
                                            ].join(' ')}
                                            onClick={() => selectNewProject(showSnackbar)}
                                        >
                                            <div className="flex items-center gap-2 text-sm font-bold">
                                                <Icon icon="solar:document-add-bold" width={18} />
                                                新規プロジェクトで開始
                                                {startProjectMode.value === 'new' && <Icon icon="solar:check-circle-bold" width={18} className="ml-auto text-app-primary" />}
                                            </div>
                                            <div className="mt-2 text-xs text-app-placeholder">選択した音声に対して新しいマスクを作成します</div>
                                        </button>
                                    </div>
                                </div>
                            </div>
                        </div>

                        <div className="mt-5 flex items-center justify-between gap-4 rounded-lg bg-app-dark/60 p-3">
                            <div className="flex min-w-0 flex-wrap items-center gap-3 text-sm">
                                <span className="font-bold text-app-normal">開始条件</span>
                                <span className={[
                                    'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1',
                                    startAudioFile.value === null ? 'bg-app-light text-app-placeholder' : 'bg-app-primary/15 text-app-primary',
                                ].join(' ')}>
                                    <Icon icon={startAudioFile.value === null ? 'solar:close-circle-bold' : 'solar:check-circle-bold'} width={17} />
                                    {startAudioFile.value === null ? '音声未選択' : '音声選択済み'}
                                </span>
                                <span className={[
                                    'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1',
                                    startProjectMode.value === 'none' ? 'bg-app-light text-app-placeholder' : 'bg-app-primary/15 text-app-primary',
                                ].join(' ')}>
                                    <Icon icon={startProjectMode.value === 'none' ? 'solar:close-circle-bold' : 'solar:check-circle-bold'} width={17} />
                                    {startProjectMode.value === 'none' ? 'プロジェクト未選択' : 'プロジェクト選択済み'}
                                </span>
                            </div>
                            <Button color="primary" isDisabled={canStartEditor.value === false} isLoading={isLoadingProject.value} startContent={isLoadingProject.value === true ? undefined : <Icon icon="solar:play-bold" width={18} />} onPress={() => void startEditorSession(showSnackbar)}>
                                エディタを開始
                            </Button>
                        </div>
                    </div>
                </section>
            ) : (
                <section className="h-[calc(100vh-82px)] overflow-hidden">
                    <div className="flex h-10 items-center border-b border-app bg-app-light/70">
                        <div className="flex h-full min-w-0 items-center border-r border-app px-4 text-sm text-app-light" style={{ width: TRACK_HEADER_WIDTH }}>
                            <span className="truncate">{audioFile.value?.name}</span>
                        </div>
                        <div className="relative h-full flex-1 overflow-hidden">
                            <div className="absolute inset-y-0" style={{ width: timelineWidth.value, transform: `translateX(${-scrollLeft.value}px)` }}>
                                {Array.from({ length: Math.ceil(durationSec.value / 10) + 1 }).map((_, index) => (
                                    <span key={index} className="absolute top-2 text-xs text-app-placeholder" style={{ left: index * 10 * pixelsPerSecond.value }}>
                                        {formatTime(index * 10)}
                                    </span>
                                ))}
                            </div>
                        </div>
                    </div>
                    <div
                        ref={(element) => {
                            timelineRef.current = element;
                            if (element !== null) {
                                // 初回表示では resize/scroll が発火しないため、ref 接続時に実測幅を反映する
                                viewportWidth.value = Math.max(320, element.clientWidth);
                            }
                        }}
                        className="scrollbar-thin h-[calc(100%-40px)] overflow-auto"
                        onScroll={(event) => {
                            scrollLeft.value = event.currentTarget.scrollLeft;
                            viewportWidth.value = event.currentTarget.clientWidth;
                        }}
                        onWheel={(event) => {
                            if (event.ctrlKey === true || event.metaKey === true) {
                                event.preventDefault();
                                zoomBy(event.deltaY < 0 ? 12 : -12);
                            }
                        }}
                    >
                        <div style={{ width: timelineWidth.value + TRACK_HEADER_WIDTH }}>
                            {orderedSpeakers.value.map((speaker) => (
                                <TrackRow key={speaker.id} speaker={speaker} showSnackbar={showSnackbar} />
                            ))}
                        </div>
                    </div>
                </section>
            )}

            <Modal isOpen={isExportDialogOpen.value} onOpenChange={(open) => { isExportDialogOpen.value = open; }}>
                <ModalContent>
                    <ModalHeader>出力</ModalHeader>
                    <ModalBody>
                        <p className="text-sm leading-7 text-app-light">
                            プロジェクト JSON または話者ごとの FLAC を出力します。プロジェクトの上書き保存は右上の「プロジェクトを保存」から実行してください。
                        </p>
                        <div className="grid gap-3">
                            <Button variant="flat" startContent={<Icon icon="solar:download-bold" width={18} />} onPress={() => void exportProjectJSON(showSnackbar)}>
                                プロジェクト JSON を出力
                            </Button>
                            <Button variant="flat" isLoading={isExporting.value} isDisabled={isExporting.value} startContent={isExporting.value === true ? undefined : <Icon icon="solar:zip-file-bold" width={18} />} onPress={() => void exportSegmentZip(showSnackbar)}>
                                話者ごとの分割 FLAC を出力
                            </Button>
                            <Button variant="flat" isLoading={isExporting.value} isDisabled={isExporting.value} startContent={isExporting.value === true ? undefined : <Icon icon="solar:archive-bold" width={18} />} onPress={() => void exportConcatenatedZip(showSnackbar)}>
                                話者ごとの連結 FLAC を出力
                            </Button>
                        </div>
                    </ModalBody>
                    <ModalFooter>
                        <Button variant="flat" startContent={<Icon icon="solar:close-circle-bold" width={18} />} onPress={() => { isExportDialogOpen.value = false; }}>閉じる</Button>
                    </ModalFooter>
                </ModalContent>
            </Modal>

            <Modal isOpen={isReturnStartDialogOpen.value} onOpenChange={(open) => { isReturnStartDialogOpen.value = open; }}>
                <ModalContent>
                    <ModalHeader>開始画面に戻る</ModalHeader>
                    <ModalBody>
                        <p className="text-sm leading-7 text-app-light">
                            未保存のプロジェクト変更があります。開始画面に戻る前に保存するか、このまま変更を破棄してください。
                        </p>
                    </ModalBody>
                    <ModalFooter>
                        <Button variant="flat" startContent={<Icon icon="solar:close-circle-bold" width={18} />} onPress={() => { isReturnStartDialogOpen.value = false; }}>キャンセル</Button>
                        <Button variant="flat" startContent={isSaving.value === true ? undefined : <Icon icon="solar:diskette-bold" width={18} />} isLoading={isSaving.value} onPress={() => {
                            void saveProject(showSnackbar).then(() => {
                                if (isProjectDirty.value === false) {
                                    returnToStartScreen();
                                }
                            });
                        }}>保存して戻る</Button>
                        <Button color="danger" variant="flat" startContent={<Icon icon="solar:trash-bin-trash-bold" width={18} />} onPress={returnToStartScreen}>破棄して戻る</Button>
                    </ModalFooter>
                </ModalContent>
            </Modal>

            <Modal
                size="3xl"
                isDismissable={isPreprocessing.value === false}
                isKeyboardDismissDisabled={isPreprocessing.value}
                isOpen={isPreprocessDialogOpen.value}
                closeButton={(
                    <Button isIconOnly size="sm" variant="light" isDisabled={isPreprocessing.value} aria-label="閉じる" onPress={() => { isPreprocessDialogOpen.value = false; }}>
                        <Icon icon="solar:close-circle-bold" width={18} />
                    </Button>
                )}
                onOpenChange={(open) => {
                    if (isPreprocessing.value === true) {
                        return;
                    }
                    isPreprocessDialogOpen.value = open;
                }}
            >
                <ModalContent>
                    <ModalHeader>前処理ユーティリティ</ModalHeader>
                    <ModalBody>
                        <input
                            ref={preprocessInputRef}
                            aria-label="前処理音声ファイル入力"
                            type="file"
                            accept=".flac,.wav,.mp3"
                            disabled={isPreprocessing.value}
                            className="absolute h-px w-px opacity-0"
                            onChange={(event) => {
                                const file = event.target.files?.[0] ?? null;
                                if (file !== null) {
                                    selectPreprocessFile(file, showSnackbar);
                                }
                                event.currentTarget.value = '';
                            }}
                        />
                        <button
                            type="button"
                            disabled={isPreprocessing.value}
                            className={[
                                'flex min-h-48 flex-col items-center justify-center rounded-lg border border-dashed p-6 text-center transition',
                                isPreprocessing.value === true ? 'cursor-wait opacity-80' : '',
                                isPreprocessDropActive.value === true || preprocessFile.value !== null
                                    ? 'border-app-primary bg-app-primary/10 ring-1 ring-app-primary'
                                    : 'border-app-light bg-app-light/60',
                            ].join(' ')}
                            onClick={() => {
                                if (isPreprocessing.value === true) {
                                    return;
                                }
                                preprocessInputRef.current?.click();
                            }}
                            onDragOver={(event) => {
                                event.preventDefault();
                                event.stopPropagation();
                                if (isPreprocessing.value === true) {
                                    return;
                                }
                                isPreprocessDropActive.value = true;
                            }}
                            onDragLeave={(event) => {
                                event.stopPropagation();
                                if (isPreprocessing.value === true) {
                                    return;
                                }
                                isPreprocessDropActive.value = false;
                            }}
                            onDrop={(event) => {
                                event.preventDefault();
                                event.stopPropagation();
                                if (isPreprocessing.value === true) {
                                    return;
                                }
                                isPreprocessDropActive.value = false;
                                const file = Array.from(event.dataTransfer.files).find((item) => isSupportedAudioFile(item));
                                if (file !== undefined) {
                                    selectPreprocessFile(file, showSnackbar);
                                } else {
                                    showSnackbar('warning', '前処理する FLAC / WAV / MP3 ファイルをドロップしてください。');
                                }
                            }}
                        >
                            <Icon icon={preprocessFile.value === null ? 'solar:upload-bold' : 'solar:check-circle-bold'} width={42} className="text-app-primary" />
                            <div className="mt-4 text-lg font-bold">音声ファイルをドロップ</div>
                            <div className="mt-2 text-sm text-app-light">
                                {preprocessFile.value?.name ?? 'クリックして選択することもできます'}
                            </div>
                        </button>
                        <p className="text-sm leading-7 text-app-light">
                            FireRedVAD で発話区間を検出し、pyln で LUFS ノーマライズした FLAC を出力します。<br/>
                            長い無音は5秒へ短縮されます。
                        </p>
                    </ModalBody>
                    <ModalFooter>
                        <Button variant="flat" isDisabled={isPreprocessing.value} startContent={<Icon icon="solar:close-circle-bold" width={18} />} onPress={() => { isPreprocessDialogOpen.value = false; }}>閉じる</Button>
                        <Button color="primary" isLoading={isPreprocessing.value} isDisabled={isPreprocessing.value || preprocessFile.value === null} startContent={isPreprocessing.value === true ? undefined : <Icon icon="solar:download-bold" width={18} />} onPress={() => void runPreprocess(showSnackbar)}>FLAC を作成</Button>
                    </ModalFooter>
                </ModalContent>
            </Modal>

            <SpeakerDefinitionDialog
                isOpen={isSpeakerDialogOpen.value}
                onOpenChange={(open) => { isSpeakerDialogOpen.value = open; }}
                speakers={editingSpeakers.value}
                colorPresets={SPEAKER_COLOR_PRESETS}
                onSpeakersChange={(nextSpeakers) => { editingSpeakers.value = nextSpeakers; }}
                onApply={applySpeakerEdits}
            />

            {isLoadingProject.value === true && (
                <div className="fixed inset-0 z-40 flex items-center justify-center bg-app-dark/70 backdrop-blur">
                    <div className="flex items-center gap-3 rounded-lg border border-app-light bg-app-light px-6 py-5 shadow-card">
                        <Icon icon="solar:refresh-bold" width={28} className="shrink-0 animate-spin text-app-primary" />
                        <span>音声と FireRedVAD 結果を読み込んでいます</span>
                    </div>
                </div>
            )}
        </main>
    );
}
