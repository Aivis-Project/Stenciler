import { computed, signal } from '@preact/signals-react';

import {
    createDefaultSpeakers,
    DEFAULT_IS_SNAP_ENABLED,
    DEFAULT_PIXELS_PER_SECOND,
    DEFAULT_PLAYBACK_RATE,
    DEFAULT_TRACK_HEIGHT,
    TRACK_HEADER_WIDTH,
} from '~/constants';

import type {
    ActiveKeyRegion,
    FileSystemFileHandleLike,
    HistorySnapshot,
    ProjectFile,
    Region,
    Speaker,
    StartProjectMode,
    AudioEventSegment,
} from '~/types';


/**
 * Stenciler エディタの状態を持つ signals。
 * stores/ にひとまとめにして、コンポーネントは ここを購読するだけにする。
 *
 * 設計意図: グローバルストアに置くのは「コンポーネント横断で読み書きされる状態のみ」。
 * 個別コンポーネントだけが使う状態はそのコンポーネント側で signal を直接持つ。
 */


// ***** 環境・ブラウザ判定 *****

/** Chromium 系 (Chrome / Edge) かどうか。非対応ブラウザは UA で弾く */
export const isChromiumSupported = signal(true);

// ***** スタート画面のドラッグ&ドロップ状態 *****

/** スタート画面に対してファイルが今ドラッグされているか */
export const isStartDropActive = signal(false);

/** 前処理ダイアログ内にファイルが今ドラッグされているか */
export const isPreprocessDropActive = signal(false);

// ***** ダイアログ開閉 *****

/** 前処理ユーティリティダイアログを開いているか */
export const isPreprocessDialogOpen = signal(false);

/** 話者設定ダイアログを開いているか */
export const isSpeakerDialogOpen = signal(false);

/** 開始画面に戻る確認ダイアログを開いているか (未保存変更がある場合だけ表示) */
export const isReturnStartDialogOpen = signal(false);

/** ショートカット一覧ダイアログを開いているか */
export const isShortcutDialogOpen = signal(false);

/** 何らかのリージョン/ハンドル操作のドラッグ中フラグ (グローバルカーソルを変えるのに使う) */
export const draggingCursor = signal<'none' | 'grabbing' | 'ew-resize'>('none');

/** トラック空白上で新規リージョンを引いている最中の中間状態 (mousedown 〜 mouseup 間) */
export const inflightRegion = signal<{
    speakerId: string;
    startSec: number;
    endSec: number;
} | null>(null);

/** リージョン右クリックメニューが開いているか (TrackRow がポインタ操作を無視するために購読) */
export const isRegionContextMenuOpen = signal(false);

// ***** 進行中フラグ *****

/** 出力 (zip 生成 + FLAC エンコード) 実行中か */
export const isExporting = signal(false);

/**
 * 書き出しの進み具合。書き出し中でなければ null。
 * percent は整数に丸め、細かな更新で書き出しダイアログを再描画し続けないようにする
 */
export const exportProgress = signal<{ phase: 'encode' | 'archive'; percent: number } | null>(null);

/** 前処理 API 実行中か */
export const isPreprocessing = signal(false);

/** エディタ起動時の音声デコードと音響イベント検出の実行中か */
export const isLoadingProject = signal(false);

/**
 * エディタ起動時の読み込みの進み具合。読み込み中でなければ null。
 * decode は音声のデコード、detect はサーバーでの発話と歌唱・音楽の検出を表す。
 * percent は整数に丸めた割合で、全体量が分からない段階では null
 */
export const loadingProgress = signal<{ phase: 'decode' | 'detect'; percent: number | null } | null>(null);

/** プロジェクト JSON の保存中か */
export const isSaving = signal(false);

/** プロジェクトに保存されていない変更があるか */
export const isProjectDirty = signal(false);

/** 自動検出 (全話者の提案をまとめて取り直す) を実行中か */
export const isClustering = signal(false);

// ***** 再生関連 *****

/** 再生中か (= AudioBufferSourceNode が動いているか) */
export const isPlaying = signal(false);

/** 一時停止中か (停止していて、シーク位置を維持している状態) */
export const isPaused = signal(false);

/** 再生開始時にシーク位置を保存する地点 (DAW の Stop は再生開始時の位置に戻る) */
export const playbackStartSec = signal(0);

/** スナップ機能を有効にしているか */
export const isSnapEnabled = signal(DEFAULT_IS_SNAP_ENABLED);

/** 音声再生速度 (1.0 = 等倍速。Web Audio の playbackRate にそのまま渡す) */
export const playbackRate = signal(DEFAULT_PLAYBACK_RATE);

// ***** 音声ファイル・プロジェクトファイル *****

/** 現在エディタが開いている音声ファイル */
export const audioFile = signal<File | null>(null);

/** その音声ファイルの File System Access API ハンドル (D&D 等で開いた場合は null) */
export const audioFileHandle = signal<FileSystemFileHandleLike | null>(null);

/** 現在エディタが上書き保存先にしているプロジェクトファイルのハンドル */
export const projectFileHandle = signal<FileSystemFileHandleLike | null>(null);

/** プロジェクトファイル名 (保存ダイアログのデフォルト名) */
export const projectFileName = signal('');

// ***** スタート画面の選択状態 *****

/** スタート画面で「これでエディタを開く」と選んだ音声ファイル */
export const startAudioFile = signal<File | null>(null);

/** その音声ファイルのハンドル */
export const startAudioFileHandle = signal<FileSystemFileHandleLike | null>(null);

/** スタート画面で選んだプロジェクト導線 (新規 / 既存 / 未選択) */
export const startProjectMode = signal<StartProjectMode>('none');

/** 既存プロジェクトを選んだ場合のファイル */
export const startProjectFile = signal<File | null>(null);

/** そのプロジェクトファイルのハンドル */
export const startProjectFileHandle = signal<FileSystemFileHandleLike | null>(null);

/** 既存プロジェクトを選んだ場合の解析済みデータ */
export const startProjectData = signal<ProjectFile | null>(null);

// ***** 音声バッファと AudioContext *****

/** デコード済み AudioBuffer (波形描画と再生の元データ) */
export const audioBufferSignal = signal<AudioBuffer | null>(null);

/** 単一の AudioContext を使い回す (毎回作ると mobile Safari 等で爆発する) */
export const audioContextSignal = signal<AudioContext | null>(null);

/** 現在再生中の AudioBufferSourceNode。停止時に null に戻す */
export const audioSourceSignal = signal<AudioBufferSourceNode | null>(null);

/** 現在再生中の GainNode (ソロ再生のマスクをかける用) */
export const audioGainSignal = signal<GainNode | null>(null);

/** Web Audio 上で start() を呼び出した瞬間の context.currentTime。再生中に速度を変更したら、その瞬間の時刻で更新する */
export const playbackStartedAt = signal(0);

/** start() に渡した再生開始オフセット (秒)。再生中に速度を変更したら、その瞬間に source が読んでいた位置で更新する */
export const playbackOffsetSec = signal(0);

/** UI 上のプレイヘッド位置 (秒)。再生中は rAF で常時更新される */
export const playheadSec = signal(0);

// ***** タイムライン表示 *****

/** タイムライン全体の左スクロール位置 (px) */
export const scrollLeft = signal(0);

/** スクロールコンテナの可視幅 (px) */
export const viewportWidth = signal(1024);

/** トラック1行の高さ (px) */
export const trackHeight = signal(DEFAULT_TRACK_HEIGHT);

/** ズーム値: 1秒あたり何ピクセル幅で描画するか */
export const pixelsPerSecond = signal(DEFAULT_PIXELS_PER_SECOND);

// ***** 話者・リージョン・音響イベント *****

/** 話者一覧 */
export const speakers = signal<Speaker[]>(createDefaultSpeakers());

/** リージョン一覧 (時系列ソートはしない、必要な箇所で都度行う) */
export const regions = signal<Region[]>([]);

/** 発話検出器が検出した音響イベント区間 (発話・歌唱・音楽) */
export const audioEventSegments = signal<AudioEventSegment[]>([]);

/** 現在選択中のリージョン ID 群 (Delete キー削除・右クリック一括操作・Shift 複数選択の対象) */
export const selectedRegionIds = signal<ReadonlySet<string>>(new Set());

/**
 * 矩形選択 (Shift + ドラッグ) のドラッグ中プレビュー用バウンディングボックス。
 * マウスを離した時点で null に戻し、選択状態は selectedRegionIds のみで表現する
 */
export const marqueeBounds = signal<{
    leftPx: number;
    topPx: number;
    widthPx: number;
    heightPx: number;
} | null>(null);

/** Shift + ドラッグによる矩形選択を引いている最中か (トラック側の新規作成ドラッグと競合させない) */
export const isMarqueeSelecting = signal(false);

// ***** 履歴 (Undo / Redo) *****

/** Undo スタック (積まれた snapshot に戻る) */
export const historyUndoStack = signal<HistorySnapshot[]>([]);

/** Redo スタック (Undo で押し戻したぶんを積む) */
export const historyRedoStack = signal<HistorySnapshot[]>([]);

// ***** Push-to-talk *****

/** 数字キー長押し中のリージョン情報 (キーごと) */
export const activeKeyRegions = signal<Record<string, ActiveKeyRegion>>({});

// ***** 話者設定ダイアログの編集状態 *****

/** 話者設定ダイアログを開いている間の編集中スナップショット */
export const editingSpeakers = signal<Speaker[]>(createDefaultSpeakers());

// ***** 音声書き出しダイアログ *****

/** 音声書き出しダイアログを開いているか */
export const isExportDialogOpen = signal(false);

// ***** 前処理ダイアログ *****

/** 前処理ダイアログ内で選択された対象ファイル */
export const preprocessFile = signal<File | null>(null);

// ***** 派生 (computed) *****

/** order 順に並べた話者リスト (UI 表示順) */
export const orderedSpeakers = computed(() => [...speakers.value].sort((a, b) => a.order - b.order));

/** 音声の総再生時間 (秒) */
export const durationSec = computed(() => audioBufferSignal.value?.duration ?? 0);

/** タイムライン全体の論理幅 (= duration × pixelsPerSecond)。最低でも viewport 幅を確保する */
export const timelineWidth = computed(() => Math.max(viewportWidth.value, durationSec.value * pixelsPerSecond.value));

/** タイムライン Canvas の物理描画幅 (ヘッダーの分は差し引く) */
export const timelineCanvasWidth = computed(() => Math.max(320, viewportWidth.value - TRACK_HEADER_WIDTH));

/** エディタが操作可能な状態か (= 音声バッファが読み込まれているか) */
export const isEditorReady = computed(() => audioBufferSignal.value !== null && audioFile.value !== null);

/** スタート画面で『エディタを開始』が押せる条件を満たしているか */
export const canStartEditor = computed(() => (
    startAudioFile.value !== null && (startProjectMode.value === 'new' || startProjectData.value !== null)
));

/** ソロが ON になっている話者 ID の集合 */
export const soloSpeakerIds = computed(() => (
    new Set(speakers.value.filter((speaker) => speaker.isSolo).map((speaker) => speaker.id))
));

/**
 * ソロ再生時に「鳴らす」マスク区間。
 * ソロ ON の話者の選択範囲を OR 結合した区間群を返す (重複は時系列順にマージ)
 */
export const activeMaskRegions = computed(() => {
    const soloIds = soloSpeakerIds.value;
    if (soloIds.size === 0) {
        return [];
    }

    // 時刻順にソートしてから順に走査し、重なっている区間を結合してミュート点の衝突をなくす
    const sortedMasks = regions.value
        .filter((region) => soloIds.has(region.speakerId))
        .map((region) => ({ startSec: region.startSec, endSec: region.endSec }))
        .sort((a, b) => a.startSec - b.startSec);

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
