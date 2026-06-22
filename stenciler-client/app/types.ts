/**
 * Stenciler 全体で使う型定義。
 * 個別コンポーネントに散らさず、アプリ横断で意味を共有する型はここに集約する。
 */


/**
 * 同一話者の発話区間に紐づける任意ラベル。
 * 例: 「吐息」「エコー」「歌唱」など、同じ人物だが embedding 上同一判定しづらいものを別グループとして残す
 *
 * 設計意図: 表示名 (`name`) を rename しても既存リージョン参照が壊れないよう `id` と `name` を分離している
 * (話者と同じ思想)。タグごとの色やアイコンは持たない: 同一話者の中の枝分かれなので話者カラーを継承し、
 * 矩形左上のテキスト表示で識別する
 */
export type SpeakerTag = {
    id: string;
    name: string;
};

/**
 * 話者ひとり分の定義。
 * トラック表示・色・キー番号 (順序)・ソロ状態・任意タグ群を保持する。
 */
export type Speaker = {
    id: string;
    name: string;
    color: string;
    order: number;
    isSolo: boolean;
    /** 当該話者に紐づくタグ定義群。空配列はタグなしの話者 */
    tags: SpeakerTag[];
};

/**
 * 話者ごとの選択範囲 (リージョン)。
 * `id` はフロント内部での識別用で、JSON 書き出し時には捨てて再生成する。
 * `tagId` は当該話者のタグ ID 参照。`null` はタグなし (= 通常発話)
 */
export type Region = {
    id: string;
    speakerId: string;
    startSec: number;
    endSec: number;
    tagId: string | null;
};

/**
 * FireRedVAD で検出した発話区間。
 * スナップ吸着点と自動検出のセグメント候補の両方で使う。
 */
export type VADSegment = {
    startSec: number;
    endSec: number;
    confidence: number;
};

/**
 * エディタ UI の表示・操作設定 (プロジェクト JSON に保存する)
 */
export type ProjectEditorSettings = {
    pixelsPerSecond: number;
    trackHeight: number;
    playbackRate: number;
    isSnapEnabled: boolean;
};

/**
 * 保存される JSON プロジェクトのスキーマ。
 * version は将来の互換切り替えのために残し、現状は常に 1。
 */
export type ProjectFile = {
    version: 1;
    audioFileName: string;
    /** 保存時点の音声長 (秒)。旧形式 JSON では省略されている場合がある */
    durationSec?: number;
    speakers: Array<Pick<Speaker, 'id' | 'name' | 'color' | 'order' | 'tags'>>;
    regions: Array<Pick<Region, 'speakerId' | 'startSec' | 'endSec' | 'tagId'>>;
    /** FireRedVAD の結果キャッシュ (音声ファイルとの対応が変わらない前提で再利用) */
    vadSegments?: VADSegment[];
    /** タイムライン倍率・再生速度・スナップなどの UI 設定 */
    editorSettings?: ProjectEditorSettings;
};

/**
 * Undo/Redo に積むための状態スナップショット。
 * 履歴に積むのは speakers と regions だけで十分 (再生位置などは戻さない)
 */
export type HistorySnapshot = {
    speakers: Speaker[];
    regions: Region[];
};

/**
 * Push-to-talk 中の数字キーに対応するアクティブなリージョン情報。
 * キーが押されている間はこのレコードの startSec (押下開始位置) を anchor として endSec を更新し続ける
 */
export type ActiveKeyRegion = {
    speakerId: string;
    regionId: string;
    startSec: number;
};

/**
 * File System Access API のハンドル相当 (TypeScript 既定の型がブラウザ依存なので、最低限の形だけ自前定義)
 */
export type FileSystemFileHandleLike = {
    getFile: () => Promise<File>;
    createWritable: () => Promise<{
        write: (data: Blob | string) => Promise<void>;
        close: () => Promise<void>;
    }>;
};

/**
 * スタート画面でユーザーが選んだプロジェクト導線。
 * - none: まだ何も選んでいない
 * - new: 新規プロジェクトとして開始する
 * - existing: 既存 JSON を読み込んで開始する
 */
export type StartProjectMode = 'none' | 'new' | 'existing';

/**
 * リージョンを操作する際のドラッグ種別。
 * - create: トラック上の空白から新規ドラッグ作成
 * - move: 既存リージョンを掴んで左右に平行移動
 * - resize-left: 左端のつまみを掴んで開始秒だけ動かす
 * - resize-right: 右端のつまみを掴んで終端秒だけ動かす
 */
export type RegionDragMode = 'create' | 'move' | 'resize-left' | 'resize-right';

declare global {
    interface Window {
        chrome?: unknown;
        showOpenFilePicker?: (options?: unknown) => Promise<FileSystemFileHandleLike[]>;
        showSaveFilePicker?: (options?: unknown) => Promise<FileSystemFileHandleLike>;
    }
}
