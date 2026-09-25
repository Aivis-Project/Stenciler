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
 * 話者トラックの種別。
 * - normal: 特定の人物に帰属する通常の話者
 * - other: 「その他 (ガヤ・判別不能な音声)」トラック。誰の声か特定できない人声をまとめてマスクする
 *
 * 設計意図: 書き出しの clean / overlapped 自動分類は「音になっている人声がすべてマスクされている」ことを
 * 前提にするため、個別話者に分類できないガヤも 1 トラックでマスクする運用を機械可読にする。
 * other のリージョンはオーバーラップ判定には参加するが、書き出しフィルタの初期選択からは外れる
 */
export type SpeakerKind = 'normal' | 'other';

/**
 * リージョンの出自。
 * - manual: 人間が直接ドラッグ・Push-to-talk で作成した、またはそれに準ずる検収済みリージョン
 * - auto: 自動検出 (ClusterAPI) が提案したまま未編集のリージョン
 *
 * 設計意図: 自動検出のアルゴリズムを改良して再実行するたびに「これは自動のままかもしれない」と探しながら手で消す作業をなくすため、未検収の提案を機械的に判別できるようにする。
 * 移動・リサイズ・タグ変更・話者間移動のいずれかの編集を行うと、そのリージョンは 'manual' へ昇格する (=人間が確認して手を入れた=信頼できる、という意味の昇格)
 */
export type RegionOrigin = 'manual' | 'auto';

/**
 * 自動検出 (ClusterAPI) の分割照合まで行った提案区間の確信度。
 * - high: 通常の島単位割当、または分割照合で優勢話者が明確だった断片
 * - mid: 分割照合で境界を引いたが、スコアがやや拮抗していた断片 (要確認)
 * - low: 登録済みのどの話者とも違う声の塊に入った区間 (別の人の声かもしれないので、赤い枠で表示して聞き直してもらう)
 *
 * 設計意図: そのまま採用してよい提案と精密な検収が必要な提案を UI 上で見分けられるようにする。
 * 分割していない通常の提案は 'high' 扱いとし、手動リージョンにはそもそも trust を持たせない
 */
export type RegionTrust = 'high' | 'mid' | 'low';

/**
 * 話者ひとり分の定義。
 * トラック表示・色・キー番号 (順序)・ソロ状態・種別・任意タグ群を保持する。
 */
export type Speaker = {
    id: string;
    name: string;
    color: string;
    order: number;
    isSolo: boolean;
    /** 話者の種別 (通常 / その他・ガヤ)。旧形式 JSON では省略され normal 扱いになる */
    kind: SpeakerKind;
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
    /** リージョンの出自 (手動 / 自動検出のまま)。移動・リサイズ・タグ変更・話者変更で 'manual' へ昇格する */
    origin: RegionOrigin;
    /** 自動検出の分割照合による確信度。手動リージョンや分割していない通常提案には付与しない */
    trust?: RegionTrust;
};

/**
 * 発話検出器が識別する音響イベントの種別。
 * speech は発話、singing は歌唱、music は BGM や伴奏を表す
 */
export type AudioEventType = 'speech' | 'singing' | 'music';

/**
 * 発話検出器が検出した音響イベント区間。
 * スナップ吸着点と自動検出の区間候補の両方で使う。
 */
export type AudioEventSegment = {
    event: AudioEventType;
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
    /** kind は種別導入前の旧形式 JSON に存在しないため optional (欠落は normal として読む) */
    speakers: Array<Pick<Speaker, 'id' | 'name' | 'color' | 'order' | 'tags'> & { kind?: SpeakerKind }>;
    /** origin は出自管理導入前の旧形式 JSON に存在しないため optional (欠落は 'manual' として読む) */
    regions: Array<Pick<Region, 'speakerId' | 'startSec' | 'endSec' | 'tagId'> & { origin?: RegionOrigin; trust?: RegionTrust }>;
    /** 音響イベント検出の結果キャッシュ (音声ファイルとの対応が変わらない前提で再利用) */
    audioEventSegments?: AudioEventSegment[];
    /** audioEventSegments を作った検出規則の版。版の導入前に保存した JSON には存在しない (欠落は旧規則として読む) */
    detectionVersion?: number;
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
