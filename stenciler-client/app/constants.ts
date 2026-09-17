import Utils from '~/utils';

import type { Speaker } from '~/types';


/**
 * 起動直後に並んでいる既定の話者セットを生成する。
 * UI 上で何も読み込まれていないときの「最低3人」を最初から並べておく。
 *
 * 設計意図: ID は呼び出しごとに新規 UUID を発番する。
 * re-mount や再起動で値が変わっても、ロード済みプロジェクト JSON 側の
 * speakerId 参照はファイル内の話者定義と照合するので壊れない。
 *
 * @returns 既定の話者 3 人分の `Speaker` 配列 (タグは空、順序は 0,1,2)
 */
export function createDefaultSpeakers(): Speaker[] {
    return [
        { id: `speaker-${Utils.createUUID()}`, name: '話者A', color: '#41A2EC', order: 0, isSolo: false, kind: 'normal', tags: [] },
        { id: `speaker-${Utils.createUUID()}`, name: '話者B', color: '#F5A623', order: 1, isSolo: false, kind: 'normal', tags: [] },
        { id: `speaker-${Utils.createUUID()}`, name: '話者C', color: '#FBEEEA', order: 2, isSolo: false, kind: 'normal', tags: [] },
    ];
}

/**
 * 話者カラーピッカーで提示する標準色。
 * トラックの視認性とコントラストを意識して、彩度の高い6色を用意している。
 */
export const SPEAKER_COLOR_PRESETS = ['#41A2EC', '#F5A623', '#FBEEEA', '#48C78E', '#F14668', '#B47CFF'];

/**
 * 音響イベント検出の規則の版。
 * 検出器の設定や後処理 (短い歌唱・音楽の除外、発話の先頭と終端の伸長など) を変えたら 1 つ増やす。
 * プロジェクト JSON に保存された検出結果はこの版と一致するときだけ再利用し、違えば検出を再実行して新しい規則の結果へ置き換える
 */
export const AUDIO_EVENT_DETECTION_VERSION = 2;

/** トラック左側の固定ヘッダー (話者名・ソロ・自動検出) の幅 */
export const TRACK_HEADER_WIDTH = 188;

/** 起動時のトラック高さ (DAW 風に少し縦に余裕を持たせる) */
export const DEFAULT_TRACK_HEIGHT = 88;

/** ユーザーが縮められる下限 */
export const MIN_TRACK_HEIGHT = 80;

/** ユーザーが広げられる上限 */
export const MAX_TRACK_HEIGHT = 220;

/** 上部ヘッダー (再生コントロール等) の高さ */
export const TOOLBAR_HEIGHT = 72;

/** タイムラインルーラー (時刻表示) の高さ */
export const RULER_HEIGHT = 28;

/** ズームの下限 (1秒あたり何ピクセル分の幅で描くか) */
export const MIN_PIXELS_PER_SECOND = 8;

/** ズームの上限 */
export const MAX_PIXELS_PER_SECOND = 400;

/** 起動時のズーム値 */
export const DEFAULT_PIXELS_PER_SECOND = 40;

/** 再生速度スライダーの下限 (0.5 倍速) */
export const MIN_PLAYBACK_RATE = 0.5;

/** 再生速度スライダーの上限 (2 倍速) */
export const MAX_PLAYBACK_RATE = 2;

/** 起動時の再生速度 */
export const DEFAULT_PLAYBACK_RATE = 1;

/** 起動時のスナップ ON/OFF */
export const DEFAULT_IS_SNAP_ENABLED = true;

/** リージョンを「リサイズ可能」と判定する端からの距離 (px) */
export const REGION_EDGE_GRAB_PX = 8;

/** リージョンの最小長さ (秒)。これより短いと作成・保存しない */
export const REGION_MIN_LENGTH_SEC = 0.04;

/**
 * 区間分割 (既定) で、同一話者・同一タグの隣接区間を 1 ファイルにまとめる最大ギャップ (秒)。
 * この秒数以下の無音区間なら「誤分割された 1 発話」とみなし、区間間に同長の無音を挿入して連結する
 */
export const EXPORT_ADJACENT_MERGE_MAX_GAP_SEC = 0.5;

/** 話者ごと連結で、別発話ブロック同士をつなぐときに挿入する無音 (秒) */
export const EXPORT_CONCATENATED_BETWEEN_UTTERANCE_SILENCE_SEC = 1.5;

/** スナップが効く距離の最小値 (秒)。ズーム拡大時に意図しない吸着を防ぐ下限 */
export const SNAP_MIN_THRESHOLD_SEC = 0.03;

/** ページめくり後に playhead を置く、可視タイムライン左端からの距離 (可視幅に対する比率) */
export const SCROLL_PAGE_START_OFFSET_RATIO = 0.1;

/** 左右矢印キー長押し時の連続シーク速度 (秒 / 秒) */
export const ARROW_HOLD_SEEK_SPEED_SEC_PER_SEC = 2.0;

/** 通常 Snackbar の自動非表示までの秒数 */
export const DEFAULT_SNACKBAR_TIMEOUT_SEC = 5;

/** 前処理完了 Snackbar の自動非表示までの秒数 (ダウンロード後の案内を長めに残す) */
export const PREPROCESS_SUCCESS_SNACKBAR_TIMEOUT_SEC = 60;
