import type { Speaker } from '~/types';


/**
 * 起動直後に並んでいる既定の話者セット。
 * UI 上で何も読み込まれていないときの「最低3人」を最初から並べておく
 */
export const DEFAULT_SPEAKERS: Speaker[] = [
    { id: 'speaker1', name: '話者A', color: '#41A2EC', order: 0, isSolo: false },
    { id: 'speaker2', name: '話者B', color: '#F5A623', order: 1, isSolo: false },
    { id: 'speaker3', name: '話者C', color: '#FBEEEA', order: 2, isSolo: false },
];

/**
 * 話者カラーピッカーで提示する標準色。
 * トラックの視認性とコントラストを意識して、彩度の高い 6色を用意している
 */
export const SPEAKER_COLOR_PRESETS = ['#41A2EC', '#F5A623', '#FBEEEA', '#48C78E', '#F14668', '#B47CFF'];

/** トラック左側の固定ヘッダー (話者名・ソロ・自動検出) の幅 */
export const TRACK_HEADER_WIDTH = 188;

/** 起動時のトラック高さ (DAW 風に少し縦に余裕を持たせる) */
export const DEFAULT_TRACK_HEIGHT = 118;

/** ユーザーが縮められる下限 */
export const MIN_TRACK_HEIGHT = 84;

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
export const DEFAULT_PIXELS_PER_SECOND = 48;

/** 再生速度スライダーの下限 (0.5 倍速) */
export const MIN_PLAYBACK_RATE = 0.5;

/** 再生速度スライダーの上限 (2 倍速) */
export const MAX_PLAYBACK_RATE = 2;

/** 起動時の再生速度 */
export const DEFAULT_PLAYBACK_RATE = 1;

/** リージョンを「リサイズ可能」と判定する端からの距離 (px) */
export const REGION_EDGE_GRAB_PX = 8;

/** リージョンの最小長さ (秒)。これより短いと作成・保存しない */
export const REGION_MIN_LENGTH_SEC = 0.04;

/** スナップが効く距離の最小値 (秒)。ズーム拡大時に意図しない吸着を防ぐ下限 */
export const SNAP_MIN_THRESHOLD_SEC = 0.03;

/** ページめくり後に playhead を置く、可視タイムライン左端からの距離 (可視幅に対する比率) */
export const SCROLL_PAGE_START_OFFSET_RATIO = 0.1;

/** 左右矢印キーを短く押したときの移動量 (タイムライン上の px 換算)。ズームに応じて秒数に変換する */
export const ARROW_TAP_SEEK_PX = 4;

/** 左右矢印キー長押し時の連続シーク速度 (秒 / 秒) */
export const ARROW_HOLD_SEEK_SPEED_SEC_PER_SEC = 0.35;

/** 通常 Snackbar の自動非表示までの秒数 */
export const DEFAULT_SNACKBAR_TIMEOUT_SEC = 5;

/** 前処理完了 Snackbar の自動非表示までの秒数 (ダウンロード後の案内を長めに残す) */
export const PREPROCESS_SUCCESS_SNACKBAR_TIMEOUT_SEC = 60;
