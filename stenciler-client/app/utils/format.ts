/**
 * 秒数を `MM:SS.mmm` 形式に整形する。
 * タイムラインの再生位置表示で使う共通フォーマット
 */
export function formatTime(seconds: number): string {
    const totalMilliseconds = Math.max(0, Math.round(seconds * 1000));
    const minutes = Math.floor(totalMilliseconds / 60000);
    const restMilliseconds = totalMilliseconds - minutes * 60000;
    const secs = Math.floor(restMilliseconds / 1000);
    const millis = restMilliseconds - secs * 1000;
    return `${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(millis).padStart(3, '0')}`;
}


/**
 * 秒数を `0:10.000` のような時刻ラベル向け短形式に整形する。
 * ルーラーの目盛り表記に使う (現在は formatTime と同形式)
 */
export function formatRulerTime(seconds: number): string {
    return formatTime(seconds);
}


/**
 * ファイル名から拡張子を除いた "stem" 部分を取り出す。
 * 入力 "foo.bar.flac" → "foo.bar"
 */
export function fileStem(filename: string): string {
    return filename.replace(/\.[^.]+$/, '');
}


/**
 * 秒数を書き出しファイル名向けの `0m45.400s` 形式に整形する。
 * 分は 10 進の整数、秒は分内の位置を小数 3 桁 (ミリ秒精度) で表す
 *
 * @param seconds 秒数
 * @returns 例: `0m45.400s`, `2m05.500s`
 */
export function formatExportTimestamp(seconds: number): string {
    const totalMilliseconds = Math.max(0, Math.round(seconds * 1000));
    const minutes = Math.floor(totalMilliseconds / 60000);
    const restMilliseconds = totalMilliseconds - minutes * 60000;
    const secondsWithFraction = restMilliseconds / 1000;
    return `${minutes}m${secondsWithFraction.toFixed(3)}s`;
}


/**
 * 区間の尺を書き出しファイル名向けの `6.910s` 形式に整形する
 *
 * @param seconds 秒数
 * @returns 例: `6.910s`
 */
export function formatExportDuration(seconds: number): string {
    return `${Math.max(0, seconds).toFixed(3)}s`;
}


/**
 * 区間分割書き出し用の FLAC ファイル名を組み立てる。
 * 連番は書き出し先フォルダ内の通し番号、時刻は開始・終了・尺をすべて含める。
 * 他話者との被りがある区間は末尾に被り率を付け、フォルダ構造から切り離しても混入度合いが追えるようにする
 *
 * @param localIndex 話者ごとの 1 始まりの連番 (clean / overlapped とタグサブフォルダをまたいで共通)
 * @param startSec 区間開始秒
 * @param endSec 区間終了秒
 * @param overlapPercent 被り時間の割合 (1〜100 の整数)。被りなしは null
 * @returns 例: `0001_0m45.400s-0m52.310s_6.910s.flac`, `0002_1m02.000s-1m05.000s_3.000s_ovl8%.flac`
 */
export function buildSegmentExportFilename(
    localIndex: number,
    startSec: number,
    endSec: number,
    overlapPercent: number | null = null,
): string {
    const indexPart = String(localIndex).padStart(4, '0');
    const startPart = formatExportTimestamp(startSec);
    const endPart = formatExportTimestamp(endSec);
    const durationPart = formatExportDuration(endSec - startSec);
    const overlapPart = overlapPercent !== null ? `_ovl${overlapPercent}%` : '';
    return `${indexPart}_${startPart}-${endPart}_${durationPart}${overlapPart}.flac`;
}


/**
 * Export 用に話者名から安全なファイル名 stem を作る。
 * 記号や空白は `_` に置換し、空文字なら fallback を返す
 */
export function sanitizeExportFilenameStem(value: string, fallback: string): string {
    const normalizedStem = value
        .trim()
        .replace(/[\\/:*?"<>|]+/g, '_')
        .replace(/\s+/g, '_')
        .replace(/_+/g, '_')
        .replace(/^_+|_+$/g, '');

    // 話者名が記号だけの場合でも export 自体を続けられる名前を使う
    return normalizedStem.length > 0 ? normalizedStem : fallback;
}
