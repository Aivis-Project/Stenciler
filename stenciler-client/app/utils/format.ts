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
