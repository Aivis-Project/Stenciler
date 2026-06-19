import { isAxiosError } from 'axios';


/**
 * File System Access API キャンセル時の AbortError を判定する。
 * ピッカー閉じはエラーではないのでログ・通知の対象から外す
 */
export function isPickerAbortError(error: unknown): boolean {
    return error instanceof DOMException && error.name === 'AbortError';
}


/**
 * API 由来エラーかどうかを判定する。
 * API 失敗は Axios interceptor で集約処理するため、ローカル処理失敗だけをコンポーネント側で通知する
 */
export function shouldShowLocalFileError(error: unknown): boolean {
    return isAxiosError(error) === false;
}


/**
 * Stenciler が読み込みを許可する拡張子か。
 * サーバー側の soundfile が確実に読める形式だけを入口で許可する
 */
export function isSupportedAudioFile(file: File): boolean {
    return /\.(flac|wav|mp3)$/i.test(file.name);
}


/**
 * Blob をローカルにダウンロードさせる。
 * File System Access API が使えない環境のフォールバック用
 */
export function downloadBlob(blob: Blob, filename: string): void {
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    URL.revokeObjectURL(url);
}


/**
 * OpenAPI 自動生成クライアントが File を受け付ける形に型キャストする。
 *
 * 設計意図: FastAPI / Pydantic の OpenAPI 3.1 では multipart のバイナリが
 * `contentMediaType` 付きの string として表現される。生成クライアントの型は
 * string だが、実行時には Blob/File を FormData に詰めて送れるので、
 * 安全な範囲で型だけ騙す
 */
export function castUploadFile(file: File): string {
    return file as unknown as string;
}
