import { nanoid } from 'nanoid';


/**
 * 共通ユーティリティ
 */
export default class Utils {

    /**
     * File System Access API のファイル読み込みが使えるか
     * API が存在するだけでは足りず、Secure Context (HTTPS / localhost) も必要
     * @returns ファイルピッカー API を呼び出せる場合は true
     */
    static canUseOpenFilePicker(): boolean {
        return typeof window !== 'undefined'
            && window.isSecureContext === true
            && typeof window.showOpenFilePicker === 'function';
    }

    /**
     * File System Access API のファイル保存が使えるか
     * @returns 保存先ピッカー API を呼び出せる場合は true
     */
    static canUseSaveFilePicker(): boolean {
        return typeof window !== 'undefined'
            && window.isSecureContext === true
            && typeof window.showSaveFilePicker === 'function';
    }

    /**
     * RFC 4122 形式の UUID を生成する
     * Secure Context では crypto.randomUUID() を、HTTP などでは getRandomValues ベースのフォールバックを使う
     * @returns 一意な UUID 文字列
     */
    static createUUID(): string {
        if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
            return crypto.randomUUID();
        }

        // crypto.getRandomValues は Secure Context 外でも利用できる
        if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
            const bytes = new Uint8Array(16);
            crypto.getRandomValues(bytes);
            bytes[6] = (bytes[6] & 0x0f) | 0x40;
            bytes[8] = (bytes[8] & 0x3f) | 0x80;
            const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
            return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
        }

        return nanoid();
    }

    /**
     * async/await でスリープ的なもの
     * @param seconds 待機する秒数 (ミリ秒単位ではないので注意)
     * @returns Promise を返すので、await sleep(1); のように使う
     */
    static async sleep(seconds: number): Promise<void> {
        return await new Promise(resolve => setTimeout(resolve, seconds * 1000));
    }

    /**
     * signal の変更を画面へ一度描画してから、時間のかかる同期処理を始める。
     * 最初のフレームで描画を予約し、次のフレームまで待つことで、操作ボタンのローディング状態を利用者が確認できる
     * @returns ブラウザが少なくとも 1 フレーム描画した後に resolve される Promise
     */
    static async waitForNextPaint(): Promise<void> {
        await new Promise<void>((resolve) => {
            requestAnimationFrame(() => {
                requestAnimationFrame(() => resolve());
            });
        });
    }
}
