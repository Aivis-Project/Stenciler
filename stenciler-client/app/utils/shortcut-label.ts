/**
 * ツールチップやショートカット一覧向けの修飾キー表示ラベル。
 * 実際の keydown 判定 (event.metaKey / event.altKey) とは別で、ユーザー向け文言だけを担う
 */


/**
 * Mac 系 OS かどうかを userAgent から判定する
 * @returns Mac / iPhone / iPad と判定できる場合 true
 */
export function isMacPlatform(): boolean {
    if (typeof navigator === 'undefined') {
        return false;
    }
    return /Mac|iPhone|iPad/i.test(navigator.userAgent);
}


/**
 * Cmd / Ctrl の表示ラベルを OS に応じて返す
 * @returns Mac 系なら Cmd、それ以外は Ctrl
 */
export function getModKeyLabel(): 'Cmd' | 'Ctrl' {
    return isMacPlatform() === true ? 'Cmd' : 'Ctrl';
}


/**
 * Option / Alt の表示ラベルを OS に応じて返す
 * @returns Mac 系なら Option、それ以外は Alt
 */
export function getAltKeyLabel(): 'Option' | 'Alt' {
    return isMacPlatform() === true ? 'Option' : 'Alt';
}


/**
 * Delete / Del の表示ラベルを OS に応じて返す
 * @returns Mac 系なら Delete、それ以外は Del
 */
export function getDeleteKeyLabel(): 'Delete' | 'Del' {
    return isMacPlatform() === true ? 'Delete' : 'Del';
}


/**
 * キー配列を " + " で連結してショートカット表記にする
 * @param keys 左から順に並べるキー名 (修飾キー → 通常キー)
 * @returns 例: formatShortcut('Ctrl', 'Shift', 'Z') → 'Ctrl + Shift + Z'
 */
export function formatShortcut(...keys: string[]): string {
    return keys.join(' + ');
}


/**
 * 一時停止ショートカットのキー配列 (ショートカット一覧の kbd 表示用)
 * Mac でも Control + Space で統一 (Cmd + Space は Spotlight 検索のため使わない)
 * @returns ['Ctrl', 'Space']
 */
export function getPauseShortcutKeys(): readonly ['Ctrl', 'Space'] {
    return ['Ctrl', 'Space'];
}


/**
 * Alt/Option + Space 一時停止ショートカットのキー配列 (ショートカット一覧の kbd 表示用)
 * @returns [Option | Alt, 'Space']
 */
export function getAltPauseShortcutKeys(): readonly [ReturnType<typeof getAltKeyLabel>, 'Space'] {
    return [getAltKeyLabel(), 'Space'];
}


/**
 * 一時停止ショートカットの表示文言 (ツールチップ向け)
 * @returns Ctrl + Space / Alt/Option + Space 形式
 */
export function formatPauseShortcut(): string {
    return `${formatShortcut(...getPauseShortcutKeys())} / ${formatShortcut(...getAltPauseShortcutKeys())}`;
}
