import { Button, Modal, ModalBody, ModalContent, ModalFooter, ModalHeader } from '@heroui/react';
import { Icon } from '@iconify-icon/react';

import { isShortcutDialogOpen } from '~/stores/editor';
import { getAltKeyLabel, getAltPauseShortcutKeys, getDeleteKeyLabel, getModKeyLabel, getPauseShortcutKeys } from '~/utils/shortcut-label';


type ShortcutGroup = {
    title: string;
    rows: Array<{ keys: string[]; description: string }>;
};


/**
 * ショートカット一覧をグループ化して定義する。
 * Mac とそれ以外で修飾キーラベルを切り替える。
 */
function buildGroups(): ShortcutGroup[] {
    const modKey = getModKeyLabel();
    const altKey = getAltKeyLabel();
    const delKey = getDeleteKeyLabel();
    return [
        {
            title: '再生・停止',
            rows: [
                { keys: ['Space'], description: '再生 / 停止 (停止すると再生開始位置に戻る)' },
                { keys: [...getPauseShortcutKeys()], description: '一時停止 (位置はそのまま)' },
                { keys: [...getAltPauseShortcutKeys()], description: '一時停止 (位置はそのまま)' },
            ],
        },
        {
            title: 'シーク',
            rows: [
                { keys: ['←', '→'], description: '長押しで連続シーク (細かく位置を合わせやすい)' },
                { keys: [`${modKey}`, '←', '→'], description: '1秒シーク' },
                { keys: ['Shift', '←', '→'], description: '10秒シーク' },
                { keys: [`${altKey}`, '←', '→'], description: '30秒シーク' },
                { keys: [`${modKey}`, 'Shift', '←'], description: 'プロジェクト先頭へ移動' },
                { keys: [`${modKey}`, 'Shift', '→'], description: 'プロジェクト末尾へ移動' },
            ],
        },
        {
            title: '選択範囲の操作',
            rows: [
                { keys: ['1', '2', '3', '…'], description: '対応する話者の選択範囲を生成 (押下中は playhead に追従 / 離した時に確定。再生中・停止中どちらでも可)' },
                { keys: [delKey], description: '選択中の範囲を削除 (複数選択時は一括削除)' },
                { keys: [`${modKey}`, 'Backspace'], description: '選択中の範囲を削除 (Mac で Del キーがないとき)' },
                { keys: ['Shift', 'クリック'], description: '複数の選択範囲を追加 / 解除' },
                { keys: ['Shift', 'ドラッグ'], description: '矩形で選択範囲を一括選択 (角丸の選択枠)' },
                { keys: ['右クリック'], description: '選択範囲に対するメニューを表示 (タグ一括付与は同一話者のみ)' },
            ],
        },
        {
            title: 'ファイル・履歴',
            rows: [
                { keys: [`${modKey}`, 'S'], description: 'プロジェクト保存' },
                { keys: [`${modKey}`, 'Z'], description: '元に戻す (Undo)' },
                { keys: [`${modKey}`, 'Shift', 'Z'], description: 'やり直し (Redo)' },
            ],
        },
        {
            title: 'タイムライン操作',
            rows: [
                { keys: ['+ (Shift + ;)'], description: '横方向にズームイン' },
                { keys: ['+ (Shift + =)'], description: '横方向にズームイン' },
                { keys: ['-'], description: '横方向にズームアウト' },
                { keys: [`${modKey}`, 'ホイール'], description: 'マウスホイールでズーム (このとき縦スクロールは無効)' },
                { keys: ['ドラッグ'], description: 'トラック上をドラッグして選択範囲を作成' },
                { keys: ['つまみドラッグ'], description: '左右端をドラッグしてリージョンの長さを変更' },
                { keys: ['本体ドラッグ'], description: 'リージョン本体をドラッグして移動 (上下で別トラックへ移動可能)' },
            ],
        },
    ];
}


/**
 * ショートカット一覧ダイアログ。
 * 「話者設定」の隣のヘッダーボタンから開く
 */
/** @useSignals */
export default function ShortcutDialog() {
    const groups = buildGroups();

    return (
        <Modal
            size="3xl"
            isOpen={isShortcutDialogOpen.value}
            onOpenChange={(open) => { isShortcutDialogOpen.value = open; }}
            scrollBehavior="inside"
        >
            <ModalContent>
                <ModalHeader>
                    <div className="flex flex-col">
                        <span>キーボードショートカット一覧</span>
                        <span className="text-sm font-normal text-app-placeholder">
                            DAW に近い操作感覚で素早くアノテーションするためのキーボードショートカット一覧です
                        </span>
                    </div>
                </ModalHeader>
                <ModalBody>
                    <div className="flex flex-col gap-5">
                        {groups.map((group) => (
                            <div key={group.title}>
                                <h3 className="mb-2 text-sm font-bold text-app-primary">{group.title}</h3>
                                <div className="overflow-hidden rounded-lg border border-app">
                                    {group.rows.map((row, rowIndex) => (
                                        <div
                                            key={rowIndex}
                                            className={[
                                                'flex items-center gap-3 px-3 py-2 text-sm',
                                                rowIndex % 2 === 0 ? 'bg-app-light/40' : 'bg-app-light/15',
                                            ].join(' ')}
                                        >
                                            <div className="flex w-64 shrink-0 flex-wrap items-center gap-1">
                                                {row.keys.map((key, keyIndex) => (
                                                    <span key={keyIndex} className="flex items-center gap-1">
                                                        {keyIndex > 0 && <span className="text-app-placeholder">+</span>}
                                                        <kbd className="inline-flex h-6 min-w-[24px] items-center justify-center rounded-md border border-app bg-app-dark px-1.5 font-mono text-xs">
                                                            {key}
                                                        </kbd>
                                                    </span>
                                                ))}
                                            </div>
                                            <span className="text-app-light">{row.description}</span>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        ))}
                    </div>
                </ModalBody>
                <ModalFooter>
                    <Button
                        color="primary"
                        startContent={<Icon icon="solar:check-circle-bold" width={18} />}
                        onPress={() => { isShortcutDialogOpen.value = false; }}
                    >閉じる</Button>
                </ModalFooter>
            </ModalContent>
        </Modal>
    );
}
