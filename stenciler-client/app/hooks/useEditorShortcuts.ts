import { useEffect } from 'react';

import { MIN_PIXELS_PER_SECOND, MAX_PIXELS_PER_SECOND } from '~/constants';
import { useSnackbar } from '~/contexts/snackbar';
import {
    activeKeyRegions,
    isEditorReady,
    isExportDialogOpen,
    isPreprocessDialogOpen,
    isReturnStartDialogOpen,
    isSpeakerDialogOpen,
    pixelsPerSecond,
} from '~/stores/editor';
import { redo, undo } from '~/utils/history';
import { pausePlayback, togglePlayStop } from '~/utils/playback';
import { saveProject } from '~/utils/project';
import { beginPushToTalk, deleteSelectedRegion, endPushToTalk } from '~/utils/regions';


/**
 * グローバルなキーボードショートカットを登録する。
 *
 * - Space: 再生 / 停止 (DAW 流: 停止すると再生開始位置に戻る)
 * - Ctrl/Cmd + Space: 一時停止 (シーク位置はそのまま)
 * - Ctrl/Cmd + Z / Shift + Z: Undo / Redo
 * - Ctrl/Cmd + S: 保存
 * - Delete / Backspace: 選択中リージョンを削除
 * - +/-: 水平方向ズーム
 * - 数字キー 1-9: Push-to-talk 開始 (押下中) / 終了 (離した時)
 *
 * 設計意図: モーダル表示中は背景のショートカットを無効にする。
 * 入力欄にフォーカスがある間も無効化 (ただし Push-to-talk 用の数字キーは終了処理だけは流す)
 */
export function useEditorShortcuts(): void {
    const { show: showSnackbar } = useSnackbar();

    useEffect(() => {
        const isAnyModalOpen = (): boolean => (
            isSpeakerDialogOpen.value === true
            || isPreprocessDialogOpen.value === true
            || isExportDialogOpen.value === true
            || isReturnStartDialogOpen.value === true
        );

        const isEditableShortcutTarget = (target: EventTarget | null): boolean => {
            if (target instanceof HTMLElement === false) {
                return false;
            }
            // フォーム部品や contenteditable へのキーは本来の操作に流す
            if (target.closest('button, a[href], [role="button"], [role="menuitem"], [role="switch"]') !== null) {
                return true;
            }
            if (target.closest('[contenteditable=""], [contenteditable="true"]') !== null) {
                return true;
            }
            return target instanceof HTMLInputElement
                || target instanceof HTMLTextAreaElement
                || target instanceof HTMLSelectElement;
        };

        const zoomBy = (delta: number): void => {
            const next = Math.min(MAX_PIXELS_PER_SECOND, Math.max(MIN_PIXELS_PER_SECOND, pixelsPerSecond.value + delta));
            pixelsPerSecond.value = next;
        };

        const onKeyDown = (event: KeyboardEvent) => {
            if (isAnyModalOpen() === true) {
                return;
            }
            const isMeta = event.ctrlKey || event.metaKey;
            const isEditableTarget = isEditableShortcutTarget(event.target);
            if (isEditableTarget === true && event.key !== 'Escape') {
                return;
            }
            // 開始画面ではエディタ向けショートカットは無効
            if (isEditorReady.value === false) {
                return;
            }

            // ***** 再生・停止系 *****
            if (event.code === 'Space' && isMeta === true) {
                event.preventDefault();
                pausePlayback();
                return;
            }
            if (event.code === 'Space') {
                event.preventDefault();
                togglePlayStop();
                return;
            }

            // ***** ファイル系 *****
            if (isMeta === true && event.key.toLowerCase() === 's') {
                event.preventDefault();
                void saveProject(showSnackbar);
                return;
            }
            if (isMeta === true && event.shiftKey === true && event.key.toLowerCase() === 'z') {
                event.preventDefault();
                redo();
                return;
            }
            if (isMeta === true && event.key.toLowerCase() === 'z') {
                event.preventDefault();
                undo();
                return;
            }

            // ***** 編集系 *****
            if (event.key === 'Delete' || event.key === 'Backspace') {
                event.preventDefault();
                deleteSelectedRegion();
                return;
            }
            if (event.key === '+' || event.key === '=') {
                zoomBy(12);
                return;
            }
            if (event.key === '-') {
                zoomBy(-12);
                return;
            }

            // ***** Push-to-talk *****
            if (event.repeat === true) {
                // 数字キー長押し中の OS リピートは無視 (押下開始時に1度だけ反応すれば良い)
                return;
            }
            if (/^[1-9]$/.test(event.key)) {
                beginPushToTalk(event.key);
            }
        };

        const onKeyUp = (event: KeyboardEvent) => {
            // モーダル中でも、開く直前から押されていた push-to-talk だけは取り残さない
            if (isAnyModalOpen() === true) {
                if (/^[1-9]$/.test(event.key) && activeKeyRegions.value[event.key] !== undefined) {
                    endPushToTalk(event.key);
                }
                return;
            }
            if (isEditableShortcutTarget(event.target) === true) {
                return;
            }
            if (/^[1-9]$/.test(event.key)) {
                endPushToTalk(event.key);
            }
        };

        window.addEventListener('keydown', onKeyDown);
        window.addEventListener('keyup', onKeyUp);
        return () => {
            window.removeEventListener('keydown', onKeyDown);
            window.removeEventListener('keyup', onKeyUp);
        };
    }, [showSnackbar]);
}
