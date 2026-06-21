import { useEffect } from 'react';

import { MAX_PIXELS_PER_SECOND, MIN_PIXELS_PER_SECOND } from '~/constants';
import { useSnackbar } from '~/contexts/snackbar';
import {
    activeKeyRegions,
    isEditorReady,
    isExportDialogOpen,
    isPreprocessDialogOpen,
    isReturnStartDialogOpen,
    isShortcutDialogOpen,
    isSpeakerDialogOpen,
    pixelsPerSecond,
    playheadSec,
} from '~/stores/editor';
import { redo, undo } from '~/utils/history';
import { pausePlayback, seek, seekToProjectEnd, seekToProjectStart, togglePlayStop } from '~/utils/playback';
import { saveProject } from '~/utils/project';
import { beginPushToTalk, deleteSelectedRegion, endPushToTalk } from '~/utils/regions';


/**
 * グローバルなキーボードショートカットを登録する。
 *
 * - Space: 再生 / 停止 (DAW 流: 停止すると再生開始位置に戻る)
 * - Ctrl/Cmd + Space: 一時停止 (シーク位置はそのまま)
 * - Ctrl/Cmd + Z / Shift + Z: Undo / Redo
 * - Ctrl/Cmd + S: 保存
 * - Delete / (Ctrl/Cmd +) Backspace: 選択中リージョンを削除
 * - 矢印 ← / →: 1秒シーク
 *   + Ctrl/Cmd: 5秒、+ Shift: 10秒、+ Alt/Option: 30秒
 * - +/-: 水平方向ズーム
 * - 数字キー 1-9: Push-to-talk 開始 (押下中) / 終了 (離した時)
 *
 * 設計意図:
 *  - モーダル表示中は背景のショートカットを無効。
 *  - <input>/<textarea> 等の編集要素にフォーカスがあるときも本来の編集を優先する。
 *  - ただし「リージョン (button) にフォーカスがあるときの Delete/Backspace」は
 *    削除として扱う (リージョン選択 → そのまま削除キーで消したい)。
 */
export function useEditorShortcuts(): void {
    const { show: showSnackbar } = useSnackbar();

    useEffect(() => {
        const isAnyModalOpen = (): boolean => (
            isSpeakerDialogOpen.value === true
            || isPreprocessDialogOpen.value === true
            || isExportDialogOpen.value === true
            || isReturnStartDialogOpen.value === true
            || isShortcutDialogOpen.value === true
        );

        const isTextEntryTarget = (target: EventTarget | null): boolean => {
            // 純粋な入力系 (テキスト入力・テキストエリア・編集可能要素) のときだけショートカットを譲る
            if (target instanceof HTMLElement === false) {
                return false;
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

        const seekRelative = (deltaSec: number): void => {
            seek(Math.max(0, playheadSec.value + deltaSec));
        };

        const getDigitKey = (event: KeyboardEvent): string | null => {
            const codeMatch = event.code.match(/^Digit([1-9])$/);
            if (codeMatch !== null) {
                return codeMatch[1];
            }
            if (/^[1-9]$/.test(event.key)) {
                return event.key;
            }
            return null;
        };

        const onKeyDown = (event: KeyboardEvent) => {
            if (isAnyModalOpen() === true) {
                return;
            }
            const isMeta = event.ctrlKey || event.metaKey;
            const isTextEntry = isTextEntryTarget(event.target);
            // 開始画面ではエディタ向けショートカットは無効
            if (isEditorReady.value === false) {
                return;
            }

            // ***** 削除系 (リージョン button にフォーカスがあっても効かせたいので最初に判定) *****
            // Mac の Backspace、Mac の Cmd+Backspace、Windows の Delete を一括して許可
            if (event.key === 'Delete' || event.key === 'Backspace') {
                if (isTextEntry === true) {
                    return;
                }
                event.preventDefault();
                deleteSelectedRegion();
                return;
            }

            // ***** 以降は入力要素にフォーカスがあれば全部譲る *****
            if (isTextEntry === true) {
                return;
            }

            // ***** 再生・停止系 *****
            // HeroUI / React Aria の Button は Space の keydown で onPress を発火するため、
            // preventDefault だけでは足りず stopPropagation で子要素へイベントが届くのを止める
            if (event.code === 'Space' && isMeta === true) {
                event.preventDefault();
                event.stopPropagation();
                pausePlayback();
                return;
            }
            if (event.code === 'Space') {
                event.preventDefault();
                event.stopPropagation();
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

            // ***** 矢印キーシーク (修飾キーで秒数が変わる) *****
            if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
                event.preventDefault();
                // Ctrl/Cmd + Shift + 左右: プロジェクト先頭 / 末尾へ移動
                if (isMeta === true && event.shiftKey === true) {
                    if (event.key === 'ArrowLeft') {
                        seekToProjectStart();
                    } else {
                        seekToProjectEnd();
                    }
                    return;
                }
                const direction = event.key === 'ArrowRight' ? 1 : -1;
                // Alt/Option が最大幅 (30秒) なので最初に判定
                const stepSec = event.altKey === true ? 30 : event.shiftKey === true ? 10 : isMeta === true ? 5 : 1;
                seekRelative(direction * stepSec);
                return;
            }

            // ***** ズーム *****
            if (event.key === '+' || event.key === '=') {
                zoomBy(12);
                return;
            }
            if (event.key === '-') {
                zoomBy(-12);
                return;
            }

            // ***** Push-to-talk *****
            const digitKey = getDigitKey(event);
            if (digitKey !== null) {
                if (event.repeat === true) {
                    // 数字キー長押し中の OS リピートは無視 (押下開始時に1度だけ反応すれば良い)
                    return;
                }
                event.preventDefault();
                beginPushToTalk(digitKey);
            }
        };

        const onKeyUp = (event: KeyboardEvent) => {
            // 一部 UI ライブラリは keyup 側でも Space をボタン操作に使うため、keydown と同様に遮断する
            if (event.code === 'Space' && isAnyModalOpen() === false && isEditorReady.value === true) {
                if (isTextEntryTarget(event.target) === false) {
                    event.preventDefault();
                    event.stopPropagation();
                }
            }

            const digitKey = getDigitKey(event);
            // モーダル中でも、開く直前から押されていた push-to-talk だけは取り残さない
            if (isAnyModalOpen() === true) {
                if (digitKey !== null && activeKeyRegions.value[digitKey] !== undefined) {
                    endPushToTalk(digitKey);
                }
                return;
            }
            if (isTextEntryTarget(event.target) === true) {
                return;
            }
            if (digitKey !== null) {
                endPushToTalk(digitKey);
            }
        };

        window.addEventListener('keydown', onKeyDown, { capture: true });
        window.addEventListener('keyup', onKeyUp, { capture: true });
        return () => {
            window.removeEventListener('keydown', onKeyDown, { capture: true });
            window.removeEventListener('keyup', onKeyUp, { capture: true });
        };
    }, [showSnackbar]);
}
