import { useEffect } from 'react';

import { ARROW_HOLD_SEEK_SPEED_SEC_PER_SEC } from '~/constants';
import { useSnackbar } from '~/contexts/snackbar';
import {
    activeKeyRegions,
    durationSec,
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
import { beginPushToTalk, deleteSelectedRegions, endPushToTalk } from '~/utils/regions';
import { setTimelineZoom } from '~/utils/timeline-zoom';


/**
 * グローバルなキーボードショートカットを登録する。
 *
 * - Space: 再生 / 停止 (DAW 流: 停止すると再生開始位置に戻る)
 * - Ctrl + Space / Alt/Option + Space: 一時停止 (シーク位置はそのまま)
 * - Mod + Z / Shift + Z: Undo / Redo (Mod = Cmd on Mac, Ctrl on Windows)
 * - Mod + S: 保存
 * - Delete / (Mod +) Backspace: 選択中リージョンを削除
 * - 矢印 ← / →: 長押しで連続シーク (細かく位置を合わせやすい)
 *   + Mod: 1秒、+ Shift: 10秒、+ Alt/Option: 30秒 (表示ラベルは shortcut-label.ts)
 * - +/-: 水平方向ズーム
 * - 数字キー 1-9: 対応話者の選択範囲を生成 (押下中は playhead に追従して伸縮 / 離した時に確定)
 *
 * 設計意図:
 *  - モーダル表示中は背景のショートカットを無効。
 *  - <input>/<textarea> 等の編集要素にフォーカスがあるときも本来の編集を優先する。
 *  - ただし「リージョン (button) にフォーカスがあるときの Delete/Backspace」は
 *    削除として扱う (リージョン選択 → そのまま削除キーで消したい)
 *  - スライダー (range) やボタンにフォーカスがあっても capture 段階でショートカットを奪う
 */
export function useEditorShortcuts(): void {
    const { show: showSnackbar } = useSnackbar();

    useEffect(() => {
        /** 左右矢印キー長押し用の連続シーク状態 */
        const arrowHoldState = {
            direction: 0 as -1 | 0 | 1,
            frameId: 0,
            lastTimestamp: 0,
            isLeftHeld: false,
            isRightHeld: false,
        };

        const stopArrowHoldSeek = (): void => {
            if (arrowHoldState.frameId !== 0) {
                cancelAnimationFrame(arrowHoldState.frameId);
            }
            arrowHoldState.direction = 0;
            arrowHoldState.frameId = 0;
            arrowHoldState.lastTimestamp = 0;
        };

        const syncArrowHoldDirection = (): void => {
            if (arrowHoldState.isLeftHeld === true && arrowHoldState.isRightHeld === false) {
                arrowHoldState.direction = -1;
            } else if (arrowHoldState.isRightHeld === true && arrowHoldState.isLeftHeld === false) {
                arrowHoldState.direction = 1;
            } else {
                stopArrowHoldSeek();
                return;
            }
            if (arrowHoldState.frameId === 0) {
                arrowHoldState.lastTimestamp = performance.now();
                const tick = (timestamp: number): void => {
                    if (arrowHoldState.direction === 0) {
                        return;
                    }
                    const deltaSec = (timestamp - arrowHoldState.lastTimestamp) / 1000;
                    arrowHoldState.lastTimestamp = timestamp;
                    const nextSec = Math.min(
                        durationSec.value,
                        Math.max(0, playheadSec.value + arrowHoldState.direction * ARROW_HOLD_SEEK_SPEED_SEC_PER_SEC * deltaSec),
                    );
                    seek(nextSec, { shouldFlipPage: true });
                    arrowHoldState.frameId = requestAnimationFrame(tick);
                };
                arrowHoldState.frameId = requestAnimationFrame(tick);
            }
        };

        const isAnyModalOpen = (): boolean => (
            isSpeakerDialogOpen.value === true
            || isPreprocessDialogOpen.value === true
            || isReturnStartDialogOpen.value === true
            || isShortcutDialogOpen.value === true
            || isExportDialogOpen.value === true
        );

        /** 文字入力のためにショートカットを譲るべき要素か (range スライダー等は含めない) */
        const isTextEntryTarget = (target: EventTarget | null): boolean => {
            if (target instanceof HTMLElement === false) {
                return false;
            }
            if (target.closest('[contenteditable=""], [contenteditable="true"]') !== null) {
                return true;
            }
            if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) {
                return true;
            }
            if (target instanceof HTMLInputElement) {
                // ズーム用 range や HeroUI Slider 内の input[type=range] は DAW ショートカットを優先する (矢印キーではスライダーの値を変えず、シークだけを行う)
                const nonTextInputTypes = new Set([
                    'button',
                    'checkbox',
                    'color',
                    'file',
                    'hidden',
                    'image',
                    'radio',
                    'range',
                    'reset',
                    'submit',
                ]);
                if (nonTextInputTypes.has(target.type.toLowerCase())) {
                    return false;
                }
                return true;
            }
            return false;
        };

        /** 一時停止ショートカット (Ctrl + Space または Alt/Option + Space) */
        const isPauseShortcut = (event: KeyboardEvent): boolean => {
            if (event.code !== 'Space') {
                return false;
            }
            // Mac でも Control キー (ctrlKey) で統一。Cmd + Space は Spotlight 検索のため対象外
            if (event.ctrlKey === true) {
                return true;
            }
            // Shift 併用は再生/停止側 (Space) に任せないため、Alt/Option 単独のみ一時停止とみなす
            return event.altKey === true && event.shiftKey === false;
        };

        /** 再生/停止ショートカット (修飾キーなし Space) */
        const isPlayStopShortcut = (event: KeyboardEvent): boolean => (
            event.code === 'Space'
            && event.ctrlKey === false
            && event.metaKey === false
            && event.altKey === false
            && event.shiftKey === false
        );

        const zoomBy = (delta: number): void => {
            setTimelineZoom(pixelsPerSecond.value + delta);
        };

        const seekRelative = (deltaSec: number): void => {
            seek(Math.max(0, playheadSec.value + deltaSec), { shouldFlipPage: true });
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
                deleteSelectedRegions();
                return;
            }

            // ***** 再生・停止系 (テキスト入力中は Space 文字の入力を優先) *****
            // capture + stopPropagation でスライダー・ボタン等のネイティブ Space 操作より先に奪う
            if (isPauseShortcut(event) === true) {
                if (isTextEntry === true) {
                    return;
                }
                event.preventDefault();
                event.stopPropagation();
                pausePlayback();
                return;
            }
            if (isPlayStopShortcut(event) === true) {
                if (isTextEntry === true) {
                    return;
                }
                event.preventDefault();
                event.stopPropagation();
                togglePlayStop();
                return;
            }

            // ***** 以降は入力要素にフォーカスがあれば全部譲る *****
            if (isTextEntry === true) {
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

            // ***** 矢印キーシーク *****
            if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
                event.preventDefault();
                // HeroUI (react-aria) の Slider は defaultPrevented を見ずに値を変えるため、capture 段階で伝播も止める
                // 止めないと、速度やズームのスライダーにフォーカスがあるときに、シークと同時にスライダーの値も変わってしまう
                event.stopPropagation();
                // Ctrl/Cmd + Shift + 左右: プロジェクト先頭 / 末尾へ移動
                if (isMeta === true && event.shiftKey === true) {
                    stopArrowHoldSeek();
                    if (event.key === 'ArrowLeft') {
                        seekToProjectStart();
                    } else {
                        seekToProjectEnd();
                    }
                    return;
                }
                const direction = event.key === 'ArrowRight' ? 1 : -1;
                // 修飾キー付きは従来どおり離散的に秒数ジャンプ
                if (event.altKey === true || event.shiftKey === true || isMeta === true) {
                    stopArrowHoldSeek();
                    const stepSec = event.altKey === true ? 30 : event.shiftKey === true ? 10 : 1;
                    seekRelative(direction * stepSec);
                    return;
                }
                // 修飾なし: 押している間だけ連続シーク (OS リピートは使わない)
                if (event.repeat === true) {
                    return;
                }
                if (event.key === 'ArrowLeft') {
                    arrowHoldState.isLeftHeld = true;
                } else {
                    arrowHoldState.isRightHeld = true;
                }
                syncArrowHoldDirection();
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
            if (event.key === 'ArrowLeft') {
                arrowHoldState.isLeftHeld = false;
                syncArrowHoldDirection();
            }
            if (event.key === 'ArrowRight') {
                arrowHoldState.isRightHeld = false;
                syncArrowHoldDirection();
            }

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
        window.addEventListener('blur', stopArrowHoldSeek);
        return () => {
            stopArrowHoldSeek();
            window.removeEventListener('keydown', onKeyDown, { capture: true });
            window.removeEventListener('keyup', onKeyUp, { capture: true });
            window.removeEventListener('blur', stopArrowHoldSeek);
        };
    }, [showSnackbar]);
}
