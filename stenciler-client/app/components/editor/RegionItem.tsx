import { Icon } from '@iconify-icon/react';
import { signal } from '@preact/signals-react';
import { useEffect, useRef } from 'react';

import { REGION_MIN_LENGTH_SEC } from '~/constants';
import { draggingCursor, durationSec, pixelsPerSecond, regions, selectedRegionId } from '~/stores/editor';
import { pushHistory } from '~/utils/history';
import { deleteRegion } from '~/utils/regions';
import { snapSecond } from '~/utils/snapping';

import styles from './RegionItem.module.scss';

import type { Region } from '~/types';


type RegionItemProps = {
    region: Region;
    speakerColor: string;
};


/**
 * 1つのリージョン (選択範囲) を表示・操作するコンポーネント。
 *
 * 機能:
 *  - クリックで選択
 *  - 本体ドラッグで移動 (グローバルに `cursor: grabbing` を適用)
 *  - 左右つまみドラッグでリサイズ (グローバルに `cursor: ew-resize` を適用)
 *  - 右クリックで削除メニューを開く (バックドロップでクリック貫通を防ぐ)
 *  - ドラッグ中は確定前の値をリアルタイム反映 (mouseup を待たない)
 */
/** @useSignals */
export default function RegionItem({ region, speakerColor }: RegionItemProps) {
    const isSelected = selectedRegionId.value === region.id;
    const isDragging = useRef(false);
    const dragRoleRef = useRef<'move' | 'resize-left' | 'resize-right' | null>(null);
    const dragStartXRef = useRef(0);
    const dragOriginalStartRef = useRef(0);
    const dragOriginalEndRef = useRef(0);
    const hasMovedRef = useRef(false);
    const contextMenu = useRef<HTMLDivElement | null>(null);

    // 右クリックメニュー (ローカル signal で開閉と座標を管理)
    const menuStateRef = useRef(signal<{ visible: boolean; x: number; y: number }>({ visible: false, x: 0, y: 0 }));
    const menuState = menuStateRef.current;

    // ピクセル位置 (computed したいが、毎フレーム再評価で困らない範囲なので直書き)
    const pps = pixelsPerSecond.value;
    const leftPx = region.startSec * pps;
    const widthPx = Math.max(4, (region.endSec - region.startSec) * pps);

    // ***** ドラッグ系の共通処理 *****
    const beginDrag = (event: React.PointerEvent<HTMLDivElement>, role: 'move' | 'resize-left' | 'resize-right') => {
        if (event.button !== 0) {
            return;
        }
        // リージョン操作はトラック側のクリック (新規ドラッグ作成) を抑止する
        event.preventDefault();
        event.stopPropagation();
        // 選択を先に更新する (右クリックでも同様)
        selectedRegionId.value = region.id;
        isDragging.current = true;
        dragRoleRef.current = role;
        dragStartXRef.current = event.clientX;
        dragOriginalStartRef.current = region.startSec;
        dragOriginalEndRef.current = region.endSec;
        hasMovedRef.current = false;
        (event.target as HTMLElement).setPointerCapture?.(event.pointerId);
        // グローバルカーソルを統一 (ドラッグ中はマウスがどこにあっても見た目を変えない)
        draggingCursor.value = role === 'move' ? 'grabbing' : 'ew-resize';
    };

    const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
        if (isDragging.current === false) {
            return;
        }
        const deltaSec = (event.clientX - dragStartXRef.current) / pixelsPerSecond.value;
        if (Math.abs(deltaSec) > 0) {
            hasMovedRef.current = true;
        }
        const originalStart = dragOriginalStartRef.current;
        const originalEnd = dragOriginalEndRef.current;
        const role = dragRoleRef.current;
        const total = durationSec.value;
        if (role === 'move') {
            const length = originalEnd - originalStart;
            const rawStart = Math.min(Math.max(0, originalStart + deltaSec), total - length);
            const snappedStart = snapSecond(rawStart, region.id);
            const clampedStart = Math.min(Math.max(0, snappedStart), total - length);
            applyLiveRegion(region.id, clampedStart, clampedStart + length);
        } else if (role === 'resize-left') {
            const rawStart = Math.min(Math.max(0, originalStart + deltaSec), originalEnd - REGION_MIN_LENGTH_SEC);
            const snappedStart = snapSecond(rawStart, region.id);
            const clampedStart = Math.min(Math.max(0, snappedStart), originalEnd - REGION_MIN_LENGTH_SEC);
            applyLiveRegion(region.id, clampedStart, originalEnd);
        } else if (role === 'resize-right') {
            const rawEnd = Math.min(Math.max(originalStart + REGION_MIN_LENGTH_SEC, originalEnd + deltaSec), total);
            const snappedEnd = snapSecond(rawEnd, region.id);
            const clampedEnd = Math.max(originalStart + REGION_MIN_LENGTH_SEC, Math.min(snappedEnd, total));
            applyLiveRegion(region.id, originalStart, clampedEnd);
        }
    };

    const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
        if (isDragging.current === false) {
            return;
        }
        isDragging.current = false;
        dragRoleRef.current = null;
        (event.target as HTMLElement).releasePointerCapture?.(event.pointerId);
        draggingCursor.value = 'none';
        // ドラッグなしの単純クリックでは履歴を積まない
        if (hasMovedRef.current === true) {
            // 確定時にだけ履歴を積む。ライブ更新時には積まない (連続更新で履歴が溢れるため)
            pushHistory();
        }
    };

    // ***** 右クリックメニュー *****
    const openContextMenu = (event: React.MouseEvent<HTMLDivElement>) => {
        event.preventDefault();
        event.stopPropagation();
        selectedRegionId.value = region.id;
        menuState.value = { visible: true, x: event.clientX, y: event.clientY };
    };

    useEffect(() => {
        if (menuState.value.visible === false) {
            return;
        }
        const onClickAway = (event: MouseEvent) => {
            if (contextMenu.current !== null && contextMenu.current.contains(event.target as Node) === true) {
                return;
            }
            menuState.value = { ...menuState.value, visible: false };
        };
        // Escape でも閉じる
        const onKey = (event: KeyboardEvent) => {
            if (event.key === 'Escape') {
                menuState.value = { ...menuState.value, visible: false };
            }
        };
        window.addEventListener('mousedown', onClickAway);
        window.addEventListener('contextmenu', onClickAway);
        window.addEventListener('keydown', onKey);
        return () => {
            window.removeEventListener('mousedown', onClickAway);
            window.removeEventListener('contextmenu', onClickAway);
            window.removeEventListener('keydown', onKey);
        };
    }, [menuState, menuState.value.visible]);

    return (
        <>
            <div
                role="button"
                tabIndex={0}
                aria-label={`リージョン ${region.startSec.toFixed(2)}秒 - ${region.endSec.toFixed(2)}秒`}
                className={[
                    styles['region'],
                    isSelected === true ? styles['region--selected'] : '',
                ].join(' ')}
                style={{
                    left: leftPx,
                    width: widthPx,
                    backgroundColor: `${speakerColor}55`,
                }}
                onPointerDown={(event) => {
                    // 中央 = 移動。左/右つまみは下のハンドルで stopPropagation する
                    beginDrag(event, 'move');
                }}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onClick={(event) => {
                    event.stopPropagation();
                    selectedRegionId.value = region.id;
                }}
                onContextMenu={openContextMenu}
            >
                <div
                    role="presentation"
                    className={`${styles['region__handle']} ${styles['region__handle--left']}`}
                    onPointerDown={(event) => beginDrag(event, 'resize-left')}
                    onPointerMove={onPointerMove}
                    onPointerUp={onPointerUp}
                />
                <div
                    role="presentation"
                    className={`${styles['region__handle']} ${styles['region__handle--right']}`}
                    onPointerDown={(event) => beginDrag(event, 'resize-right')}
                    onPointerMove={onPointerMove}
                    onPointerUp={onPointerUp}
                />
            </div>

            {/* ***** 右クリックコンテキストメニュー + クリック貫通防止のバックドロップ ***** */}
            {menuState.value.visible === true && (
                <>
                    {/* バックドロップ: メニュー外をクリックすると閉じ、その下のトラック onPointerDown には到達させない */}
                    <div
                        className={styles['region-context-menu-backdrop']}
                        role="presentation"
                        onMouseDown={(event) => {
                            // 自身上でのクリックは「閉じる」だけ。トラックの onPointerDown は発火させない
                            event.preventDefault();
                            event.stopPropagation();
                            menuState.value = { ...menuState.value, visible: false };
                        }}
                        onContextMenu={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            menuState.value = { ...menuState.value, visible: false };
                        }}
                    />
                    <div
                        ref={contextMenu}
                        className={styles['region-context-menu']}
                        style={{ left: menuState.value.x, top: menuState.value.y }}
                        role="menu"
                        onMouseDown={(event) => event.stopPropagation()}
                    >
                        <button
                            type="button"
                            role="menuitem"
                            className={`${styles['region-context-menu__item']} ${styles['region-context-menu__item--danger']}`}
                            onMouseDown={(event) => event.stopPropagation()}
                            onClick={(event) => {
                                event.stopPropagation();
                                menuState.value = { ...menuState.value, visible: false };
                                deleteRegion(region.id);
                            }}
                        >
                            <Icon icon="solar:trash-bin-trash-bold" width={16} />
                            この選択範囲を削除 (Del)
                        </button>
                    </div>
                </>
            )}
        </>
    );
}


/**
 * ドラッグ中の「mousemove に追従する」リージョン書き換え。
 * 履歴は積まずに regions だけ直接書き換える (確定時にまとめて push する)
 */
function applyLiveRegion(regionId: string, startSec: number, endSec: number): void {
    regions.value = regions.value.map((region) => (
        region.id === regionId
            ? { ...region, startSec: Number(startSec.toFixed(3)), endSec: Number(endSec.toFixed(3)) }
            : region
    ));
}
