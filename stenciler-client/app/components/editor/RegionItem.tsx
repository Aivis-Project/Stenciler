import { Icon } from '@iconify-icon/react';
import { signal } from '@preact/signals-react';
import { useEffect, useRef } from 'react';

import { REGION_MIN_LENGTH_SEC } from '~/constants';
import {
    draggingCursor,
    durationSec,
    isRegionContextMenuOpen,
    pixelsPerSecond,
    regions,
    selectedRegionId,
    speakers,
} from '~/stores/editor';
import { pushHistory, snapshot } from '~/utils/history';
import { deleteRegion, finalizeRegionOverlap, resolveSpeakerIdFromClientY, setRegionTag } from '~/utils/regions';
import { snapSecond } from '~/utils/snapping';

import styles from './RegionItem.module.scss';

import type { HistorySnapshot, Region } from '~/types';


type RegionItemProps = {
    region: Region;
    speakerColor: string;
};


/**
 * 1つのリージョン (選択範囲) を表示・操作するコンポーネント。
 *
 * 機能:
 *  - クリックで選択
 *  - 本体ドラッグで移動 (グローバルに `cursor: grabbing` を適用。上下ドラッグで別トラックへ移動可能)
 *  - 左右つまみドラッグでリサイズ (グローバルに `cursor: ew-resize` を適用)
 *  - 右クリックで削除メニューを開く (バックドロップでクリック貫通を防ぐ)
 *  - ドラッグ中は確定前の値をリアルタイム反映 (mouseup を待たない)
 */
/** @useSignals */
export default function RegionItem({ region, speakerColor }: RegionItemProps) {
    const isSelected = selectedRegionId.value === region.id;
    // 自動検出のまま (未検収) のリージョンは破線ボーダー + 透過度差で見分けられるようにする
    // trust が 'mid' / 'low' (要確認・拮抗) の場合はさらにボーダー色を警告系にして目立たせる
    const isAutoOrigin = region.origin === 'auto';
    const isLowTrust = isAutoOrigin === true && region.trust !== undefined && region.trust !== 'high';
    const isDragging = useRef(false);
    const dragRoleRef = useRef<'move' | 'resize-left' | 'resize-right' | null>(null);
    const dragStartXRef = useRef(0);
    const dragOriginalStartRef = useRef(0);
    const dragOriginalEndRef = useRef(0);
    const hasMovedRef = useRef(false);
    const contextMenu = useRef<HTMLDivElement | null>(null);
    const dragCleanupRef = useRef<(() => void) | null>(null);
    // ドラッグ開始時点 (まだ何も変更していない状態) のスナップショット。
    // ライブ更新は履歴を積まずに regions を直接書き換えるため、確定時にこれを Undo 側へ積む
    // (確定後に pushHistory() を引数なしで呼ぶと「変更後」の状態が積まれ、Undo が機能しなくなる)
    const dragSnapshotRef = useRef<HistorySnapshot | null>(null);

    // 右クリックメニュー (ローカル signal で開閉と座標を管理)
    const menuStateRef = useRef(signal<{ visible: boolean; x: number; y: number }>({ visible: false, x: 0, y: 0 }));
    const menuState = menuStateRef.current;

    // ピクセル位置 (computed したいが、毎フレーム再評価で困らない範囲なので直書き)
    const pps = pixelsPerSecond.value;
    const leftPx = region.startSec * pps;
    const widthPx = Math.max(4, (region.endSec - region.startSec) * pps);

    // 親話者から「タグ群」と「現在のタグ表示名」を引いて、UI のラベルとメニュー選択肢に使う
    const ownerSpeaker = speakers.value.find((speaker) => speaker.id === region.speakerId);
    const availableTags = ownerSpeaker?.tags ?? [];
    const activeTag = region.tagId === null ? null : availableTags.find((tag) => tag.id === region.tagId) ?? null;
    // タグ名まで入る幅があるときだけフルラベル (アイコン + 名前) を出す
    const REGION_TAG_LABEL_FULL_MIN_WIDTH_PX = 56;
    const hasActiveTag = activeTag !== null;
    const isTagLabelFull = hasActiveTag === true && widthPx >= REGION_TAG_LABEL_FULL_MIN_WIDTH_PX;
    // 矩形が狭くて本文が入らない場合でも、タグ付きであることはアイコンだけで識別できるようにする
    const isTagLabelCompact = hasActiveTag === true && widthPx < REGION_TAG_LABEL_FULL_MIN_WIDTH_PX;

    const cleanupDocumentDrag = () => {
        if (dragCleanupRef.current !== null) {
            dragCleanupRef.current();
            dragCleanupRef.current = null;
        }
    };

    const finishDrag = () => {
        isDragging.current = false;
        dragRoleRef.current = null;
        draggingCursor.value = 'none';
        cleanupDocumentDrag();
        if (hasMovedRef.current === true) {
            finalizeRegionOverlap(region.id);
            // ドラッグ開始時点のスナップショットを積む (現在の状態を積むと Undo で戻せない)
            pushHistory(dragSnapshotRef.current ?? undefined);
        }
        dragSnapshotRef.current = null;
    };

    const applyMoveDrag = (clientX: number, clientY: number) => {
        const deltaSec = (clientX - dragStartXRef.current) / pixelsPerSecond.value;
        if (Math.abs(deltaSec) > 0) {
            hasMovedRef.current = true;
        }
        const originalStart = dragOriginalStartRef.current;
        const originalEnd = dragOriginalEndRef.current;
        const length = originalEnd - originalStart;
        const total = durationSec.value;
        const rawStart = Math.min(Math.max(0, originalStart + deltaSec), total - length);
        const snappedStart = snapSecond(rawStart, region.id);
        const clampedStart = Math.min(Math.max(0, snappedStart), total - length);
        const targetSpeakerId = resolveSpeakerIdFromClientY(clientY);
        applyLiveRegion(
            region.id,
            clampedStart,
            clampedStart + length,
            targetSpeakerId ?? region.speakerId,
        );
    };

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
        // まだ何も変更していないこの時点の状態を保持しておき、確定時に Undo 側へ積む
        dragSnapshotRef.current = snapshot();
        draggingCursor.value = role === 'move' ? 'grabbing' : 'ew-resize';

        if (role === 'move') {
            // 別トラックへ移動するとき DOM が入れ替わるため、document レベルで追従する
            const onDocPointerMove = (pointerEvent: PointerEvent) => {
                applyMoveDrag(pointerEvent.clientX, pointerEvent.clientY);
            };
            const onDocPointerEnd = () => {
                finishDrag();
            };
            document.addEventListener('pointermove', onDocPointerMove);
            document.addEventListener('pointerup', onDocPointerEnd);
            document.addEventListener('pointercancel', onDocPointerEnd);
            dragCleanupRef.current = () => {
                document.removeEventListener('pointermove', onDocPointerMove);
                document.removeEventListener('pointerup', onDocPointerEnd);
                document.removeEventListener('pointercancel', onDocPointerEnd);
            };
            return;
        }

        (event.target as HTMLElement).setPointerCapture?.(event.pointerId);
    };

    const onResizePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
        if (isDragging.current === false || dragRoleRef.current === 'move') {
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
        if (role === 'resize-left') {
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

    const onResizePointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
        if (isDragging.current === false || dragRoleRef.current === 'move') {
            return;
        }
        isDragging.current = false;
        dragRoleRef.current = null;
        (event.target as HTMLElement).releasePointerCapture?.(event.pointerId);
        draggingCursor.value = 'none';
        if (hasMovedRef.current === true) {
            // ドラッグ開始時点のスナップショットを積む (現在の状態を積むと Undo で戻せない)
            pushHistory(dragSnapshotRef.current ?? undefined);
        }
        dragSnapshotRef.current = null;
    };

    // ***** 右クリックメニュー *****
    const closeMenu = () => {
        menuState.value = { ...menuState.value, visible: false };
        isRegionContextMenuOpen.value = false;
    };
    const openContextMenu = (event: React.MouseEvent<HTMLDivElement>) => {
        event.preventDefault();
        event.stopPropagation();
        selectedRegionId.value = region.id;
        menuState.value = { visible: true, x: event.clientX, y: event.clientY };
        isRegionContextMenuOpen.value = true;
    };

    useEffect(() => {
        if (menuState.value.visible === false) {
            return;
        }
        // Escape でも閉じる
        const onKey = (event: KeyboardEvent) => {
            if (event.key === 'Escape') {
                closeMenu();
            }
        };
        window.addEventListener('keydown', onKey);
        return () => {
            window.removeEventListener('keydown', onKey);
            // アンマウント / 表示状態リセット時にも global signal をクリア
            isRegionContextMenuOpen.value = false;
        };
        // closeMenu はクロージャ参照のため依存に入れない
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [menuState, menuState.value.visible]);

    useEffect(() => {
        return () => {
            // 別トラックへ移動したときはコンポーネントが入れ替わるが、document リスナーは維持する
            if (dragRoleRef.current === 'move' && isDragging.current === true) {
                return;
            }
            cleanupDocumentDrag();
        };
    }, []);

    return (
        <>
            <div
                role="button"
                tabIndex={0}
                aria-label={[
                    `リージョン ${region.startSec.toFixed(2)}秒 - ${region.endSec.toFixed(2)}秒`,
                    activeTag !== null ? `、タグ: ${activeTag.name || '(無名タグ)'}` : '',
                ].join('')}
                className={[
                    styles['region'],
                    isAutoOrigin === true ? styles['region--auto'] : '',
                    isLowTrust === true ? styles['region--low-trust'] : '',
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
                    onPointerMove={onResizePointerMove}
                    onPointerUp={onResizePointerUp}
                />
                <div
                    role="presentation"
                    className={`${styles['region__handle']} ${styles['region__handle--right']}`}
                    onPointerDown={(event) => beginDrag(event, 'resize-right')}
                    onPointerMove={onResizePointerMove}
                    onPointerUp={onResizePointerUp}
                />
                {/* タグ付きリージョンは、幅に応じてフルラベルまたはアイコンのみのコンパクト表示で識別可能にする */}
                {hasActiveTag === true && activeTag !== null && (
                    <div
                        className={[
                            styles['region__tag-label'],
                            isTagLabelCompact === true ? styles['region__tag-label--compact'] : '',
                        ].join(' ')}
                        title={isTagLabelCompact === true ? (activeTag.name || '(無名タグ)') : undefined}
                    >
                        <Icon icon="solar:tag-bold" width={11} />
                        {isTagLabelFull === true && (
                            <span>{activeTag.name || '(無名タグ)'}</span>
                        )}
                    </div>
                )}
            </div>

            {/* ***** 右クリックコンテキストメニュー + クリック貫通防止のバックドロップ ***** */}
            {menuState.value.visible === true && (
                <>
                    <div
                        className={styles['region-context-menu-backdrop']}
                        role="presentation"
                        onPointerDown={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            closeMenu();
                        }}
                        onMouseDown={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            closeMenu();
                        }}
                        onClick={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            closeMenu();
                        }}
                        onContextMenu={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            closeMenu();
                        }}
                        onWheel={(event) => {
                            // メニュー表示中はホイールも無効化 (背後のスクロールを誘発させない)
                            event.preventDefault();
                            event.stopPropagation();
                        }}
                    />
                    <div
                        ref={contextMenu}
                        className={styles['region-context-menu']}
                        style={{ left: menuState.value.x, top: menuState.value.y }}
                        role="menu"
                        onPointerDown={(event) => event.stopPropagation()}
                        onMouseDown={(event) => event.stopPropagation()}
                        onContextMenu={(event) => event.preventDefault()}
                    >
                        {/* ***** タグ選択メニュー: 当該話者のタグが定義されているときだけ表示する ***** */}
                        {availableTags.length > 0 && (
                            <>
                                <div className={styles['region-context-menu__separator']}>タグ</div>
                                <button
                                    type="button"
                                    role="menuitemradio"
                                    aria-checked={region.tagId === null}
                                    className={[
                                        styles['region-context-menu__item'],
                                        region.tagId === null ? styles['region-context-menu__item--active'] : '',
                                    ].join(' ')}
                                    onPointerDown={(event) => event.stopPropagation()}
                                    onMouseDown={(event) => event.stopPropagation()}
                                    onClick={(event) => {
                                        event.stopPropagation();
                                        // タグを外して「通常発話」に戻す
                                        setRegionTag(region.id, null);
                                        closeMenu();
                                    }}
                                >
                                    <Icon
                                        icon={region.tagId === null ? 'solar:check-circle-bold' : 'solar:close-circle-line-duotone'}
                                        width={16}
                                    />
                                    タグなし (通常発話)
                                </button>
                                {availableTags.map((tag) => {
                                    const isCurrent = region.tagId === tag.id;
                                    return (
                                        <button
                                            key={tag.id}
                                            type="button"
                                            role="menuitemradio"
                                            aria-checked={isCurrent}
                                            className={[
                                                styles['region-context-menu__item'],
                                                isCurrent === true ? styles['region-context-menu__item--active'] : '',
                                            ].join(' ')}
                                            onPointerDown={(event) => event.stopPropagation()}
                                            onMouseDown={(event) => event.stopPropagation()}
                                            onClick={(event) => {
                                                event.stopPropagation();
                                                // すでに当該タグ付与済みの場合も再確定で OK (Undo で戻せる)
                                                setRegionTag(region.id, tag.id);
                                                closeMenu();
                                            }}
                                        >
                                            <Icon
                                                icon={isCurrent === true ? 'solar:check-circle-bold' : 'solar:tag-bold'}
                                                width={16}
                                            />
                                            {tag.name || '(無名タグ)'}
                                        </button>
                                    );
                                })}
                                <div className={styles['region-context-menu__separator']} />
                            </>
                        )}
                        <button
                            type="button"
                            role="menuitem"
                            className={`${styles['region-context-menu__item']} ${styles['region-context-menu__item--danger']}`}
                            onPointerDown={(event) => event.stopPropagation()}
                            onMouseDown={(event) => event.stopPropagation()}
                            onClick={(event) => {
                                event.stopPropagation();
                                deleteRegion(region.id);
                                closeMenu();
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
function applyLiveRegion(regionId: string, startSec: number, endSec: number, speakerId?: string): void {
    regions.value = regions.value.map((item) => {
        if (item.id !== regionId) {
            return item;
        }
        const next = {
            ...item,
            startSec: Number(startSec.toFixed(3)),
            endSec: Number(endSec.toFixed(3)),
            // 移動・リサイズ・話者間移動はいずれもこの関数を通るため、ここで一括して自動検出のまま (未検収) だったリージョンを手動へ昇格させる
            origin: 'manual' as const,
            // 手動リージョンには確信度の概念がないため、昇格と同時に古い自動確信度を消す
            trust: undefined,
        };
        if (speakerId !== undefined) {
            next.speakerId = speakerId;
        }
        return next;
    });
}
