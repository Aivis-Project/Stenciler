import { Icon } from '@iconify-icon/react';
import { useEffect, useLayoutEffect, useRef } from 'react';

import { isRegionContextMenuOpen, regions, selectedRegionIds, speakers } from '~/stores/editor';
import { deleteSelectedRegions, setRegionTag, setRegionsTag } from '~/utils/regions';
import { getBulkTagSpeakerId } from '~/utils/selection';

import styles from './RegionItem.module.scss';

import type { Region } from '~/types';


type SelectionContextMenuProps = {
    /** メニューを固定配置する X 座標 (viewport) */
    x: number;
    /** メニューを固定配置する Y 座標 (viewport) */
    y: number;
    /** メニューを閉じるコールバック */
    onClose: () => void;
    /** 右クリック起点のリージョン (単一選択時のタグ表示用。省略可) */
    anchorRegion?: Region;
};


/**
 * リージョン選択に対する右クリックメニュー (単一 / 複数選択の両方)。
 * RegionItem と矩形選択枠 (MarqueeSelection) から共用する
 */
/** @useSignals */
export default function SelectionContextMenu({ x, y, onClose, anchorRegion }: SelectionContextMenuProps) {
    const menuRef = useRef<HTMLDivElement | null>(null);
    const selectedIds = selectedRegionIds.value;
    const selectedCount = selectedIds.size;
    const isBulk = selectedCount > 1;
    const bulkTagSpeakerId = getBulkTagSpeakerId();
    const bulkSpeaker = bulkTagSpeakerId === null
        ? undefined
        : speakers.value.find((speaker) => speaker.id === bulkTagSpeakerId);
    const bulkTags = bulkSpeaker?.tags ?? [];

    // 単一選択時は anchor または選択中1件のリージョンをタグ表示の基準にする
    const singleRegion = anchorRegion
        ?? regions.value.find((region) => selectedIds.has(region.id));
    const singleSpeaker = singleRegion === undefined
        ? undefined
        : speakers.value.find((speaker) => speaker.id === singleRegion.speakerId);
    const singleTags = singleSpeaker?.tags ?? [];

    const closeMenu = () => {
        onClose();
        isRegionContextMenuOpen.value = false;
    };

    useEffect(() => {
        isRegionContextMenuOpen.value = true;
        const onKey = (event: KeyboardEvent) => {
            if (event.key === 'Escape') {
                closeMenu();
            }
        };
        window.addEventListener('keydown', onKey);
        return () => {
            window.removeEventListener('keydown', onKey);
            isRegionContextMenuOpen.value = false;
        };
        // closeMenu はクロージャ参照のため依存に入れない
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const showTagSection = isBulk === true
        ? bulkTags.length > 0 && bulkTagSpeakerId !== null
        : singleTags.length > 0 && singleRegion !== undefined;

    useLayoutEffect(() => {
        const menu = menuRef.current;
        if (menu === null) {
            return;
        }
        const VIEWPORT_MARGIN_PX = 8;
        // メニュー実寸を基準に右端と下端を補正し、右クリック位置にかかわらず全項目へアクセスできる配置にする
        const updatePosition = () => {
            menu.style.visibility = 'visible';
            // 縦スクロールバーの出現で幅が変わる環境でも余白を維持できるよう、配置後の実寸でもう一度補正する
            for (let passIndex = 0; passIndex < 2; passIndex += 1) {
                const menuRect = menu.getBoundingClientRect();
                const maxLeft = Math.max(VIEWPORT_MARGIN_PX, window.innerWidth - menuRect.width - VIEWPORT_MARGIN_PX);
                const maxTop = Math.max(VIEWPORT_MARGIN_PX, window.innerHeight - menuRect.height - VIEWPORT_MARGIN_PX);
                const clampedLeft = Math.min(Math.max(VIEWPORT_MARGIN_PX, x), maxLeft);
                const clampedTop = Math.min(Math.max(VIEWPORT_MARGIN_PX, y), maxTop);
                // React が入力座標の left / top を再適用しても補正を維持できるよう、差分は transform に分離する
                menu.style.transform = `translate(${clampedLeft - x}px, ${clampedTop - y}px)`;
            }
        };
        updatePosition();
        window.addEventListener('resize', updatePosition);
        return () => window.removeEventListener('resize', updatePosition);
    }, [x, y]);

    const handleDelete = () => {
        deleteSelectedRegions();
        closeMenu();
    };

    return (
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
                    event.preventDefault();
                    event.stopPropagation();
                }}
            />
            <div
                ref={menuRef}
                className={styles['region-context-menu']}
                style={{ left: x, top: y, visibility: 'hidden' }}
                role="menu"
                onPointerDown={(event) => event.stopPropagation()}
                onMouseDown={(event) => event.stopPropagation()}
                onContextMenu={(event) => event.preventDefault()}
            >
                {showTagSection === true && isBulk === true && bulkTagSpeakerId !== null && (
                    <>
                        <div className={styles['region-context-menu__separator']}>
                            {`タグ (${selectedCount.toString()} 件に一括適用)`}
                        </div>
                        <button
                            type="button"
                            role="menuitemradio"
                            aria-checked={false}
                            className={styles['region-context-menu__item']}
                            onPointerDown={(event) => event.stopPropagation()}
                            onMouseDown={(event) => event.stopPropagation()}
                            onClick={(event) => {
                                event.stopPropagation();
                                setRegionsTag(selectedIds, null);
                                closeMenu();
                            }}
                        >
                            <Icon icon="solar:close-circle-line-duotone" width={16} />
                            タグなし (通常発話)
                        </button>
                        {bulkTags.map((tag) => (
                            <button
                                key={tag.id}
                                type="button"
                                role="menuitemradio"
                                className={styles['region-context-menu__item']}
                                onPointerDown={(event) => event.stopPropagation()}
                                onMouseDown={(event) => event.stopPropagation()}
                                onClick={(event) => {
                                    event.stopPropagation();
                                    setRegionsTag(selectedIds, tag.id);
                                    closeMenu();
                                }}
                            >
                                <Icon icon="solar:tag-bold" width={16} />
                                {tag.name || '(無名タグ)'}
                            </button>
                        ))}
                        <div className={styles['region-context-menu__separator']} />
                    </>
                )}
                {showTagSection === true && isBulk === false && singleRegion !== undefined && (
                    <>
                        <div className={styles['region-context-menu__separator']}>タグ</div>
                        <button
                            type="button"
                            role="menuitemradio"
                            aria-checked={singleRegion.tagId === null}
                            className={[
                                styles['region-context-menu__item'],
                                singleRegion.tagId === null ? styles['region-context-menu__item--active'] : '',
                            ].join(' ')}
                            onPointerDown={(event) => event.stopPropagation()}
                            onMouseDown={(event) => event.stopPropagation()}
                            onClick={(event) => {
                                event.stopPropagation();
                                setRegionTag(singleRegion.id, null);
                                closeMenu();
                            }}
                        >
                            <Icon
                                icon={singleRegion.tagId === null ? 'solar:check-circle-bold' : 'solar:close-circle-line-duotone'}
                                width={16}
                            />
                            タグなし (通常発話)
                        </button>
                        {singleTags.map((tag) => {
                            const isCurrent = singleRegion.tagId === tag.id;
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
                                        setRegionTag(singleRegion.id, tag.id);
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
                        handleDelete();
                    }}
                >
                    <Icon icon="solar:trash-bin-trash-bold" width={16} />
                    {isBulk === true
                        ? `${selectedCount.toString()} 件の選択範囲を削除 (Del)`
                        : 'この選択範囲を削除 (Del)'}
                </button>
            </div>
        </>
    );
}
