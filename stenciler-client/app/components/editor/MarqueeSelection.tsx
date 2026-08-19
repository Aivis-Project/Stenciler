import { isMarqueeSelecting, marqueeBounds } from '~/stores/editor';

import styles from './MarqueeSelection.module.scss';


/**
 * Shift + ドラッグ中だけ表示する矩形選択プレビュー (角丸)。
 * マウスを離すと消え、範囲内リージョンだけが region--selected で残る
 */
/** @useSignals */
export default function MarqueeSelection() {
    const bounds = marqueeBounds.value;
    const isDragging = isMarqueeSelecting.value;

    if (isDragging === false || bounds === null) {
        return null;
    }

    return (
        <div
            aria-hidden
            className={styles['marquee-selection']}
            style={{
                left: bounds.leftPx,
                top: bounds.topPx,
                width: bounds.widthPx,
                height: bounds.heightPx,
            }}
        />
    );
}
