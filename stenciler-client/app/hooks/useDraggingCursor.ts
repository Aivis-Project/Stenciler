import { useEffect } from 'react';

import { draggingCursor } from '~/stores/editor';


/**
 * リージョンの移動・リサイズドラッグ中に、`body` 全体のカーソルを差し替える。
 *
 * 設計意図: ドラッグ中にマウスが他の要素に乗ると見た目のカーソルが切り替わってしまう。
 * グローバルクラスを `body` に当てて、全要素を `!important` で書き換えることで、
 * 「ドラッグ中はずっと grabbing / ew-resize」という DAW らしい体感を作る。
 */
export function useDraggingCursor(): void {
    useEffect(() => {
        const unsubscribe = draggingCursor.subscribe((mode) => {
            const body = document.body;
            body.classList.remove('is-dragging-grabbing', 'is-dragging-ew');
            if (mode === 'grabbing') {
                body.classList.add('is-dragging-grabbing');
            } else if (mode === 'ew-resize') {
                body.classList.add('is-dragging-ew');
            }
        });
        return () => {
            unsubscribe();
            document.body.classList.remove('is-dragging-grabbing', 'is-dragging-ew');
        };
    }, []);
}
