import { useEffect } from 'react';

import { isProjectDirty } from '~/stores/editor';


/**
 * 未保存の変更があるときにブラウザのタブ閉じ・リロードを確認ダイアログで止める。
 * beforeunload はカスタム文言を出せないが、誤操作防止の安全策として使う
 */
export function useUnsavedChangesGuard(): void {
    useEffect(() => {
        const onBeforeUnload = (event: BeforeUnloadEvent) => {
            if (isProjectDirty.value === true) {
                event.preventDefault();
                event.returnValue = '';
            }
        };

        window.addEventListener('beforeunload', onBeforeUnload);
        return () => window.removeEventListener('beforeunload', onBeforeUnload);
    }, []);
}
