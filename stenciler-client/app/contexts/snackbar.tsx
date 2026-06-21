import { signal } from '@preact/signals-react';
import { nanoid } from 'nanoid';
import { createContext, useContext } from 'react';

import { DEFAULT_SNACKBAR_TIMEOUT_SEC } from '~/constants';
import Utils from '~/utils';


export type SnackbarLevel = 'success' | 'warning' | 'error' | 'info' | 'default';

export interface Snackbar {
    id: string;
    level: SnackbarLevel;
    text: string;
    isShowing: boolean;
    isDestroying: boolean;
    hide: () => Promise<void>;
}

type SnackbarContextType = {
    snackbars: typeof snackbars;
    show: (level: SnackbarLevel, text: string, timeout?: number) => Promise<void>;
};

const snackbars = signal<Snackbar[]>([]);
const SnackbarContext = createContext<SnackbarContextType | null>(null);

async function showSnackbar(level: SnackbarLevel, text: string, timeout: number = DEFAULT_SNACKBAR_TIMEOUT_SEC): Promise<void> {
    // Snackbar をスタックに追加
    const snackbar: Snackbar = {
        id: nanoid(),
        level,
        text,
        isShowing: false,
        isDestroying: false,
        hide: async function() {
            // すでに非表示になっている場合は何もしない (重要)
            if (this.isShowing === false) {
                return;
            }
            // 非表示にする
            this.isShowing = false;
            snackbars.value = snackbars.value.map(currentSnackbar => (
                currentSnackbar.id === this.id ? { ...currentSnackbar, isShowing: false } : currentSnackbar
            ));
            // 非表示時の CSS アニメーション (0.2 秒)
            await Utils.sleep(0.2);
            // 自身の height を 0px にしてなめらかにスタックの空白を詰める CSS アニメーション (0.3 秒)
            this.isDestroying = true;
            snackbars.value = snackbars.value.map(currentSnackbar => (
                currentSnackbar.id === this.id ? { ...currentSnackbar, isDestroying: true } : currentSnackbar
            ));
            await Utils.sleep(0.3);
            // アニメーションが終わったら自身を配列から削除する
            snackbars.value = snackbars.value.filter(currentSnackbar => currentSnackbar.id !== this.id);
        },
    };

    // 新しいスナックバーを追加
    snackbars.value = [...snackbars.value, snackbar];

    // 少し待ってからすぐに表示する
    await Utils.sleep(0.05);  // 少し待たないと表示時の CSS アニメーションが発生しない
    snackbar.isShowing = true;
    snackbars.value = snackbars.value.map(currentSnackbar => (
        currentSnackbar.id === snackbar.id ? { ...currentSnackbar, isShowing: true } : currentSnackbar
    ));

    // タイムアウト秒が終わったら非表示にする (手動で閉じた場合は isShowing が false なので何もしない)
    await Utils.sleep(timeout);
    if (snackbar.isShowing === true) {
        await snackbar.hide();
    }
}

const snackbarContextValue: SnackbarContextType = {
    snackbars,
    show: showSnackbar,
};

export function SnackbarProvider({ children }: { children: React.ReactNode }) {
    return (
        <SnackbarContext.Provider value={snackbarContextValue}>
            {children}
        </SnackbarContext.Provider>
    );
}

export const useSnackbar = () => {
    const context = useContext(SnackbarContext);
    if (!context) {
        throw new Error('useSnackbar must be used within a SnackbarProvider');
    }
    return context;
};
