import type { useSnackbar } from '~/contexts/snackbar';


/**
 * Snackbar コンテキストの show 関数の型。
 * util 群から型の都合だけ参照するために抜き出した別名
 */
export type SnackbarShow = ReturnType<typeof useSnackbar>['show'];
