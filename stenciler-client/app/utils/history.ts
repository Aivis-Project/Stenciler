import {
    historyRedoStack,
    historyUndoStack,
    isProjectDirty,
    regions,
    speakers,
} from '~/stores/editor';
import { clearRegionSelection } from '~/utils/selection';

import type { HistorySnapshot } from '~/types';


/**
 * 現在の編集状態を Undo/Redo 用のスナップショットに固める。
 * speakers と regions の deep copy を取って、後から参照しても揺れないようにする
 */
export function snapshot(): HistorySnapshot {
    return {
        speakers: speakers.value.map((speaker) => ({ ...speaker })),
        regions: regions.value.map((region) => ({ ...region })),
    };
}


/**
 * スナップショットを現在の編集状態に書き戻す。
 * Undo / Redo の双方から呼ばれる
 */
export function restoreSnapshot(snapshot: HistorySnapshot): void {
    speakers.value = snapshot.speakers.map((speaker) => ({ ...speaker }));
    regions.value = snapshot.regions.map((region) => ({ ...region }));
    clearRegionSelection();
}


/**
 * 編集操作の直前状態をスタックに積む。
 * 操作前に必ず呼んで「いま行った操作だけ」を戻せるようにする
 *
 * ドラッグのようにライブ更新 (履歴を積まずに regions を直接書き換える) を挟む操作では、確定後にこの関数を引数なしで呼ぶと「変更後」の状態が積まれてしまい Undo が機能しない。
 * 呼び出し側でドラッグ開始時に取った `snapshot()` の結果を precapturedSnapshot として渡すことで、変更前の状態を積める
 *
 * @param precapturedSnapshot 操作開始時点で別途 `snapshot()` を取っておいた場合に渡す (ドラッグ確定時など)
 */
export function pushHistory(precapturedSnapshot?: HistorySnapshot): void {
    // 80件超は古いものから捨てる (青天井に積むと長時間作業で重くなる)
    historyUndoStack.value = [...historyUndoStack.value.slice(-80), precapturedSnapshot ?? snapshot()];
    historyRedoStack.value = [];
    isProjectDirty.value = true;
}


/**
 * Undo: 直近の状態に戻す。Redo 側に現在状態を積んでおく
 */
export function undo(): void {
    const previous = historyUndoStack.value.at(-1);
    if (previous === undefined) {
        return;
    }
    historyUndoStack.value = historyUndoStack.value.slice(0, -1);
    historyRedoStack.value = [...historyRedoStack.value, snapshot()];
    restoreSnapshot(previous);
    isProjectDirty.value = true;
}


/**
 * Redo: Undo で押し戻したぶんをやり直す
 */
export function redo(): void {
    const next = historyRedoStack.value.at(-1);
    if (next === undefined) {
        return;
    }
    historyRedoStack.value = historyRedoStack.value.slice(0, -1);
    historyUndoStack.value = [...historyUndoStack.value, snapshot()];
    restoreSnapshot(next);
    isProjectDirty.value = true;
}


/**
 * 履歴をすべて空にする。
 * エディタを開き直すときに過去履歴を持ち越したくないので使う
 */
export function clearHistory(): void {
    historyUndoStack.value = [];
    historyRedoStack.value = [];
}
