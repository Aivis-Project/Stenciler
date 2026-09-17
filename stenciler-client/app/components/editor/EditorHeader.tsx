import { Button, Slider, Switch, Tooltip } from '@heroui/react';
import { Icon } from '@iconify-icon/react';

import {
    MAX_PLAYBACK_RATE,
    MIN_PLAYBACK_RATE,
} from '~/constants';
import { useSnackbar } from '~/contexts/snackbar';
import {
    durationSec,
    editingSpeakers,
    isEditorReady,
    isExportDialogOpen,
    isClustering,
    isExporting,
    isPaused,
    isPlaying,
    isReturnStartDialogOpen,
    isSaving,
    isShortcutDialogOpen,
    isSnapEnabled,
    isSpeakerDialogOpen,
    historyRedoStack,
    historyUndoStack,
    orderedSpeakers,
    playbackRate,
    playheadSec,
} from '~/stores/editor';
import { runCluster } from '~/utils/api';
import { formatTime } from '~/utils/format';
import { redo, undo } from '~/utils/history';
import { pausePlayback, seekToProjectEnd, seekToProjectStart, setPlaybackRate, togglePlayStop } from '~/utils/playback';
import { markProjectDirty, saveProject } from '~/utils/project';
import { formatPauseShortcut, formatShortcut, getModKeyLabel } from '~/utils/shortcut-label';


/**
 * エディタ上部のヘッダー。
 * DAW 流のレイアウト: 左=Undo/Redo, 中央=再生コントロール, 右=保存/音声書き出し/戻る/話者設定
 */
/** @useSignals */
export default function EditorHeader() {
    const { show: showSnackbar } = useSnackbar();
    const modKey = getModKeyLabel();

    const openSpeakerDialog = () => {
        editingSpeakers.value = orderedSpeakers.value.map((speaker) => ({ ...speaker }));
        isSpeakerDialogOpen.value = true;
    };

    const onReturnStart = () => {
        isReturnStartDialogOpen.value = true;
    };

    const canUndo = historyUndoStack.value.length > 0;
    const canRedo = historyRedoStack.value.length > 0;

    return (
        <header className={[
            'flex h-[72px] shrink-0 items-center gap-2 border-b border-app bg-app-dark/95 px-3 transition-opacity',
            isEditorReady.value === false ? 'pointer-events-none opacity-45' : '',
        ].join(' ')}>
            {/* ***** 左ブロック: 取り消し系 ***** */}
            <div className="flex items-center gap-1">
                <Button
                    className="mr-2"
                    variant="flat"
                    startContent={<Icon icon="solar:restart-bold" width={18} />}
                    onPress={onReturnStart}
                >開始画面へ戻る</Button>
                <Tooltip content={`元に戻す (${formatShortcut(modKey, 'Z')})`}>
                    <Button isIconOnly variant="flat" isDisabled={canUndo === false} aria-label="元に戻す" onPress={undo}>
                        <Icon icon="solar:undo-left-bold" width={20} />
                    </Button>
                </Tooltip>
                <Tooltip content={`やり直し (${formatShortcut(modKey, 'Shift', 'Z')})`}>
                    <Button isIconOnly variant="flat" isDisabled={canRedo === false} aria-label="やり直し" onPress={redo}>
                        <Icon icon="solar:undo-right-bold" width={20} />
                    </Button>
                </Tooltip>
            </div>

            {/* ***** 中央ブロック: 再生コントロール + 時刻 + スナップ ***** */}
            <div className="mx-auto flex items-center gap-3">
                <div className="flex items-center gap-1.5">
                    <Tooltip content={`プロジェクト先頭へ移動 (${formatShortcut(modKey, 'Shift', '←')})`}>
                        <Button
                            isIconOnly
                            variant="flat"
                            aria-label="プロジェクト先頭へ移動"
                            onPress={seekToProjectStart}
                        >
                            <Icon icon="solar:skip-previous-bold" width={20} />
                        </Button>
                    </Tooltip>
                    <Tooltip content={`プロジェクト末尾へ移動 (${formatShortcut(modKey, 'Shift', '→')})`}>
                        <Button
                            isIconOnly
                            variant="flat"
                            aria-label="プロジェクト末尾へ移動"
                            onPress={seekToProjectEnd}
                        >
                            <Icon icon="solar:skip-next-bold" width={20} />
                        </Button>
                    </Tooltip>
                    <Tooltip content={isPlaying.value === true ? '停止 (Space)' : '再生 (Space)'}>
                        <Button
                            isIconOnly
                            color="primary"
                            aria-label={isPlaying.value === true ? '停止' : '再生'}
                            onPress={togglePlayStop}
                        >
                            <Icon icon={isPlaying.value === true ? 'solar:stop-bold' : 'solar:play-bold'} width={22} />
                        </Button>
                    </Tooltip>
                    <Tooltip content={`一時停止 (${formatPauseShortcut()})`}>
                        <Button
                            isIconOnly
                            variant="flat"
                            isDisabled={isPlaying.value === false}
                            aria-label="一時停止"
                            onPress={pausePlayback}
                        >
                            <Icon icon="solar:pause-bold" width={22} />
                        </Button>
                    </Tooltip>
                </div>
                <div className="min-w-[210px] rounded-lg bg-app-light px-4 py-1.5 leading-tight">
                    <div className="font-mono text-2xl">
                        {formatTime(playheadSec.value)}
                        {isPaused.value === true && isPlaying.value === false && playheadSec.value > 0 && (
                            <span className="ml-1.5 text-xs font-sans text-app-placeholder">一時停止</span>
                        )}
                    </div>
                    <div className="text-xs text-app-placeholder">/ {formatTime(durationSec.value)}</div>
                </div>
                <Tooltip content="再生速度" placement="bottom">
                    <div className="flex w-36 flex-col gap-1 rounded-lg bg-app-light px-3 py-2">
                        <div className="flex items-center justify-between text-xs text-app-placeholder">
                            <span>速度</span>
                            <span className="font-mono text-app-light">{playbackRate.value.toFixed(2)}x</span>
                        </div>
                        <Slider
                            aria-label="再生速度"
                            size="sm"
                            minValue={MIN_PLAYBACK_RATE}
                            maxValue={MAX_PLAYBACK_RATE}
                            step={0.05}
                            value={playbackRate.value}
                            onChange={(value) => {
                                if (typeof value === 'number') {
                                    setPlaybackRate(value);
                                }
                            }}
                        />
                    </div>
                </Tooltip>
                <div className="flex items-center gap-2 rounded-lg bg-app-light px-3 py-2">
                    <Switch
                        size="sm"
                        isSelected={isSnapEnabled.value}
                        onValueChange={(value) => {
                            isSnapEnabled.value = value;
                            markProjectDirty();
                        }}
                    >スナップ</Switch>
                </div>
            </div>

            {/* ***** 右ブロック: 自動検出・保存・音声書き出し・話者設定 ***** */}
            <div className="flex items-center gap-2">
                <Tooltip content="手動で囲った範囲を手がかりに、全話者のリージョンをまとめて自動検出する (未編集の旧提案は置き換える)">
                    <Button
                        variant="flat"
                        isLoading={isClustering.value}
                        isDisabled={isClustering.value}
                        startContent={isClustering.value === true ? undefined : <Icon icon="solar:magic-stick-3-bold" width={18} />}
                        onPress={() => void runCluster(showSnackbar)}
                    >{isClustering.value === true ? '自動検出中...' : '自動検出'}</Button>
                </Tooltip>
                <Tooltip content={`プロジェクトを保存 (${formatShortcut(modKey, 'S')})`}>
                    <Button
                        color="primary"
                        isLoading={isSaving.value}
                        isDisabled={isSaving.value}
                        startContent={isSaving.value === true ? undefined : <Icon icon="solar:diskette-bold" width={18} />}
                        onPress={() => void saveProject(showSnackbar)}
                    >{isSaving.value === true ? '保存中...' : '保存'}</Button>
                </Tooltip>
                <Tooltip content="書き出すモード・話者・タグを選択して FLAC 音声を ZIP に固める">
                    <Button
                        variant="flat"
                        isLoading={isExporting.value}
                        isDisabled={isExporting.value}
                        startContent={isExporting.value === true ? undefined : <Icon icon="solar:export-bold" width={18} />}
                        onPress={() => { isExportDialogOpen.value = true; }}
                    >音声書き出し</Button>
                </Tooltip>
                <Tooltip content="話者の追加・削除・並び替え">
                    <Button
                        variant="flat"
                        startContent={<Icon icon="solar:users-group-rounded-bold" width={18} />}
                        onPress={openSpeakerDialog}
                    >話者設定</Button>
                </Tooltip>
                <Tooltip content="ショートカット一覧">
                    <Button
                        isIconOnly
                        variant="flat"
                        aria-label="ショートカット一覧"
                        onPress={() => { isShortcutDialogOpen.value = true; }}
                    >
                        <Icon icon="solar:keyboard-bold" width={20} />
                    </Button>
                </Tooltip>
            </div>
        </header>
    );
}
