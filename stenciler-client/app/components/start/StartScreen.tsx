import { Button, Progress } from '@heroui/react';
import { Icon } from '@iconify-icon/react';
import { useEffect, useRef } from 'react';

import { useSnackbar } from '~/contexts/snackbar';
import {
    isLoadingProject,
    loadingProgress,
    isPreprocessDialogOpen,
    isStartDropActive,
    canStartEditor,
    isEditorReady,
    startAudioFile,
    startProjectFile,
    startProjectMode,
} from '~/stores/editor';
import Utils from '~/utils';
import { isSupportedAudioFile, shouldShowLocalFileError } from '~/utils/picker';
import {
    selectStartAudio,
    selectStartAudioWithPicker,
    selectStartProject,
    selectStartProjectWithPicker,
    selectNewProject,
    startEditorSession,
} from '~/utils/start';


/**
 * スタート画面コンポーネント。
 * 「前処理ダイアログを開く」「音声を選ぶ」「プロジェクト導線を選ぶ」「開始する」の四つだけを扱う。
 *
 * 設計意図: エディタ画面とは完全に分離されたコンテキストとし、
 * ここの状態がエディタ動作中に紛れ込まないようにする
 */
/** @useSignals */
export default function StartScreen() {
    const { show: showSnackbar } = useSnackbar();
    const audioInputRef = useRef<HTMLInputElement | null>(null);
    const projectInputRef = useRef<HTMLInputElement | null>(null);

    useEffect(() => {
        // ドラッグオーバー中はスタート画面の見た目を変えるが、終了時に解除し損ねるとずっと点灯する
        const reset = () => {
            isStartDropActive.value = false;
        };
        window.addEventListener('blur', reset);
        return () => window.removeEventListener('blur', reset);
    }, []);

    const onDrop = async (event: React.DragEvent<HTMLElement>) => {
        event.preventDefault();
        isStartDropActive.value = false;
        if (isEditorReady.value === true) {
            return;
        }
        const files = Array.from(event.dataTransfer.files);
        const droppedAudio = files.find((file) => isSupportedAudioFile(file));
        const droppedProject = files.find((file) => file.name.endsWith('.json'));
        try {
            if (droppedAudio !== undefined) {
                selectStartAudio(droppedAudio, null, showSnackbar);
            }
            if (droppedProject !== undefined) {
                await selectStartProject(droppedProject, null, showSnackbar);
            }
            if (droppedAudio === undefined && droppedProject === undefined) {
                showSnackbar('warning', '音声ファイルまたは Stenciler プロジェクト JSON をドロップしてください。');
            }
        } catch (error) {
            console.error('Failed to load dropped files:', error);
            if (shouldShowLocalFileError(error) === true) {
                showSnackbar('error', 'ドロップされたファイルの読み込みに失敗しました。ファイル形式を確認してください。');
            }
        }
    };

    return (
        <section
            className="flex h-full items-center justify-center overflow-auto p-4"
            onDragOver={(event) => {
                event.preventDefault();
                isStartDropActive.value = true;
            }}
            onDragLeave={() => {
                isStartDropActive.value = false;
            }}
            onDrop={(event) => void onDrop(event)}
        >
            <input
                ref={audioInputRef}
                aria-label="音声ファイル入力"
                type="file"
                accept=".flac,.wav,.mp3"
                className="absolute h-px w-px opacity-0"
                onChange={(event) => {
                    const file = event.target.files?.[0] ?? null;
                    if (file !== null) {
                        selectStartAudio(file, null, showSnackbar);
                    }
                    event.currentTarget.value = '';
                }}
            />
            <input
                ref={projectInputRef}
                aria-label="プロジェクトファイル入力"
                type="file"
                accept="application/json,.json"
                className="absolute h-px w-px opacity-0"
                onChange={(event) => {
                    const file = event.target.files?.[0] ?? null;
                    if (file !== null) {
                        void selectStartProject(file, null, showSnackbar);
                    }
                    event.currentTarget.value = '';
                }}
            />

            <div className={[
                'mx-auto w-full max-w-5xl rounded-lg border border-dashed p-6 transition',
                isStartDropActive.value ? 'border-app-primary bg-app-primary/10' : 'border-app-light bg-app-light/40',
            ].join(' ')}>
                {/* タイトル: アイコン+タイトルを横並び、説明文を下に分離。テキストはアイコンの右ではなく
                    タイトル直下に配置することで、視線が「アイコン+タイトル → 説明文」と素直に流れる */}
                <div className="flex flex-col items-center text-center">
                    <div className="flex items-center justify-center gap-3">
                        <Icon icon="solar:soundwave-bold" width={42} className="shrink-0 text-app-primary" />
                        <h1 className="text-3xl font-bold leading-none">Stenciler</h1>
                    </div>
                    <p className="mt-4 max-w-4xl text-sm leading-6 text-app-light">
                        編集する音声ファイルと、既存プロジェクトファイルまたは新規プロジェクトを選択します。<br/>
                        音量を揃えたり長い無音を短くして切り出しやすくするために、事前に音声ファイルの前処理を行うことをおすすめします。
                    </p>
                </div>

                <div className="mt-5 grid items-stretch gap-4 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
                    <div className="flex h-full flex-col rounded-lg border border-app bg-app-dark/50 p-4 text-center">
                        <div className="flex flex-1 flex-col items-center justify-center">
                            <Icon icon="solar:magic-stick-3-bold" width={30} className="text-app-primary" />
                            <h2 className="mt-3 font-bold">音声を聞きやすく整える</h2>
                            <p className="mt-3 max-w-md text-sm leading-6 text-app-light">
                                音量を揃え、長い無音を短くした FLAC を作成します。<br/>
                                編集を始める前に、まず前処理を通すことをおすすめします。
                            </p>
                            <Button
                                className="mt-5 w-full justify-center"
                                color="primary"
                                startContent={<Icon icon="solar:download-bold" width={18} />}
                                onPress={() => { isPreprocessDialogOpen.value = true; }}
                            >
                                音声ファイルの前処理を行う
                            </Button>
                        </div>
                    </div>

                    <div className="rounded-lg border border-app bg-app-dark/50 p-4">
                        <div className="flex items-start gap-3">
                            <Icon icon="solar:folder-open-bold" width={24} className="mt-1 shrink-0 text-app-primary" />
                            <div>
                                <h2 className="font-bold">音声とプロジェクトを選択</h2>
                                <p className="mt-2 text-sm leading-6 text-app-light">
                                    音声とプロジェクトを選択すると、エディタを開始できます。<br/>
                                    ファイルはこの枠内へまとめてドラッグ&ドロップして選択できます。
                                </p>
                            </div>
                        </div>

                        <div className="mt-4 grid grid-cols-1 gap-3">
                            <div className={[
                                'rounded-lg border p-3 transition',
                                startAudioFile.value === null ? 'border-transparent bg-app-light' : 'border-app-primary bg-app-primary/10 ring-1 ring-app-primary',
                            ].join(' ')}>
                                <div className="flex items-center gap-3">
                                    <Icon icon="solar:music-note-3-bold" width={22} className="text-app-primary" />
                                    <div className="min-w-0 flex-1">
                                        <div className="text-sm font-bold">音声ファイル</div>
                                        <div className={[
                                            'truncate text-xs',
                                            startAudioFile.value === null ? 'text-app-placeholder' : 'text-app-primary',
                                        ].join(' ')}>{startAudioFile.value?.name ?? '.flac が選択されていません'}</div>
                                    </div>
                                    {startAudioFile.value !== null && <Icon icon="solar:check-circle-bold" width={20} className="shrink-0 text-app-primary" />}
                                    <Button
                                        size="sm"
                                        color={startAudioFile.value === null ? 'primary' : 'default'}
                                        variant={startAudioFile.value === null ? 'solid' : 'flat'}
                                        startContent={<Icon icon="solar:folder-open-bold" width={16} />}
                                        onPress={() => {
                                            if (Utils.canUseOpenFilePicker() === true) {
                                                void selectStartAudioWithPicker(showSnackbar);
                                            } else {
                                                audioInputRef.current?.click();
                                            }
                                        }}
                                    >音声を選択</Button>
                                </div>
                            </div>

                            <div className="grid grid-cols-2 gap-3">
                                <button
                                    type="button"
                                    className={[
                                        'rounded-lg border p-3 text-left transition',
                                        startProjectMode.value === 'existing' ? 'border-app-primary bg-app-primary/10 ring-1 ring-app-primary' : 'border-app bg-app-light hover:border-app-light',
                                    ].join(' ')}
                                    onClick={() => {
                                        if (Utils.canUseOpenFilePicker() === true) {
                                            void selectStartProjectWithPicker(showSnackbar);
                                        } else {
                                            projectInputRef.current?.click();
                                        }
                                    }}
                                >
                                    <div className="flex items-center gap-2 text-sm font-bold">
                                        <Icon icon="solar:document-bold" width={18} />
                                        既存プロジェクトを使う
                                        {startProjectMode.value === 'existing' && <Icon icon="solar:check-circle-bold" width={18} className="ml-auto text-app-primary" />}
                                    </div>
                                    <div className={[
                                        'mt-2 truncate text-xs',
                                        startProjectMode.value === 'existing' ? 'text-app-primary' : 'text-app-placeholder',
                                    ].join(' ')}>{startProjectFile.value?.name ?? '.stenciler.json が選択されていません'}</div>
                                </button>
                                <button
                                    type="button"
                                    className={[
                                        'rounded-lg border p-3 text-left transition',
                                        startProjectMode.value === 'new' ? 'border-app-primary bg-app-primary/10 ring-1 ring-app-primary' : 'border-app bg-app-light hover:border-app-light',
                                    ].join(' ')}
                                    onClick={() => selectNewProject(showSnackbar)}
                                >
                                    <div className="flex items-center gap-2 text-sm font-bold">
                                        <Icon icon="solar:document-add-bold" width={18} />
                                        新規プロジェクトで開始
                                        {startProjectMode.value === 'new' && <Icon icon="solar:check-circle-bold" width={18} className="ml-auto text-app-primary" />}
                                    </div>
                                    <div className="mt-2 text-xs text-app-placeholder">選択した音声に対して新しいプロジェクトファイルを作成します</div>
                                </button>
                            </div>
                        </div>
                    </div>
                </div>

                <div className="mt-5 flex items-center justify-between gap-4 rounded-lg bg-app-dark/60 p-3">
                    {/* 読み込み中は開始条件の代わりに進み具合を出す (長い音声ではデコードと検出に数分かかるため) */}
                    {isLoadingProject.value === true && loadingProgress.value !== null ? (
                        <Progress
                            className="min-w-0 flex-1"
                            classNames={{ label: 'text-sm', value: 'text-sm' }}
                            size="sm"
                            color="primary"
                            aria-label="読み込みの進み具合"
                            label={loadingProgress.value.phase === 'decode'
                                ? '音声を読み込んでいます'
                                : '発話と歌唱・音楽を検出しています (長い音声では数分かかります)'}
                            value={loadingProgress.value.percent ?? 0}
                            isIndeterminate={loadingProgress.value.percent === null}
                            showValueLabel={loadingProgress.value.percent !== null}
                        />
                    ) : (
                        <div className="flex min-w-0 flex-wrap items-center gap-3 text-sm">
                            <span className="font-bold text-app-normal">開始条件</span>
                            <span className={[
                                'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1',
                                startAudioFile.value === null ? 'bg-app-light text-app-placeholder' : 'bg-app-primary/15 text-app-primary',
                            ].join(' ')}>
                                <Icon icon={startAudioFile.value === null ? 'solar:close-circle-bold' : 'solar:check-circle-bold'} width={17} />
                                {startAudioFile.value === null ? '音声未選択' : '音声選択済み'}
                            </span>
                            <span className={[
                                'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1',
                                startProjectMode.value === 'none' ? 'bg-app-light text-app-placeholder' : 'bg-app-primary/15 text-app-primary',
                            ].join(' ')}>
                                <Icon icon={startProjectMode.value === 'none' ? 'solar:close-circle-bold' : 'solar:check-circle-bold'} width={17} />
                                {startProjectMode.value === 'none' ? 'プロジェクト未選択' : 'プロジェクト選択済み'}
                            </span>
                        </div>
                    )}
                    <Button
                        color="primary"
                        isDisabled={canStartEditor.value === false || isLoadingProject.value === true}
                        isLoading={isLoadingProject.value}
                        startContent={isLoadingProject.value === true ? undefined : <Icon icon="solar:play-bold" width={18} />}
                        onPress={() => void startEditorSession(showSnackbar)}
                    >{isLoadingProject.value === true ? '読み込んでいます' : 'エディタを開始'}</Button>
                </div>
            </div>
        </section>
    );
}
