import { Button, Modal, ModalBody, ModalContent, ModalFooter, ModalHeader } from '@heroui/react';
import { Icon } from '@iconify-icon/react';
import { useRef } from 'react';

import { useSnackbar } from '~/contexts/snackbar';
import {
    isPreprocessDialogOpen,
    isPreprocessDropActive,
    isPreprocessing,
    preprocessFile,
} from '~/stores/editor';
import { runPreprocess } from '~/utils/api';
import { isSupportedAudioFile } from '~/utils/picker';

import type { SnackbarShow } from '~/utils/types';


/**
 * 前処理ダイアログ内のファイル選択共通処理。
 * 拡張子チェックして preprocessFile に積む
 */
function selectPreprocessFile(file: File, showSnackbar: SnackbarShow): void {
    if (isSupportedAudioFile(file) === false) {
        showSnackbar('error', 'FLAC / WAV / MP3 の音声ファイルを選択してください。');
        return;
    }
    preprocessFile.value = file;
    showSnackbar('success', '前処理する音声ファイルを選択しました。');
}


/**
 * 前処理ユーティリティのダイアログ。
 * エディタ本体とは完全に独立した「FLAC を作るだけ」のツール
 */
/** @useSignals */
export default function PreprocessDialog() {
    const { show: showSnackbar } = useSnackbar();
    const preprocessInputRef = useRef<HTMLInputElement | null>(null);

    return (
        <Modal
            size="3xl"
            isDismissable={isPreprocessing.value === false}
            isKeyboardDismissDisabled={isPreprocessing.value}
            isOpen={isPreprocessDialogOpen.value}
            closeButton={(
                <Button
                    isIconOnly
                    size="sm"
                    variant="light"
                    isDisabled={isPreprocessing.value}
                    aria-label="閉じる"
                    onPress={() => { isPreprocessDialogOpen.value = false; }}
                >
                    <Icon icon="solar:close-circle-bold" width={18} />
                </Button>
            )}
            onOpenChange={(open) => {
                if (isPreprocessing.value === true) {
                    return;
                }
                isPreprocessDialogOpen.value = open;
            }}
        >
            <ModalContent>
                <ModalHeader>前処理ユーティリティ</ModalHeader>
                <ModalBody>
                    <input
                        ref={preprocessInputRef}
                        aria-label="前処理音声ファイル入力"
                        type="file"
                        accept=".flac,.wav,.mp3"
                        disabled={isPreprocessing.value}
                        className="absolute h-px w-px opacity-0"
                        onChange={(event) => {
                            const file = event.target.files?.[0] ?? null;
                            if (file !== null) {
                                selectPreprocessFile(file, showSnackbar);
                            }
                            event.currentTarget.value = '';
                        }}
                    />
                    <button
                        type="button"
                        disabled={isPreprocessing.value}
                        className={[
                            'flex min-h-48 flex-col items-center justify-center rounded-lg border border-dashed p-6 text-center transition',
                            isPreprocessing.value === true ? 'cursor-wait opacity-80' : '',
                            isPreprocessDropActive.value === true || preprocessFile.value !== null
                                ? 'border-app-primary bg-app-primary/10 ring-1 ring-app-primary'
                                : 'border-app-light bg-app-light/60',
                        ].join(' ')}
                        onClick={() => {
                            if (isPreprocessing.value === true) {
                                return;
                            }
                            preprocessInputRef.current?.click();
                        }}
                        onDragOver={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            if (isPreprocessing.value === true) {
                                return;
                            }
                            isPreprocessDropActive.value = true;
                        }}
                        onDragLeave={(event) => {
                            event.stopPropagation();
                            if (isPreprocessing.value === true) {
                                return;
                            }
                            isPreprocessDropActive.value = false;
                        }}
                        onDrop={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            if (isPreprocessing.value === true) {
                                return;
                            }
                            isPreprocessDropActive.value = false;
                            const file = Array.from(event.dataTransfer.files).find((item) => isSupportedAudioFile(item));
                            if (file !== undefined) {
                                selectPreprocessFile(file, showSnackbar);
                            } else {
                                showSnackbar('warning', '前処理する FLAC / WAV / MP3 ファイルをドロップしてください。');
                            }
                        }}
                    >
                        <Icon icon={preprocessFile.value === null ? 'solar:upload-bold' : 'solar:check-circle-bold'} width={42} className="text-app-primary" />
                        <div className="mt-4 text-lg font-bold">音声ファイルをドロップ</div>
                        <div className="mt-2 text-sm text-app-light">
                            {preprocessFile.value?.name ?? 'クリックして選択することもできます'}
                        </div>
                    </button>
                    <p className="text-sm leading-7 text-app-light">
                        発話と歌唱・音楽を検出し、ひとまとまりの発話ごとに音量を揃えた FLAC ファイルを出力します。<br/>
                        2.5 秒以上の長い無音は、発話前後の余韻やブレスを残して 2.0 秒に短縮されます。
                    </p>
                </ModalBody>
                <ModalFooter>
                    <Button
                        variant="flat"
                        isDisabled={isPreprocessing.value}
                        startContent={<Icon icon="solar:close-circle-bold" width={18} />}
                        onPress={() => { isPreprocessDialogOpen.value = false; }}
                    >閉じる</Button>
                    <Button
                        color="primary"
                        isLoading={isPreprocessing.value}
                        isDisabled={isPreprocessing.value || preprocessFile.value === null}
                        startContent={isPreprocessing.value === true ? undefined : <Icon icon="solar:download-bold" width={18} />}
                        onPress={() => void runPreprocess(showSnackbar)}
                    >{isPreprocessing.value === true ? '前処理を実行中...' : '前処理を開始'}</Button>
                </ModalFooter>
            </ModalContent>
        </Modal>
    );
}
