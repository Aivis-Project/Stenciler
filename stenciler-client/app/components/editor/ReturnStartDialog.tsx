import { Button, Modal, ModalBody, ModalContent, ModalFooter, ModalHeader } from '@heroui/react';
import { Icon } from '@iconify-icon/react';

import { useSnackbar } from '~/contexts/snackbar';
import { isProjectDirty, isReturnStartDialogOpen, isSaving } from '~/stores/editor';
import { saveProject } from '~/utils/project';
import { returnToStartScreen } from '~/utils/start';


/**
 * 開始画面に戻る際の確認ダイアログ。
 * 保存状態に関わらず常に表示し、誤操作による離脱を防ぐ
 */
/** @useSignals */
export default function ReturnStartDialog() {
    const { show: showSnackbar } = useSnackbar();
    const isDirty = isProjectDirty.value === true;

    return (
        <Modal
            isOpen={isReturnStartDialogOpen.value}
            onOpenChange={(open) => { isReturnStartDialogOpen.value = open; }}
        >
            <ModalContent>
                <ModalHeader>開始画面に戻る</ModalHeader>
                <ModalBody>
                    <p className="text-sm leading-7 text-app-light">
                        {isDirty === true
                            ? '未保存のプロジェクト変更があります。開始画面に戻る前にプロジェクトを保存してください。'
                            : '開始画面に戻ります。エディタの作業状態は失われます。'}
                    </p>
                </ModalBody>
                <ModalFooter>
                    <Button
                        variant="flat"
                        startContent={<Icon icon="solar:close-circle-bold" width={18} />}
                        onPress={() => { isReturnStartDialogOpen.value = false; }}
                    >キャンセル</Button>
                    <Button
                        variant="flat"
                        startContent={isSaving.value === true ? undefined : <Icon icon="solar:diskette-bold" width={18} />}
                        isLoading={isSaving.value}
                        isDisabled={isSaving.value}
                        onPress={() => {
                            void saveProject(showSnackbar).then((isSaved) => {
                                // SaveFilePicker キャンセルや書き込み失敗時は確認ダイアログを開いたままにする
                                if (isSaved === true) {
                                    returnToStartScreen();
                                }
                            });
                        }}
                    >{isSaving.value === true ? '保存中...' : '保存して戻る'}</Button>
                    <Button
                        color={isDirty === true ? 'danger' : 'primary'}
                        variant="flat"
                        startContent={<Icon icon={isDirty === true ? 'solar:trash-bin-trash-bold' : 'solar:arrow-left-bold'} width={18} />}
                        onPress={returnToStartScreen}
                    >{isDirty === true ? '破棄して戻る' : '戻る'}</Button>
                </ModalFooter>
            </ModalContent>
        </Modal>
    );
}
