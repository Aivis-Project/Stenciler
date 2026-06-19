import { Button, Modal, ModalBody, ModalContent, ModalFooter, ModalHeader } from '@heroui/react';
import { Icon } from '@iconify-icon/react';

import { useSnackbar } from '~/contexts/snackbar';
import { isProjectDirty, isReturnStartDialogOpen, isSaving } from '~/stores/editor';
import { saveProject } from '~/utils/project';
import { returnToStartScreen } from '~/utils/start';


/**
 * 開始画面に戻る際の「未保存変更を破棄するか」確認ダイアログ。
 * 保存済みなら表示されない (ヘッダー側で直接 returnToStartScreen を呼ぶ)
 */
/** @useSignals */
export default function ReturnStartDialog() {
    const { show: showSnackbar } = useSnackbar();

    return (
        <Modal
            isOpen={isReturnStartDialogOpen.value}
            onOpenChange={(open) => { isReturnStartDialogOpen.value = open; }}
        >
            <ModalContent>
                <ModalHeader>開始画面に戻る</ModalHeader>
                <ModalBody>
                    <p className="text-sm leading-7 text-app-light">
                        未保存のプロジェクト変更があります。開始画面に戻る前に保存するか、このまま変更を破棄してください。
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
                        onPress={() => {
                            void saveProject(showSnackbar).then(() => {
                                if (isProjectDirty.value === false) {
                                    returnToStartScreen();
                                }
                            });
                        }}
                    >保存して戻る</Button>
                    <Button
                        color="danger"
                        variant="flat"
                        startContent={<Icon icon="solar:trash-bin-trash-bold" width={18} />}
                        onPress={returnToStartScreen}
                    >破棄して戻る</Button>
                </ModalFooter>
            </ModalContent>
        </Modal>
    );
}
