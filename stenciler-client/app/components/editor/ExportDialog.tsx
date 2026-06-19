import { Button, Modal, ModalBody, ModalContent, ModalFooter, ModalHeader } from '@heroui/react';
import { Icon } from '@iconify-icon/react';

import { useSnackbar } from '~/contexts/snackbar';
import { isExportDialogOpen, isExporting } from '~/stores/editor';
import { exportConcatenatedZip, exportProjectJSON, exportSegmentZip } from '~/utils/export';


/**
 * 出力ダイアログ。
 * プロジェクト JSON、セグメント分割 FLAC zip、連結 FLAC zip の3つを選んで書き出す
 */
/** @useSignals */
export default function ExportDialog() {
    const { show: showSnackbar } = useSnackbar();

    return (
        <Modal isOpen={isExportDialogOpen.value} onOpenChange={(open) => { isExportDialogOpen.value = open; }}>
            <ModalContent>
                <ModalHeader>出力</ModalHeader>
                <ModalBody>
                    <p className="text-sm leading-7 text-app-light">
                        プロジェクト JSON または話者ごとの FLAC を出力します。プロジェクトの上書き保存は右上の「保存」から実行してください。
                    </p>
                    <div className="grid gap-3">
                        <Button
                            variant="flat"
                            startContent={<Icon icon="solar:download-bold" width={18} />}
                            onPress={() => void exportProjectJSON(showSnackbar)}
                        >プロジェクト JSON を出力</Button>
                        <Button
                            variant="flat"
                            isLoading={isExporting.value}
                            isDisabled={isExporting.value}
                            startContent={isExporting.value === true ? undefined : <Icon icon="solar:zip-file-bold" width={18} />}
                            onPress={() => void exportSegmentZip(showSnackbar)}
                        >話者ごとの分割 FLAC を出力</Button>
                        <Button
                            variant="flat"
                            isLoading={isExporting.value}
                            isDisabled={isExporting.value}
                            startContent={isExporting.value === true ? undefined : <Icon icon="solar:archive-bold" width={18} />}
                            onPress={() => void exportConcatenatedZip(showSnackbar)}
                        >話者ごとの連結 FLAC を出力</Button>
                    </div>
                </ModalBody>
                <ModalFooter>
                    <Button
                        variant="flat"
                        startContent={<Icon icon="solar:close-circle-bold" width={18} />}
                        onPress={() => { isExportDialogOpen.value = false; }}
                    >閉じる</Button>
                </ModalFooter>
            </ModalContent>
        </Modal>
    );
}
