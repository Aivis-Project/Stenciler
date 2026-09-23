import {
    Button,
    Checkbox,
    Modal,
    ModalBody,
    ModalContent,
    ModalFooter,
    ModalHeader,
    Progress,
    RadioGroup,
    Radio,
} from '@heroui/react';
import { Icon } from '@iconify-icon/react';
import { computed, signal } from '@preact/signals-react';
import { useEffect, useRef } from 'react';

import { useSnackbar } from '~/contexts/snackbar';
import {
    exportProgress,
    isExportDialogOpen,
    isExporting,
    orderedSpeakers,
} from '~/stores/editor';
import {
    buildDefaultExportFilter,
    exportConcatenatedZip,
    exportSegmentZip,
    summarizeExportOverlap,
} from '~/utils/export';

import styles from './ExportFilterDialog.module.scss';

import type { ExportFilter, ExportMode } from '~/utils/export';


/** 書き出しモード Radio のラベル折り返し用 classNames (説明文は選択中モードだけ別枠で表示) */
const exportModeRadioClassNames = {
    base: styles['export-filter-dialog__mode-radio'],
    labelWrapper: styles['export-filter-dialog__mode-radio-label-wrapper'],
};

/** 選択中の書き出しモードに応じて表示する説明文 */
const exportModeDescriptions: Record<ExportMode, string> = {
    segments: '選択した区間ごとにファイルを分割して書き出します。同一話者・同一タグで短い無音だけ隔てて隣接している区間は1つの FLAC ファイルにまとめ、区間間には元の無音の長さを保ちます。',
    'segments-strict': '選択した区間ごとにファイルを分割して書き出します。短い無音で隣接していても区間をまとめず、1区間につき厳密に1つの FLAC ファイルに切り出します。',
    concatenated: '話者ごとに1つの FLAC ファイルへ連結します。短い無音で隣接する同一タグの区間は元の間隔を保ち、発話のまとまりどうしの間だけ 1.5 秒の無音を挟みます。',
};


/**
 * 「音声書き出し」前にユーザーに対象話者・タグ・モードを選ばせるダイアログ。
 *
 * 設計意図:
 *  - ダイアログを開いた瞬間に「全話者・全タグ ON」のフィルタを初期化することで、何も操作しなくても今までと
 *    同じ「全部書き出し」になる
 *  - 話者単位 / タグ単位を二段チェックボックスツリーで表現し、書き出し後の TTS 学習素材選別が機械化しやすい
 *    (例: 「話者Aのタグなしだけ書き出して TTS 学習」「話者Bの歌唱だけ書き出して別データセット」など)
 *  - エクスポート用フィルタは「ダイアログを閉じるまでのローカル状態」にとどめ、グローバルストアに残さない
 */
/** @useSignals */
export default function ExportFilterDialog() {
    const { show: showSnackbar } = useSnackbar();

    // ダイアログ内のローカル signal: 書き出しモードと、話者ごとに ON のタグ ID 集合
    const modeRef = useRef(signal<ExportMode>('segments'));
    const bitDepthRef = useRef(signal<16 | 24>(16));
    const filterRef = useRef(signal<ExportFilter>({ speakerTagSelections: new Map() }));
    const mode = modeRef.current;
    const bitDepth = bitDepthRef.current;
    const filter = filterRef.current;

    // 現在の選択で書き出した場合の「重なりなし / 重なりあり」件数。書き出し前の最終検収として常時表示する
    const overlapSummaryRef = useRef(computed(() => summarizeExportOverlap(filterRef.current.value, modeRef.current.value)));
    const overlapSummary = overlapSummaryRef.current;

    // ダイアログが開かれた瞬間に、現在の話者構成から「全選択」の初期フィルタを組み直す
    useEffect(() => {
        if (isExportDialogOpen.value === true) {
            filter.value = buildDefaultExportFilter();
            mode.value = 'segments';
            bitDepth.value = 16;
        }
        // 開閉トリガーは isExportDialogOpen の値変化なので、それだけを依存に持たせる
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [isExportDialogOpen.value]);

    const closeDialog = () => { isExportDialogOpen.value = false; };

    // 話者全体の ON/OFF を切り替える。OFF にすると当該話者のタグ集合を空にする (= 何も含めない)
    const toggleSpeaker = (speakerId: string, isChecked: boolean): void => {
        const nextMap = new Map(filter.value.speakerTagSelections);
        if (isChecked === true) {
            const speaker = orderedSpeakers.value.find((item) => item.id === speakerId);
            if (speaker === undefined) {
                return;
            }
            const allTagIds: Array<string | null> = [null, ...speaker.tags.map((tag) => tag.id)];
            nextMap.set(speakerId, new Set<string | null>(allTagIds));
        } else {
            nextMap.set(speakerId, new Set<string | null>());
        }
        filter.value = { speakerTagSelections: nextMap };
    };

    // 個別タグ ON/OFF を切り替える。`tagIdOrNull = null` はタグなし (= 通常発話) の切替
    const toggleTag = (speakerId: string, tagIdOrNull: string | null, isChecked: boolean): void => {
        const nextMap = new Map(filter.value.speakerTagSelections);
        const previousSet = nextMap.get(speakerId) ?? new Set<string | null>();
        const nextSet = new Set<string | null>(previousSet);
        if (isChecked === true) {
            nextSet.add(tagIdOrNull);
        } else {
            nextSet.delete(tagIdOrNull);
        }
        nextMap.set(speakerId, nextSet);
        filter.value = { speakerTagSelections: nextMap };
    };

    const runExport = async (): Promise<void> => {
        if (isExporting.value === true) {
            return;
        }
        // バリデーション: 何も選択されていなければエラー通知して閉じない
        const totalSelected = Array.from(filter.value.speakerTagSelections.values())
            .reduce((sum, set) => sum + set.size, 0);
        if (totalSelected === 0) {
            showSnackbar('warning', '書き出し対象に少なくとも 1 つ選択してください。');
            return;
        }
        if (mode.value === 'concatenated') {
            await exportConcatenatedZip(showSnackbar, filter.value, bitDepth.value);
        } else {
            await exportSegmentZip(showSnackbar, filter.value, mode.value, bitDepth.value);
        }
        // 書き出し成否に関わらずダイアログは閉じる (失敗時のメッセージは Snackbar に出す)
        closeDialog();
    };

    return (
        <Modal
            size="2xl"
            isOpen={isExportDialogOpen.value}
            isDismissable={isExporting.value === false}
            isKeyboardDismissDisabled={isExporting.value}
            onOpenChange={(open) => {
                if (isExporting.value === false) {
                    isExportDialogOpen.value = open;
                }
            }}
            classNames={{
                base: 'my-2 sm:my-4',
                wrapper: styles['export-filter-dialog__modal-wrapper'],
                header: styles['export-filter-dialog__modal-header'],
                body: styles['export-filter-dialog__modal-body'],
                footer: styles['export-filter-dialog__modal-footer'],
            }}
        >
            <ModalContent className={styles['export-filter-dialog__modal-content']}>
                <ModalHeader className="flex flex-col gap-1">
                    <span>音声書き出し</span>
                    <p className="text-sm font-normal text-app-placeholder">
                        書き出すモード・話者・タグを選択して、ZIP に固める内容を絞り込めます
                    </p>
                </ModalHeader>
                <ModalBody className={styles['export-filter-dialog__modal-body']}>
                    {/* ***** 書き出しモード切替 ***** */}
                    <div className={`${styles['export-filter-dialog__section']} ${styles['export-filter-dialog__section--mode']}`}>
                        <div className={styles['export-filter-dialog__section-title']}>書き出しモード</div>
                        <RadioGroup
                            className={styles['export-filter-dialog__mode-group']}
                            classNames={{ wrapper: styles['export-filter-dialog__mode-group-wrapper'] }}
                            orientation="vertical"
                            value={mode.value}
                            onValueChange={(value) => { mode.value = value as ExportMode; }}
                        >
                            <Radio classNames={exportModeRadioClassNames} value="segments">
                                区間ごとに分割
                            </Radio>
                            <Radio classNames={exportModeRadioClassNames} value="segments-strict">
                                区間ごとに分割 (厳密)
                            </Radio>
                            <Radio classNames={exportModeRadioClassNames} value="concatenated">
                                話者ごとに連結
                            </Radio>
                        </RadioGroup>
                        <p className={styles['export-filter-dialog__mode-description']}>
                            {exportModeDescriptions[mode.value]}
                        </p>
                        <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
                            <span>音声の精度</span>
                            <RadioGroup
                                aria-label="FLAC のビット深度"
                                orientation="horizontal"
                                size="sm"
                                value={String(bitDepth.value)}
                                onValueChange={(value) => { bitDepth.value = value === '24' ? 24 : 16; }}
                                isDisabled={isExporting.value}
                            >
                                <Radio value="16">16bit (標準)</Radio>
                                <Radio value="24">24bit (元音声の精度を保持)</Radio>
                            </RadioGroup>
                        </div>
                    </div>

                    {/* ***** 話者 × タグ ツリー ***** */}
                    <div className={`${styles['export-filter-dialog__section']} ${styles['export-filter-dialog__section--target']}`}>
                        <div className={styles['export-filter-dialog__section-header']}>
                            <div className={styles['export-filter-dialog__section-title']}>
                                書き出し対象 (話者・タグ)
                            </div>
                            {/* 他話者マスクとの交差から導出した内訳。微小な被りの見落としをここで検収できる */}
                            <div className={styles['export-filter-dialog__overlap-summary']}>
                                <span>他話者との重なりなし {overlapSummary.value.cleanCount}件</span>
                                <span className={styles['export-filter-dialog__overlap-summary-separator']}>/</span>
                                <span className={overlapSummary.value.overlappedCount > 0 ? styles['export-filter-dialog__overlap-summary-warn'] : undefined}>
                                    重なりあり {overlapSummary.value.overlappedCount}件
                                </span>
                            </div>
                        </div>
                        <div className={styles['export-filter-dialog__tree']}>
                            {orderedSpeakers.value.map((speaker) => {
                                const tagSelection = filter.value.speakerTagSelections.get(speaker.id) ?? new Set<string | null>();
                                const totalTagCount = speaker.tags.length + 1; // +1 はタグなし
                                const isAllSelected = tagSelection.size >= totalTagCount;
                                const isPartiallySelected = tagSelection.size > 0 && isAllSelected === false;
                                return (
                                    <div key={speaker.id} className={styles['export-filter-dialog__speaker-block']}>
                                        <div
                                            className={styles['export-filter-dialog__speaker-row']}
                                            style={{ borderLeftColor: speaker.color }}
                                        >
                                            <Checkbox
                                                isSelected={isAllSelected}
                                                isIndeterminate={isPartiallySelected}
                                                onValueChange={(value) => toggleSpeaker(speaker.id, value)}
                                            >
                                                <span className={styles['export-filter-dialog__speaker-name']}>
                                                    {speaker.name}
                                                </span>
                                            </Checkbox>
                                        </div>
                                        <div className={styles['export-filter-dialog__tag-row']}>
                                            {/* タグなし (通常発話) */}
                                            <Checkbox
                                                size="sm"
                                                isSelected={tagSelection.has(null)}
                                                onValueChange={(value) => toggleTag(speaker.id, null, value)}
                                            >
                                                <span className={styles['export-filter-dialog__tag-label']}>
                                                    タグなし (通常発話)
                                                </span>
                                            </Checkbox>
                                            {speaker.tags.map((tag) => (
                                                <Checkbox
                                                    key={tag.id}
                                                    size="sm"
                                                    isSelected={tagSelection.has(tag.id)}
                                                    onValueChange={(value) => toggleTag(speaker.id, tag.id, value)}
                                                >
                                                    <span className={styles['export-filter-dialog__tag-label']}>
                                                        <Icon icon="solar:tag-bold" width={12} />
                                                        <span>{tag.name || '(無名タグ)'}</span>
                                                    </span>
                                                </Checkbox>
                                            ))}
                                        </div>
                                    </div>
                                );
                            })}
                        </div>
                    </div>
                </ModalBody>
                <ModalFooter>
                    {/* 書き出し中は、ボタンの左に FLAC への変換と ZIP へのまとめの進み具合を出す */}
                    {exportProgress.value !== null && (
                        <Progress
                            className="mr-2 min-w-0 flex-1 self-center"
                            classNames={{ label: 'text-sm', value: 'text-sm' }}
                            size="sm"
                            color="primary"
                            aria-label="書き出しの進み具合"
                            label={exportProgress.value.phase === 'encode' ? '音声を FLAC に変換しています' : 'ZIP ファイルにまとめています'}
                            value={exportProgress.value.percent}
                            showValueLabel={true}
                        />
                    )}
                    <Button
                        variant="flat"
                        isDisabled={isExporting.value}
                        startContent={<Icon icon="solar:close-circle-bold" width={18} />}
                        onPress={closeDialog}
                    >閉じる</Button>
                    <Button
                        color="primary"
                        isLoading={isExporting.value}
                        isDisabled={isExporting.value}
                        startContent={isExporting.value === true ? undefined : <Icon icon="solar:export-bold" width={18} />}
                        onPress={() => void runExport()}
                    >{isExporting.value === true ? '書き出し中...' : '書き出す'}</Button>
                </ModalFooter>
            </ModalContent>
        </Modal>
    );
}
