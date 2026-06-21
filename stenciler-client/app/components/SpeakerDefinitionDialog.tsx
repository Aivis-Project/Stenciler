import {
    closestCenter,
    DndContext,
    KeyboardSensor,
    PointerSensor,
    useSensor,
    useSensors,
} from '@dnd-kit/core';
import {
    arrayMove,
    SortableContext,
    sortableKeyboardCoordinates,
    useSortable,
    verticalListSortingStrategy,
} from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import {
    Button,
    Input,
    Modal,
    ModalBody,
    ModalContent,
    ModalFooter,
    ModalHeader,
    Tooltip,
} from '@heroui/react';
import { Icon } from '@iconify-icon/react';

import Utils from '~/utils';

import styles from './SpeakerDefinitionDialog.module.scss';

import type { DragEndEvent } from '@dnd-kit/core';


export type SpeakerDefinitionItem = {
    id: string;
    name: string;
    color: string;
    order: number;
    isSolo: boolean;
};

type SpeakerDefinitionDialogProps = {
    isOpen: boolean;
    onOpenChange: (open: boolean) => void;
    speakers: SpeakerDefinitionItem[];
    colorPresets: string[];
    onSpeakersChange: (speakers: SpeakerDefinitionItem[]) => void;
    onApply: () => void;
};

/**
 * 話者オブジェクト1件分の編集カード。
 * ドラッグハンドル・名前・色・削除を1つのオブジェクト UI としてまとめる
 */
function SortableSpeakerCard({
    speaker,
    index,
    colorPresets,
    onNameChange,
    onColorChange,
    onRemove,
    canRemove,
}: {
    speaker: SpeakerDefinitionItem;
    index: number;
    colorPresets: string[];
    onNameChange: (id: string, name: string) => void;
    onColorChange: (id: string, color: string) => void;
    onRemove: (id: string) => void;
    canRemove: boolean;
}) {
    const {
        attributes,
        listeners,
        setNodeRef,
        transform,
        transition,
        isDragging,
    } = useSortable({ id: speaker.id });

    const cardStyle = {
        transform: CSS.Transform.toString(transform),
        transition,
    };

    return (
        <div
            ref={setNodeRef}
            style={cardStyle}
            className={[
                styles['speaker-definition-dialog__card'],
                isDragging === true ? styles['speaker-definition-dialog__card--dragging'] : '',
            ].join(' ')}
        >
            <div
                className={styles['speaker-definition-dialog__card-accent']}
                style={{ backgroundColor: speaker.color }}
            />
            <Tooltip content="ドラッグして並べ替え" placement="left">
                <button
                    type="button"
                    className={styles['speaker-definition-dialog__drag-handle']}
                    aria-label={`${speaker.name} の順序を変更`}
                    {...attributes}
                    {...listeners}
                >
                    <Icon icon="solar:hamburger-menu-bold" width={18} />
                </button>
            </Tooltip>
            <div className={styles['speaker-definition-dialog__card-body']}>
                <div className={styles['speaker-definition-dialog__card-top']}>
                    <span className={styles['speaker-definition-dialog__index-badge']}>{index + 1}</span>
                    <Input
                        aria-label={`${index + 1} 番目の話者名`}
                        className={styles['speaker-definition-dialog__name-input']}
                        size="sm"
                        value={speaker.name}
                        onValueChange={(value) => onNameChange(speaker.id, value)}
                    />
                    <Tooltip content={canRemove === true ? '話者を削除' : '話者が1人のときは削除できません'} placement="top">
                        <Button
                            isIconOnly
                            size="sm"
                            color="danger"
                            variant="light"
                            className={styles['speaker-definition-dialog__delete-button']}
                            isDisabled={canRemove === false}
                            aria-label={`${speaker.name} を削除`}
                            onPress={() => onRemove(speaker.id)}
                        >
                            <Icon icon="solar:trash-bin-trash-bold" width={18} />
                        </Button>
                    </Tooltip>
                </div>
                <div className={styles['speaker-definition-dialog__color-row']} role="radiogroup" aria-label={`${speaker.name} の表示色`}>
                    {colorPresets.map((color) => {
                        const isSelected = speaker.color === color;

                        return (
                            <button
                                key={color}
                                type="button"
                                role="radio"
                                aria-checked={isSelected}
                                aria-label={`表示色 ${color}`}
                                className={[
                                    styles['speaker-definition-dialog__color-swatch'],
                                    isSelected === true ? styles['speaker-definition-dialog__color-swatch--selected'] : '',
                                ].join(' ')}
                                style={{ backgroundColor: color }}
                                onClick={() => onColorChange(speaker.id, color)}
                            >
                                {isSelected === true && (
                                    <span className={styles['speaker-definition-dialog__color-check']}>
                                        <Icon icon="solar:check-circle-bold" width={16} />
                                    </span>
                                )}
                            </button>
                        );
                    })}
                </div>
            </div>
        </div>
    );
}

/**
 * 話者定義ダイアログ。
 * OOUI に沿い、話者オブジェクトの一覧を中心に「追加・並べ替え・編集」を行う
 */
export default function SpeakerDefinitionDialog({
    isOpen,
    onOpenChange,
    speakers,
    colorPresets,
    onSpeakersChange,
    onApply,
}: SpeakerDefinitionDialogProps) {
    const sensors = useSensors(
        useSensor(PointerSensor, {
            activationConstraint: { distance: 6 },
        }),
        useSensor(KeyboardSensor, {
            coordinateGetter: sortableKeyboardCoordinates,
        }),
    );

    const updateSpeakerName = (id: string, name: string): void => {
        onSpeakersChange(speakers.map((speaker) => (
            speaker.id === id ? { ...speaker, name } : speaker
        )));
    };

    const updateSpeakerColor = (id: string, color: string): void => {
        onSpeakersChange(speakers.map((speaker) => (
            speaker.id === id ? { ...speaker, color } : speaker
        )));
    };

    const removeSpeaker = (id: string): void => {
        if (speakers.length <= 1) {
            return;
        }

        onSpeakersChange(
            speakers
                .filter((speaker) => speaker.id !== id)
                .map((speaker, order) => ({ ...speaker, order })),
        );
    };

    const addSpeaker = (): void => {
        const nextIndex = speakers.length;

        onSpeakersChange([
            ...speakers,
            {
                id: `speaker-${Utils.createUUID()}`,
                name: `話者${nextIndex + 1}`,
                color: colorPresets[nextIndex % colorPresets.length],
                order: nextIndex,
                isSolo: false,
            },
        ].map((speaker, order) => ({ ...speaker, order })));
    };

    const handleDragEnd = (event: DragEndEvent): void => {
        const { active, over } = event;
        if (over === null || active.id === over.id) {
            return;
        }

        const oldIndex = speakers.findIndex((speaker) => speaker.id === active.id);
        const newIndex = speakers.findIndex((speaker) => speaker.id === over.id);
        if (oldIndex < 0 || newIndex < 0) {
            return;
        }

        onSpeakersChange(
            arrayMove(speakers, oldIndex, newIndex).map((speaker, order) => ({ ...speaker, order })),
        );
    };

    return (
        <Modal size="2xl" isOpen={isOpen} onOpenChange={onOpenChange} scrollBehavior="inside">
            <ModalContent>
                <ModalHeader className="flex flex-col gap-1">
                    <span>話者設定</span>
                    <p className="text-sm font-normal text-app-placeholder">タイムラインに並ぶ話者オブジェクトの名前・色・順序を編集します</p>
                </ModalHeader>
                <ModalBody className={styles['speaker-definition-dialog__modal-body']}>
                    <div className={styles['speaker-definition-dialog__body']}>
                        <div className={styles['speaker-definition-dialog__section-header']}>
                            <span className={styles['speaker-definition-dialog__section-title']}>話者一覧</span>
                            <span className={styles['speaker-definition-dialog__section-caption']}>{speakers.length} 件</span>
                        </div>

                        <div className={styles['speaker-definition-dialog__scroll-area']}>
                            {speakers.length === 0 ? (
                                <div className={styles['speaker-definition-dialog__empty']}>
                                    話者がまだありません。下のボタンから最初の話者を追加してください。
                                </div>
                            ) : (
                                <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
                                    <SortableContext items={speakers.map((speaker) => speaker.id)} strategy={verticalListSortingStrategy}>
                                        <div className={styles['speaker-definition-dialog__list']}>
                                            {speakers.map((speaker, index) => (
                                                <SortableSpeakerCard
                                                    key={speaker.id}
                                                    speaker={speaker}
                                                    index={index}
                                                    colorPresets={colorPresets}
                                                    onNameChange={updateSpeakerName}
                                                    onColorChange={updateSpeakerColor}
                                                    onRemove={removeSpeaker}
                                                    canRemove={speakers.length > 1}
                                                />
                                            ))}
                                        </div>
                                    </SortableContext>
                                </DndContext>
                            )}
                        </div>

                        <button type="button" className={styles['speaker-definition-dialog__add-card']} onClick={addSpeaker}>
                            <Icon icon="solar:add-circle-bold" width={20} className={styles['speaker-definition-dialog__add-card-icon']} />
                            <span>話者を追加</span>
                        </button>
                    </div>
                </ModalBody>
                <ModalFooter>
                    <Button variant="flat" startContent={<Icon icon="solar:close-circle-bold" width={18} />} onPress={() => onOpenChange(false)}>閉じる</Button>
                    <Button color="primary" startContent={<Icon icon="solar:check-circle-bold" width={18} />} onPress={onApply}>反映</Button>
                </ModalFooter>
            </ModalContent>
        </Modal>
    );
}
