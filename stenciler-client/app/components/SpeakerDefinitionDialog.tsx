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
    rectSortingStrategy,
    SortableContext,
    sortableKeyboardCoordinates,
    useSortable,
    verticalListSortingStrategy,
} from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import {
    Button,
    Checkbox,
    Input,
    Modal,
    ModalBody,
    ModalContent,
    ModalFooter,
    ModalHeader,
    Tooltip,
} from '@heroui/react';
import { Icon } from '@iconify-icon/react';
import { useEffect, useState } from 'react';

import Utils from '~/utils';
import { createTagId } from '~/utils/regions';

import styles from './SpeakerDefinitionDialog.module.scss';

import type { DragEndEvent } from '@dnd-kit/core';
import type { SpeakerKind, SpeakerTag } from '~/types';


export type SpeakerDefinitionItem = {
    id: string;
    name: string;
    color: string;
    order: number;
    isSolo: boolean;
    kind: SpeakerKind;
    tags: SpeakerTag[];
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
 * 話者に紐づくタグ 1 件分の編集チップ。
 * ドラッグハンドルで同一話者内の並び順を変更できる
 */
function SortableTagChip({
    tag,
    speakerId,
    onTagNameChange,
    onRemoveTag,
}: {
    tag: SpeakerTag;
    speakerId: string;
    onTagNameChange: (speakerId: string, tagId: string, name: string) => void;
    onRemoveTag: (speakerId: string, tagId: string) => void;
}) {
    const {
        attributes,
        listeners,
        setNodeRef,
        transform,
        transition,
        isDragging,
    } = useSortable({ id: tag.id });

    const chipStyle = {
        transform: CSS.Transform.toString(transform),
        transition,
    };

    return (
        <div
            ref={setNodeRef}
            style={chipStyle}
            className={[
                styles['speaker-definition-dialog__tag-chip'],
                isDragging === true ? styles['speaker-definition-dialog__tag-chip--dragging'] : '',
            ].join(' ')}
        >
            <Tooltip content="ドラッグして並べ替え" placement="top">
                <button
                    type="button"
                    className={styles['speaker-definition-dialog__tag-drag-handle']}
                    aria-label={`${tag.name || 'タグ'} の順序を変更`}
                    {...attributes}
                    {...listeners}
                >
                    <Icon icon="solar:hamburger-menu-bold" width={12} />
                </button>
            </Tooltip>
            <input
                type="text"
                aria-label="タグ名"
                // タグ追加直後にダイアログ側 useEffect から querySelector で参照してフォーカスを当てる
                data-tag-input-id={tag.id}
                className={styles['speaker-definition-dialog__tag-input']}
                value={tag.name}
                placeholder="タグ名"
                onChange={(event) => onTagNameChange(speakerId, tag.id, event.target.value)}
            />
            <button
                type="button"
                aria-label={`${tag.name || 'タグ'} を削除`}
                className={styles['speaker-definition-dialog__tag-remove']}
                onClick={() => onRemoveTag(speakerId, tag.id)}
            >
                <Icon icon="solar:close-circle-bold" width={14} />
            </button>
        </div>
    );
}

/**
 * 1 話者ぶんのタグ一覧。話者カードとは別の DndContext で横並びチップの並べ替えを扱う
 */
function SortableTagList({
    speakerId,
    tags,
    onTagNameChange,
    onRemoveTag,
    onReorderTags,
    onAddTag,
}: {
    speakerId: string;
    tags: SpeakerTag[];
    onTagNameChange: (speakerId: string, tagId: string, name: string) => void;
    onRemoveTag: (speakerId: string, tagId: string) => void;
    onReorderTags: (speakerId: string, oldIndex: number, newIndex: number) => void;
    onAddTag: (speakerId: string) => void;
}) {
    const tagSensors = useSensors(
        useSensor(PointerSensor, {
            activationConstraint: { distance: 6 },
        }),
        useSensor(KeyboardSensor, {
            coordinateGetter: sortableKeyboardCoordinates,
        }),
    );

    const handleTagDragEnd = (event: DragEndEvent): void => {
        const { active, over } = event;
        if (over === null || active.id === over.id) {
            return;
        }

        const oldIndex = tags.findIndex((tag) => tag.id === active.id);
        const newIndex = tags.findIndex((tag) => tag.id === over.id);
        if (oldIndex < 0 || newIndex < 0) {
            return;
        }

        onReorderTags(speakerId, oldIndex, newIndex);
    };

    return (
        <DndContext sensors={tagSensors} collisionDetection={closestCenter} onDragEnd={handleTagDragEnd}>
            <SortableContext items={tags.map((tag) => tag.id)} strategy={rectSortingStrategy}>
                <div className={styles['speaker-definition-dialog__tag-list']}>
                    {tags.map((tag) => (
                        <SortableTagChip
                            key={tag.id}
                            tag={tag}
                            speakerId={speakerId}
                            onTagNameChange={onTagNameChange}
                            onRemoveTag={onRemoveTag}
                        />
                    ))}
                    <button
                        type="button"
                        className={styles['speaker-definition-dialog__tag-add']}
                        onClick={() => onAddTag(speakerId)}
                    >
                        <Icon icon="solar:add-circle-bold" width={14} />
                        <span>タグを追加</span>
                    </button>
                </div>
            </SortableContext>
        </DndContext>
    );
}

/**
 * 話者オブジェクト1件分の編集カード。
 * ドラッグハンドル・名前・色・タグ・削除を1つのオブジェクト UI としてまとめる
 */
function SortableSpeakerCard({
    speaker,
    index,
    colorPresets,
    onNameChange,
    onColorChange,
    onKindChange,
    onRemove,
    onAddTag,
    onTagNameChange,
    onRemoveTag,
    onReorderTags,
    canRemove,
}: {
    speaker: SpeakerDefinitionItem;
    index: number;
    colorPresets: string[];
    onNameChange: (id: string, name: string) => void;
    onColorChange: (id: string, color: string) => void;
    onKindChange: (id: string, kind: SpeakerKind) => void;
    onRemove: (id: string) => void;
    onAddTag: (speakerId: string) => void;
    onTagNameChange: (speakerId: string, tagId: string, name: string) => void;
    onRemoveTag: (speakerId: string, tagId: string) => void;
    onReorderTags: (speakerId: string, oldIndex: number, newIndex: number) => void;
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

                {/* ***** 種別切替: 誰の声か特定できない人声 (ガヤ・モブ) をまとめるトラックか ***** */}
                <div className={styles['speaker-definition-dialog__kind-section']}>
                    <Checkbox
                        size="sm"
                        isSelected={speaker.kind === 'other'}
                        onValueChange={(value) => onKindChange(speaker.id, value === true ? 'other' : 'normal')}
                    >
                        <span className={styles['speaker-definition-dialog__kind-label']}>
                            「その他」トラックにする (ガヤ・判別できない音声)
                        </span>
                    </Checkbox>
                    <p className={styles['speaker-definition-dialog__kind-caption']}>
                        誰の声か特定できない人声をまとめてマスクするトラックです。他の話者のオーバーラップ判定に使われ、書き出し対象の初期選択からは外れます
                    </p>
                </div>

                {/* ***** タグ管理: 同一話者の中で『吐息』『歌唱』のような枝分かれを残すための任意ラベル ***** */}
                <div className={styles['speaker-definition-dialog__tag-section']}>
                    <div className={styles['speaker-definition-dialog__tag-section-header']}>
                        <Icon icon="solar:tag-bold" width={14} />
                        <span>タグ</span>
                        <span className={styles['speaker-definition-dialog__tag-section-caption']}>
                            同一話者の中で別ラベルとして残したい区間に付与
                        </span>
                    </div>
                    <SortableTagList
                        speakerId={speaker.id}
                        tags={speaker.tags}
                        onTagNameChange={onTagNameChange}
                        onRemoveTag={onRemoveTag}
                        onReorderTags={onReorderTags}
                        onAddTag={onAddTag}
                    />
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

    // 「タグを追加」直後にその名前入力欄へフォーカスを移すための一時記憶。
    // レンダー反映後に useEffect で querySelector で要素を引いてフォーカスを当て、消費したら null に戻す
    const [pendingFocusTagId, setPendingFocusTagId] = useState<string | null>(null);

    useEffect(() => {
        if (pendingFocusTagId === null) {
            return;
        }
        // Modal の中身は document.body 直下 (Portal) に出ているので、root の document から探す
        const input = document.querySelector(`input[data-tag-input-id="${pendingFocusTagId}"]`);
        if (input instanceof HTMLInputElement) {
            input.focus();
        }
        // フォーカスを当てたら (見つからなくても) 一度きりの動作として消費する
        setPendingFocusTagId(null);
    }, [pendingFocusTagId, speakers]);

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

    const updateSpeakerKind = (id: string, kind: SpeakerKind): void => {
        onSpeakersChange(speakers.map((speaker) => (
            speaker.id === id ? { ...speaker, kind } : speaker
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
                kind: 'normal' as const,
                tags: [],
            },
        ].map((speaker, order) => ({ ...speaker, order })));
    };

    const addTag = (speakerId: string): void => {
        // タグは話者ごとに独立。追加時は空名のまま生成し、ユーザーが直後に入力する想定
        const newTagId = createTagId();
        onSpeakersChange(speakers.map((speaker) => (
            speaker.id === speakerId
                ? { ...speaker, tags: [...speaker.tags, { id: newTagId, name: '' }] }
                : speaker
        )));
        // 名前無しのタグは反映時に切り捨てられるため、追加直後に名前入力欄へフォーカスして即入力を促す
        setPendingFocusTagId(newTagId);
    };

    const updateTagName = (speakerId: string, tagId: string, name: string): void => {
        onSpeakersChange(speakers.map((speaker) => (
            speaker.id === speakerId
                ? {
                    ...speaker,
                    tags: speaker.tags.map((tag) => (tag.id === tagId ? { ...tag, name } : tag)),
                }
                : speaker
        )));
    };

    const removeTag = (speakerId: string, tagId: string): void => {
        // タグ削除はダイアログ内でのみ。リージョンの tagId 参照は反映時に親側で null へ落とす
        onSpeakersChange(speakers.map((speaker) => (
            speaker.id === speakerId
                ? { ...speaker, tags: speaker.tags.filter((tag) => tag.id !== tagId) }
                : speaker
        )));
    };

    const reorderTags = (speakerId: string, oldIndex: number, newIndex: number): void => {
        onSpeakersChange(speakers.map((speaker) => (
            speaker.id === speakerId
                ? { ...speaker, tags: arrayMove(speaker.tags, oldIndex, newIndex) }
                : speaker
        )));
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
                                                    onKindChange={updateSpeakerKind}
                                                    onRemove={removeSpeaker}
                                                    onAddTag={addTag}
                                                    onTagNameChange={updateTagName}
                                                    onRemoveTag={removeTag}
                                                    onReorderTags={reorderTags}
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
