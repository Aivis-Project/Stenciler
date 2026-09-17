import { Button, Tooltip } from '@heroui/react';
import { Icon } from '@iconify-icon/react';
import { useRef } from 'react';

import { TRACK_HEADER_WIDTH } from '~/constants';
import { useSnackbar } from '~/contexts/snackbar';
import {
    inflightRegion,
    isMarqueeSelecting,
    isPlaying,
    isRegionContextMenuOpen,
    pixelsPerSecond,
    regions,
    soloSpeakerIds,
    speakers,
    timelineWidth,
    trackHeight,
} from '~/stores/editor';
import { seek, startPlayback } from '~/utils/playback';
import { addRegion, deleteRegions } from '~/utils/regions';
import { beginMarqueeSelection, clearRegionSelection } from '~/utils/selection';
import { snapSecond } from '~/utils/snapping';

import RegionItem from './RegionItem';

import type { Speaker } from '~/types';


type TrackRowProps = {
    speaker: Speaker;
    waveformElement: React.ReactNode;
};


/** トラック上のドラッグを「ただのシーククリック」と「リージョン作成」に分ける閾値 (px) */
const DRAG_REGION_THRESHOLD_PX = 4;


/**
 * 1話者ぶんのトラック行。
 *
 * 操作:
 *  - クリック → シーク (プレイヘッドが移動)
 *  - クリック + ドラッグ (マウス押下中もシークが追随)
 *  - ドラッグ距離が閾値を超えたら、その時点から `inflightRegion` を表示しはじめ、
 *    マウスがリアルタイムに動くたびに範囲を伸縮する。離した瞬間にリージョンを確定する
 *  - 矢印キーは別途シークだけを行うため、ここでは作成しない (フックで実装)
 *
 * 設計意図: 「ドラッグの真っ最中に何ができているか見えない」状態をなくす。
 * 確定前の範囲をプレビューとして描画することで、DAW で範囲選択するときの安心感を出す
 */
/** @useSignals */
export default function TrackRow({ speaker, waveformElement }: TrackRowProps) {
    const { show: showSnackbar } = useSnackbar();
    const trackBodyRef = useRef<HTMLDivElement | null>(null);
    const dragStateRef = useRef<{
        active: boolean;
        startSec: number;
        startClientX: number;
        currentSec: number;
        hasExceededThreshold: boolean;
        pointerId: number;
    }>({
        active: false,
        startSec: 0,
        startClientX: 0,
        currentSec: 0,
        hasExceededThreshold: false,
        pointerId: -1,
    });

    const soloIds = soloSpeakerIds.value;
    const hasAnySolo = soloIds.size > 0;
    const isThisTrackDimmed = hasAnySolo === true && soloIds.has(speaker.id) === false;

    // 進行中の新規ドラッグがこのトラックのものなら、半透明のプレビューを描く
    const inflight = inflightRegion.value;
    const inflightForThisTrack = inflight !== null && inflight.speakerId === speaker.id
        ? {
            leftPx: Math.min(inflight.startSec, inflight.endSec) * pixelsPerSecond.value,
            widthPx: Math.max(2, Math.abs(inflight.endSec - inflight.startSec) * pixelsPerSecond.value),
        }
        : null;

    const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
        // 通常マウスでないボタン (中 / 右クリック) は無視
        if (event.button !== 0) {
            return;
        }
        // リージョン右クリックメニュー表示中は、貫通したクリックでシークを動かさない
        if (isRegionContextMenuOpen.value === true) {
            return;
        }
        // Shift + ドラッグは矩形選択 (新規リージョン作成やシークより優先)
        if (event.shiftKey === true) {
            event.preventDefault();
            beginMarqueeSelection(event.clientX, event.clientY);
            return;
        }
        const rect = event.currentTarget.getBoundingClientRect();
        const localX = event.clientX - rect.left;
        const second = snapSecond(localX / pixelsPerSecond.value);

        dragStateRef.current = {
            active: true,
            startSec: second,
            startClientX: event.clientX,
            currentSec: second,
            hasExceededThreshold: false,
            pointerId: event.pointerId,
        };
        (event.currentTarget as HTMLElement).setPointerCapture?.(event.pointerId);
        // 最初のクリックで即シークが動く (DAW 流)
        seek(second);
        clearRegionSelection();
    };

    const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
        // 矩形選択中はトラック側の新規作成ドラッグを走らせない
        if (isMarqueeSelecting.value === true) {
            return;
        }
        const state = dragStateRef.current;
        if (state.active === false) {
            return;
        }
        const rect = event.currentTarget.getBoundingClientRect();
        const localX = event.clientX - rect.left;
        const second = snapSecond(localX / pixelsPerSecond.value);
        state.currentSec = second;
        if (state.hasExceededThreshold === false
            && Math.abs(event.clientX - state.startClientX) >= DRAG_REGION_THRESHOLD_PX) {
            state.hasExceededThreshold = true;
        }
        // ドラッグ中も常にシーク位置を追随させる
        seek(second);
        // 閾値超過後はリアルタイムで「作成中の選択範囲」を表示
        if (state.hasExceededThreshold === true) {
            inflightRegion.value = {
                speakerId: speaker.id,
                startSec: state.startSec,
                endSec: second,
            };
        }
    };

    const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
        if (isMarqueeSelecting.value === true) {
            return;
        }
        const state = dragStateRef.current;
        if (state.active === false) {
            return;
        }
        state.active = false;
        (event.currentTarget as HTMLElement).releasePointerCapture?.(event.pointerId);
        inflightRegion.value = null;
        // 距離が閾値を超えていれば、リージョンとして確定する
        if (state.hasExceededThreshold === true) {
            addRegion(speaker.id, state.startSec, state.currentSec);
        }
    };

    const onPointerCancel = () => {
        dragStateRef.current.active = false;
        inflightRegion.value = null;
    };

    // この話者の自動検出の提案 (まだ人が手を入れていない区間) だけを消す
    // 誰も喋っていない箇所に出た誤検出は、手動で置き直したあとに残ってしまうため、手動リージョンを守ったまま提案だけを片付ける入口を用意している
    const deleteAutoRegions = () => {
        const autoRegionIds = new Set(
            regions.value
                .filter((region) => region.speakerId === speaker.id && region.origin === 'auto')
                .map((region) => region.id),
        );
        if (autoRegionIds.size === 0) {
            showSnackbar('warning', `${speaker.name} には自動検出の提案が残っていません。手動で置いた区間や編集済みの区間はこのボタンでは消えません。`);
            return;
        }
        deleteRegions(autoRegionIds);
        showSnackbar('success', `${speaker.name} の自動検出の提案${autoRegionIds.size}件を削除しました。手動で置いた区間や編集済みの区間は残っています。`);
    };

    const toggleSolo = () => {
        speakers.value = speakers.value.map((item) => (
            item.id === speaker.id ? { ...item, isSolo: !item.isSolo } : item
        ));
        // 再生中だけソロ Automation を再スケジュールする (停止中に勝手に再生開始しない)
        if (isPlaying.value === true) {
            void startPlayback().catch((error) => {
                // ソロ切り替え後の再生の組み直しに失敗したことはコンソールへ残す
                console.error('Failed to start playback:', error);
            });
        }
    };

    return (
        <div
            className={[
                'flex border-t border-app transition-opacity',
                isThisTrackDimmed === true ? 'opacity-45' : '',
            ].join(' ')}
            style={{
                // 行全体の幅 = ヘッダー幅 + タイムライン幅。これにより水平スクロールが発生する
                width: TRACK_HEADER_WIDTH + timelineWidth.value,
                height: trackHeight.value,
            }}
        >
            {/* ***** 左側: 話者ヘッダー (左端 sticky で常に見える) ***** */}
            <aside
                className="sticky left-0 z-30 flex min-w-0 shrink-0 flex-col justify-between border-r border-app bg-app-light px-3 py-3"
                style={{ width: TRACK_HEADER_WIDTH, borderLeft: '3px solid ' + speaker.color }}
            >
                <div className="min-w-0">
                    <div className="flex items-center gap-2">
                        <span className="h-3 w-3 shrink-0 rounded-full" style={{ backgroundColor: speaker.color }} />
                        <span className="truncate text-sm font-bold">{speaker.name}</span>
                        <span className="ml-auto text-xs text-app-placeholder">{(speaker.order + 1).toString().padStart(2, '0')}</span>
                    </div>
                    <div className="mt-2 flex gap-2">
                        <Tooltip content="ソロ再生">
                            <Button
                                size="sm"
                                isIconOnly
                                color={speaker.isSolo === true ? 'primary' : 'default'}
                                aria-label={`${speaker.name} をソロ再生`}
                                onPress={toggleSolo}
                            >
                                <Icon icon="solar:volume-loud-bold" width={18} />
                            </Button>
                        </Tooltip>
                        <Tooltip content="この話者の自動検出の提案だけを削除 (手動で置いた区間や編集済みの区間は残す)">
                            <Button
                                size="sm"
                                isIconOnly
                                aria-label={`${speaker.name} の自動検出の提案だけを削除`}
                                onPress={deleteAutoRegions}
                            >
                                <Icon icon="solar:trash-bin-minimalistic-bold" width={18} />
                            </Button>
                        </Tooltip>
                    </div>
                </div>
            </aside>

            {/* ***** 右側: 波形 + リージョン (timelineWidth で実幅を持ち、水平スクロール対象になる) ***** */}
            <div
                ref={trackBodyRef}
                role="button"
                tabIndex={0}
                aria-label={`${speaker.name} のタイムライン`}
                className="relative shrink-0 bg-app-dark"
                style={{ width: timelineWidth.value }}
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onPointerCancel={onPointerCancel}
                onContextMenu={(event) => event.preventDefault()}
            >
                {waveformElement}
                {regions.value
                    .filter((region) => region.speakerId === speaker.id)
                    .map((region) => (
                        <RegionItem
                            key={region.id}
                            region={region}
                            speakerColor={speaker.color}
                        />
                    ))}
                {/* ***** 新規ドラッグ作成中の半透明プレビュー ***** */}
                {inflightForThisTrack !== null && (
                    <div
                        aria-hidden
                        className="pointer-events-none absolute top-3 h-[calc(100%-24px)] rounded-md border border-dashed border-white/60"
                        style={{
                            left: inflightForThisTrack.leftPx,
                            width: inflightForThisTrack.widthPx,
                            backgroundColor: `${speaker.color}40`,
                        }}
                    />
                )}
            </div>
        </div>
    );
}
