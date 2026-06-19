import { Button, Tooltip } from '@heroui/react';
import { Icon } from '@iconify-icon/react';
import { useRef } from 'react';

import { TRACK_HEADER_WIDTH } from '~/constants';
import { useSnackbar } from '~/contexts/snackbar';
import {
    clusteringSpeakerId,
    isPlaying,
    pixelsPerSecond,
    regions,
    selectedRegionId,
    soloSpeakerIds,
    speakers,
    timelineWidth,
    trackHeight,
} from '~/stores/editor';
import { runClusterForSpeaker } from '~/utils/api';
import { seek, startPlayback } from '~/utils/playback';
import { addRegion } from '~/utils/regions';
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
 * 左側に話者ヘッダー、右側に波形 + リージョン群を並べる。
 *
 * 操作:
 *  - クリック → シーク (プレイヘッドが移動)
 *  - クリック + ドラッグ (マウス押下中もシークが追随)
 *  - ドラッグ距離が閾値を超えたら、離した瞬間にリージョンを新規作成する
 *
 * 設計意図:
 *  - 「クリックだけでシーク」「ドラッグで矩形作成」「ドラッグ中もシーク線がついてくる」を1つの操作で両立。
 *  - DAW の作業感を維持するため、波形は親側 (差し込み) で描画し、リージョン操作と分離する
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
    const isClustering = clusteringSpeakerId.value === speaker.id;
    const isAnyClustering = clusteringSpeakerId.value !== null;

    const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
        // 通常マウスでないボタン (中 / 右クリック) は無視
        if (event.button !== 0) {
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
        selectedRegionId.value = null;
    };

    const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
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
    };

    const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
        const state = dragStateRef.current;
        if (state.active === false) {
            return;
        }
        state.active = false;
        (event.currentTarget as HTMLElement).releasePointerCapture?.(event.pointerId);
        // 距離が閾値を超えていれば、リージョンとして確定する
        if (state.hasExceededThreshold === true) {
            addRegion(speaker.id, state.startSec, state.currentSec);
        }
    };

    const onPointerCancel = () => {
        dragStateRef.current.active = false;
    };

    const toggleSolo = () => {
        speakers.value = speakers.value.map((item) => (
            item.id === speaker.id ? { ...item, isSolo: !item.isSolo } : item
        ));
        // 再生中だけソロ Automation を再スケジュールする (停止中に勝手に再生開始しない)
        if (isPlaying.value === true) {
            void startPlayback();
        }
    };

    return (
        <div
            className={[
                'grid border-t border-app transition-opacity',
                isThisTrackDimmed === true ? 'opacity-45' : '',
            ].join(' ')}
            style={{ gridTemplateColumns: `${TRACK_HEADER_WIDTH}px 1fr`, height: trackHeight.value }}
        >
            {/* ***** 左側: 話者ヘッダー ***** */}
            <aside className="sticky left-0 z-20 flex min-w-0 flex-col justify-between border-r border-app bg-app-light/95 px-3 py-3">
                <div className="min-w-0">
                    <div className="flex items-center gap-2">
                        <span className="h-3 w-3 shrink-0 rounded-full" style={{ backgroundColor: speaker.color }} />
                        <span className="truncate text-sm font-bold">{speaker.name}</span>
                        <span className="ml-auto text-xs text-app-placeholder">{speaker.order + 1}</span>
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
                        <Tooltip content="自動検出">
                            <Button
                                size="sm"
                                isIconOnly
                                variant="flat"
                                isLoading={isClustering}
                                isDisabled={isAnyClustering}
                                aria-label={`${speaker.name} のリージョンを自動検出`}
                                onPress={() => void runClusterForSpeaker(speaker.id, showSnackbar)}
                            >
                                <Icon icon="solar:magic-stick-3-bold" width={18} />
                            </Button>
                        </Tooltip>
                    </div>
                </div>
                <div className="text-xs text-app-placeholder">Push {speaker.order + 1}</div>
            </aside>

            {/* ***** 右側: 波形 + リージョン ***** */}
            <div
                ref={trackBodyRef}
                role="button"
                tabIndex={0}
                aria-label={`${speaker.name} のタイムライン`}
                className="relative overflow-hidden bg-app-dark"
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onPointerCancel={onPointerCancel}
                onContextMenu={(event) => event.preventDefault()}
            >
                <div className="relative h-full" style={{ width: timelineWidth.value }}>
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
                </div>
            </div>
        </div>
    );
}
