import { Slider, Tooltip } from '@heroui/react';

import {
    MAX_PIXELS_PER_SECOND,
    MAX_TRACK_HEIGHT,
    MIN_PIXELS_PER_SECOND,
    MIN_TRACK_HEIGHT,
} from '~/constants';
import { pixelsPerSecond, trackHeight } from '~/stores/editor';
import { markProjectDirty } from '~/utils/project';
import { setTimelineZoom } from '~/utils/timeline-zoom';


/**
 * タイムライン右下に固定で浮かぶ縦横ズームコントロール。
 *
 * 設計意図:
 *  - 縦スライダー (トラック高さ) は画面の **右辺** に沿って縦方向に伸びる
 *  - 横スライダー (時間軸) は画面の **下辺** に沿って横方向に伸びる
 *  - 角を共有する「逆 L 字」配置。スクロールバーの隣に座って、操作する軸と伸びる方向が一致する。
 *  - 囲み枠やバックドロップは敷かず、スライダーそのものだけを置いて視界を邪魔しない
 */
/** @useSignals */
export default function FloatingZoom() {
    return (
        <>
            {/* ***** 縦スライダー: 右辺に沿って縦に伸ばす ***** */}
            <Tooltip content="縦方向ズーム (トラック高さ)" placement="left">
                <div className="pointer-events-auto absolute bottom-6 right-3 z-30">
                    <Slider
                        aria-label="縦方向ズーム"
                        size="sm"
                        orientation="vertical"
                        className="h-40"
                        minValue={MIN_TRACK_HEIGHT}
                        maxValue={MAX_TRACK_HEIGHT}
                        step={4}
                        value={trackHeight.value}
                        onChange={(value) => {
                            if (typeof value === 'number') {
                                trackHeight.value = value;
                                markProjectDirty();
                            }
                        }}
                    />
                </div>
            </Tooltip>

            {/* ***** 横スライダー: 下辺に沿って横に伸ばす ***** */}
            <Tooltip content="横方向ズーム (タイムライン)" placement="top">
                <div className="pointer-events-auto absolute bottom-3 right-12 z-30">
                    <Slider
                        aria-label="横方向ズーム"
                        size="sm"
                        className="w-40"
                        minValue={MIN_PIXELS_PER_SECOND}
                        maxValue={MAX_PIXELS_PER_SECOND}
                        step={4}
                        value={pixelsPerSecond.value}
                        onChange={(value) => {
                            // HeroUI の Slider は範囲選択時だけ配列を返すため、単一値 UI では数値だけを反映する
                            if (typeof value === 'number') {
                                setTimelineZoom(value);
                            }
                        }}
                    />
                </div>
            </Tooltip>
        </>
    );
}
