import { Slider, Tooltip } from '@heroui/react';
import { Icon } from '@iconify-icon/react';

import {
    MAX_PIXELS_PER_SECOND,
    MAX_TRACK_HEIGHT,
    MIN_PIXELS_PER_SECOND,
    MIN_TRACK_HEIGHT,
} from '~/constants';
import { pixelsPerSecond, trackHeight } from '~/stores/editor';


/**
 * タイムライン右下に常時浮かぶ縦横ズームコントロール。
 *
 * 設計意図:
 *  - 縦スライダー (トラック高さ) は縦方向に伸ばし、横スライダー (時間軸) は横方向に伸ばす。
 *    「直角定規」のように向きと操作方向が一致することで直感的になる。
 *  - 上に「アイコン」を載せて、何のスライダーかを瞬時に区別できるようにする
 */
/** @useSignals */
export default function FloatingZoom() {
    return (
        <div
            className="pointer-events-auto absolute bottom-4 right-4 z-30 flex items-end gap-3 rounded-xl border border-app bg-app-light/95 p-3 shadow-card backdrop-blur"
            role="group"
            aria-label="タイムラインズーム"
        >
            {/* ***** 縦スライダー (トラック高さ) ***** */}
            <Tooltip content="縦方向ズーム (トラック高さ)" placement="left">
                <div className="flex flex-col items-center gap-2">
                    <Icon icon="solar:posts-carousel-vertical-bold" width={16} className="text-app-light" />
                    <Slider
                        aria-label="縦方向ズーム"
                        size="sm"
                        orientation="vertical"
                        className="h-32"
                        minValue={MIN_TRACK_HEIGHT}
                        maxValue={MAX_TRACK_HEIGHT}
                        step={4}
                        value={trackHeight.value}
                        onChange={(value) => {
                            if (typeof value === 'number') {
                                trackHeight.value = value;
                            }
                        }}
                    />
                </div>
            </Tooltip>

            {/* ***** 横スライダー (時間軸) ***** */}
            <Tooltip content="横方向ズーム (タイムライン)" placement="top">
                <div className="flex flex-col items-center gap-2">
                    <Slider
                        aria-label="横方向ズーム"
                        size="sm"
                        className="w-48"
                        minValue={MIN_PIXELS_PER_SECOND}
                        maxValue={MAX_PIXELS_PER_SECOND}
                        step={4}
                        value={pixelsPerSecond.value}
                        onChange={(value) => {
                            // HeroUI の Slider は範囲選択時だけ配列を返すため、単一値 UI では数値だけを反映する
                            if (typeof value === 'number') {
                                pixelsPerSecond.value = value;
                            }
                        }}
                    />
                    <Icon icon="solar:expand-arrows-bold" width={16} className="text-app-light" />
                </div>
            </Tooltip>
        </div>
    );
}
