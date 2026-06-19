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
 * 設計意図: DAW では「水平方向 (時間軸) と垂直方向 (トラック高さ) のズーム」を
 * いつでも触れる位置に置くのが定石。上ヘッダーに詰めると窮屈になるので、
 * 右下のフローティングカードに分離して、トラック編集中に視線移動を最小化する
 */
/** @useSignals */
export default function FloatingZoom() {
    return (
        <div
            className="pointer-events-auto absolute bottom-4 right-4 z-30 flex flex-col gap-2 rounded-xl border border-app bg-app-light/95 px-3 py-3 shadow-card backdrop-blur"
            role="group"
            aria-label="タイムラインズーム"
        >
            <div className="flex items-center gap-2">
                <Tooltip content="横方向ズーム (タイムライン)" placement="left">
                    <span className="flex h-5 w-5 items-center justify-center text-app-light">
                        <Icon icon="solar:expand-arrows-bold" width={16} />
                    </span>
                </Tooltip>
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
                            pixelsPerSecond.value = value;
                        }
                    }}
                />
            </div>
            <div className="flex items-center gap-2">
                <Tooltip content="縦方向ズーム (トラック高さ)" placement="left">
                    <span className="flex h-5 w-5 items-center justify-center text-app-light">
                        <Icon icon="solar:posts-carousel-vertical-bold" width={16} />
                    </span>
                </Tooltip>
                <Slider
                    aria-label="縦方向ズーム"
                    size="sm"
                    className="w-40"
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
        </div>
    );
}
