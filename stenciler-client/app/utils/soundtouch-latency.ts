/**
 * SoundTouch の出力の遅れ (秒) を決める基準点。[再生速度, 遅れ (秒)] を速度の昇順に並べる
 *
 * 遅れは SoundTouch の時間伸縮 (WSOLA) の窓の長さで決まる。
 * @soundtouchjs/core 2.1.1 の窓の長さは、速度から自動で決まるミリ秒単位の値 (Stretch の AUTOSEQ_* と AUTOSEEK_*) なので、遅れもサンプルレートにはほとんどよらず、速度だけで決まる。
 * そこで実行時には測らず、処理器 (soundtouch-processor.ts) と同じ設定と同じ取り出し方の SoundTouch に、弱いノイズの上に一定間隔の短いトーンを重ねた合成音を通し、入力から出力までの遅れを速度ごとに数十個のトーンで平均した値から基準点を決めた。
 * 1 つ 1 つの音の遅れは WSOLA の窓の継ぎ目の位置で前後に揺れるので、どの方式でも一定の揺れは残る。基準点の間を直線で結んだ値と平均の遅れとの差は、この揺れより小さい。
 * @soundtouchjs/core を更新して窓の長さの決め方が変わったら、同じ手順で速度ごとの遅れを測り直して基準点を更新する。
 */
const SOUNDTOUCH_OUTPUT_DELAY_POINTS: ReadonlyArray<readonly [number, number]> = [
    [0.5, 0.087],
    [1.0, 0.120],
    [1.5, 0.120],
    [2.0, 0.112],
];


/**
 * 再生速度 rate で SoundTouch 処理器を経由したときに、source が読んだ音が出力されるまでの遅れ (秒) を返す。
 * 基準点の間は直線で結び、基準点の範囲の外は端の値にする
 *
 * @param rate 再生速度 (source の playbackRate)
 * @returns 出力の遅れ (秒)
 */
export function estimateSoundTouchOutputDelaySec(rate: number): number {
    const [firstRate, firstDelaySec] = SOUNDTOUCH_OUTPUT_DELAY_POINTS[0];
    if (rate <= firstRate) {
        return firstDelaySec;
    }
    for (let index = 1; index < SOUNDTOUCH_OUTPUT_DELAY_POINTS.length; index += 1) {
        const [upperRate, upperDelaySec] = SOUNDTOUCH_OUTPUT_DELAY_POINTS[index];
        if (rate <= upperRate) {
            const [lowerRate, lowerDelaySec] = SOUNDTOUCH_OUTPUT_DELAY_POINTS[index - 1];
            return lowerDelaySec + ((rate - lowerRate) / (upperRate - lowerRate)) * (upperDelaySec - lowerDelaySec);
        }
    }
    return SOUNDTOUCH_OUTPUT_DELAY_POINTS[SOUNDTOUCH_OUTPUT_DELAY_POINTS.length - 1][1];
}
