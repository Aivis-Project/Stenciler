import { SoundTouch } from '@soundtouchjs/core';


/**
 * AudioWorklet グローバル。
 * 通常の DOM 型 (window) には含まれないので、ここで宣言する。
 */
declare const sampleRate: number;
declare function registerProcessor(
    name: string,
    processorCtor: new () => AudioWorkletProcessor,
): void;
declare class AudioWorkletProcessor {
    readonly port: MessagePort;
}
interface AudioParamDescriptor {
    name: string;
    defaultValue?: number;
    minValue?: number;
    maxValue?: number;
    automationRate?: 'a-rate' | 'k-rate';
}

/** playback.ts の `SOUNDTOUCH_PROCESSOR_NAME` と同じ文字列 */
const PROCESSOR_NAME = 'stenciler-soundtouch-processor';


/**
 * 等倍以外の再生でピッチを保つ SoundTouch 処理器。
 * 公式 Worklet は内部バッファを捨てるメッセージを持たず、process() も常に true を返す。
 * シークでノードを作り直すと音声スレッドに処理器が溜まるので、1 つを使い回し、reset でバッファを捨てる
 */
class StencilerSoundTouchProcessor extends AudioWorkletProcessor {
    static get parameterDescriptors(): AudioParamDescriptor[] {
        return [
            {
                name: 'pitch',
                defaultValue: 1,
                minValue: 0.1,
                maxValue: 8,
                automationRate: 'k-rate',
            },
            {
                name: 'playbackRate',
                defaultValue: 1,
                minValue: 0.1,
                maxValue: 8,
                automationRate: 'k-rate',
            },
        ];
    }

    /** SoundTouch の DSP パイプ。`reset` で新しく作成する */
    private pipe: SoundTouch;
    /** 入力をステレオへ並べる作業用バッファ */
    private samples: Float32Array;
    /** パイプから取り出したステレオを書き戻す作業用バッファ */
    private outputSamples: Float32Array;

    constructor() {
        super();
        this.pipe = new SoundTouch({ sampleRate });
        this.samples = new Float32Array(256);
        this.outputSamples = new Float32Array(256);
        this.port.onmessage = (event: MessageEvent) => {
            // シークでノードを繋ぎ直す前に、直前の位置の音をパイプから捨てる
            // SoundTouch の clear() は時間伸縮の段が入力を写した内部のリングバッファを空にせず、直前の位置の音が新しい再生の頭に出てしまうので、パイプを新しく作成する
            if (event.data?.type === 'reset') {
                this.pipe = new SoundTouch({ sampleRate });
                this.samples.fill(0);
                this.outputSamples.fill(0);
            }
        };
    }

    process(inputs: Float32Array[][], outputs: Float32Array[][], parameters: Record<string, Float32Array>): boolean {
        const input = inputs[0];
        const output = outputs[0];
        // 切断中も処理器は残す。false を返すと破棄され、次の再生開始でまた増える
        if (input === undefined || input.length === 0 || output === undefined || output[0] === undefined) {
            return true;
        }

        const leftInput = input[0];
        if (leftInput === undefined) {
            return true;
        }
        const rightInput = input.length > 1 && input[1] !== undefined ? input[1] : leftInput;
        const leftOutput = output[0];
        const rightOutput = output.length > 1 && output[1] !== undefined ? output[1] : undefined;
        // 出力が 1ch だと左右が同じバッファになり、右を後から書くと左が消える
        // そのときは左右の平均を 1 本に載せる
        const isStereoOutput = rightOutput !== undefined && rightOutput !== leftOutput;
        const frameCount = leftInput.length;
        if (this.samples.length < frameCount * 2) {
            this.samples = new Float32Array(frameCount * 2);
            this.outputSamples = new Float32Array(frameCount * 2);
        }

        // source の playbackRate でテンポを変え、こちらはピッチを元に戻す
        const pitch = parameters['pitch']?.[0] ?? 1;
        const rate = parameters['playbackRate']?.[0] ?? 1;
        this.pipe.pitch = pitch / rate;

        const samples = this.samples;
        for (let index = 0; index < frameCount; index += 1) {
            samples[index * 2] = leftInput[index];
            samples[index * 2 + 1] = rightInput[index];
        }
        this.pipe.inputBuffer.putSamples(samples, 0, frameCount);
        this.pipe.process();

        const available = this.pipe.outputBuffer.frameCount;
        const toExtract = Math.min(available, frameCount);
        if (toExtract > 0) {
            const extracted = this.outputSamples;
            this.pipe.outputBuffer.extract(extracted, 0, toExtract);
            this.pipe.outputBuffer.receive(toExtract);
            for (let index = 0; index < toExtract; index += 1) {
                const left = extracted[index * 2];
                const right = extracted[index * 2 + 1];
                const safeLeft = Number.isFinite(left) === true ? left : 0;
                const safeRight = Number.isFinite(right) === true ? right : 0;
                if (isStereoOutput === true && rightOutput !== undefined) {
                    leftOutput[index] = safeLeft;
                    rightOutput[index] = safeRight;
                } else {
                    leftOutput[index] = (safeLeft + safeRight) * 0.5;
                }
            }
        }
        for (let index = toExtract; index < frameCount; index += 1) {
            leftOutput[index] = 0;
            if (isStereoOutput === true && rightOutput !== undefined) {
                rightOutput[index] = 0;
            }
        }
        return true;
    }
}

registerProcessor(PROCESSOR_NAME, StencilerSoundTouchProcessor);
