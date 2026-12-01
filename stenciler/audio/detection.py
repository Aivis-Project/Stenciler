from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import kaldi_native_fbank as knf
import numpy as np
import torch
import torchaudio.compliance.kaldi as torchaudio_kaldi
from fireredvad import FireRedAed, FireRedAedConfig, FireRedVad, FireRedVadConfig
from fireredvad.core.audio_feat import AudioFeat
from huggingface_hub import snapshot_download
from numpy.typing import NDArray

from stenciler import logging
from stenciler.audio.io import AudioIO
from stenciler.audio.preprocessing import AudioPreprocessing
from stenciler.schemas import AudioEventSegment, AudioEventType


# 検出器が推論するフレームの間隔 (秒)
# FireRedAed の特徴量抽出は 10ms シフトで固定されており、確信度をフレーム列から引くときの換算に使う
DETECTION_FRAME_SHIFT_SECONDS = 0.010

# 発話や音響イベントとして採用する最小の長さ (フレーム数)
# 120ms は語尾の子音やごく短い相槌を残せる下限で、これより長く取ると細かな境界が検出器の内側で失われる
DETECTION_MIN_EVENT_FRAMES = 12

# イベントを分断する無音として扱う最小の長さ (フレーム数)
# 50ms まで細かく切るのは、境界情報をスナップや無音短縮のグリッドとして使うため
# 下流で結合するのはいつでもできるが、検出器の内側で吸収された休止は後から復元できない
DETECTION_MIN_SILENCE_FRAMES = 5

# 歌唱・音楽としてそのまま採用する最小の長さ (秒)
# 歌唱や BGM は普通 10 秒以上続くので、それより短い検出は発話の合間の残響や効果音、歌うような喋り方を拾った偽陽性である可能性が高い
# 偽陽性を残すと、リージョンの結合とゲインの区切りが本来ひとまとまりの発話の途中で切れる
# ただし単に捨てると、その範囲は下流から「音のない隙間」に見えて無音短縮で削られるので、通常版の VAD で発話かどうかを判定し直す
NON_SPEECH_MIN_DURATION_SECONDS = 10.0

# 短い歌唱・音楽を通常版 VAD で判定し直すときに、範囲の前後へ足す余白 (秒)
# 音響イベント検出器の境界は歌唱と判定した瞬間で切れているので、その前後の発話のつながりも VAD に見せる
NON_SPEECH_RECHECK_MARGIN_SECONDS = 1.0

# 隣り合う短い歌唱・音楽を 1 つの範囲にまとめる隙間の上限 (秒)
# 検出器は歌唱の周りを細切れに返すことが多く、細切れのまま個別に見ると本物の歌唱まで短い偽陽性に見える
# まとめた範囲が NON_SPEECH_MIN_DURATION_SECONDS 以上なら本物の歌唱・音楽として残し、それより短ければ VAD で判定し直す
NON_SPEECH_RECHECK_MERGE_GAP_SECONDS = 1.0

# 発話の先頭と終端を、子音の立ち上がりや残響の減衰に合わせて伸ばすときの設定
# 検出器は無声子音の立ち上がりや語尾の残響の途中で区間を閉じることが多く、そのまま切り出すと語頭や語尾が欠ける
# 境界の外側を短い窓で追い、休止区間の無音レベルへ落ち着いた位置まで境界を送る
## 音量を追う窓の長さ (秒)。検出器のフレーム間隔と同じ 10ms にする
SPEECH_BOUNDARY_WINDOW_SECONDS = 0.010
## 無音と判定するために必要な連続時間 (秒)。残響の揺らぎで一瞬だけ下がった位置で止まらないようにする
SPEECH_BOUNDARY_HOLD_SECONDS = 0.050
## 休止区間で観測した最小レベルからの余裕 (dB)。この幅まで下がれば残響は消えたとみなす
SPEECH_BOUNDARY_FLOOR_MARGIN_DB = 10.0
## 無音判定の下限レベル (dBFS)。デジタル無音の音源で 0 まで追いかけて隣の発話に届くことを防ぐ
## 検出用の波形は目標ラウドネスへ揃えてあるので、絶対値の下限で判定できる
SPEECH_BOUNDARY_ABSOLUTE_FLOOR_DBFS = -60.0
## 境界を伸ばす最大の長さ (秒)。この範囲で無音に落ちなければ BGM などが続いているとみなして伸ばさない
SPEECH_BOUNDARY_MAX_EXTENSION_SECONDS = 1.5
## 窓ごとの RMS を一度に計算する窓の数。全長を float64 へ広げると音声の4倍のメモリを使うので、この単位で区切って求める
## 窓ごとの平均は窓の中だけで閉じた計算なので、区切り方を変えても値は変わらない
SPEECH_BOUNDARY_RMS_CHUNK_WINDOWS = 60000

# CPU で検出器の特徴量を求めるときに、fbank へ一度に渡すサンプル数 (16kHz で 60 秒)
# fbank は渡した波形の float32 の複製と出来上がったフレームを内部に持つので、全長を一度に渡すとサンプル数に比例したメモリを使う
FEATURE_CHUNK_SAMPLES = 16000 * 60

# GPU で検出器の特徴量を求めるときに、一度に計算するフレーム数 (10ms シフトで 60 秒)
# fbank の計算は窓を切り出したフレームの行列と FFT の結果を float64 でフレーム数に比例して確保し、1 フレームあたり十数 KB の作業領域を使う
# 長い音声でも作業領域がこの単位 (100MB 前後) で頭打ちになるようにする。GPU では区切りごとの起動の手間は計算時間に比べて小さい
GPU_FEATURE_CHUNK_FRAMES = 100 * 60

# torchaudio の Kaldi 互換 fbank が対応する窓の種類
# kaldi_native_fbank はこれ以外 (hann・sine) も扱えるので、それらの設定の検出器は CPU の fbank で特徴量を求める
TORCHAUDIO_KALDI_WINDOW_TYPES = ('hamming', 'hanning', 'povey', 'rectangular', 'blackman')

# 波形を int16 PCM 相当へ変換するときに一度に処理するサンプル数
# 全長の一時配列を何本も作らないよう、この単位で変換して出力先へ書き込む
INT16_CONVERSION_CHUNK_SAMPLES = 16000 * 60


class FireRedFeatureExtraction:
    """
    FireRedVAD の検出器 (FireRedAed / FireRedVad) が使う fbank 特徴量と CMVN を、全長の波形を一度に展開せずに求める。
    """

    def __init__(self, audio_feat: AudioFeat, use_gpu: bool) -> None:
        """
        Args:
            audio_feat (AudioFeat): 検出器が読み込み時に組み立てた特徴量抽出器。fbank の設定と CMVN の統計量を引き継ぐ
            use_gpu (bool): 検出器が GPU で推論するか。True なら特徴量も GPU で求め、GPU 上のテンソルのまま返す
        """

        # fbank の設定 (kaldi_native_fbank.FbankOptions)。extract() が OnlineFbank を作るたびと、GPU での計算の引数に使う
        # 検出器の読み込み時に組み立てた設定をそのまま使い、特徴量の定義を検出器の研究実装と揃える
        self.fbank_options = audio_feat.fbank.opts
        # CMVN の平均と逆標準偏差 (float64)。extract() が fbank 特徴量の正規化に使う。CMVN を使わない検出器では None
        self.cmvn_means: NDArray[np.float64] | None = None
        self.cmvn_inverse_std_variances: NDArray[np.float64] | None = None
        if audio_feat.cmvn is not None:
            self.cmvn_means = audio_feat.cmvn.means
            self.cmvn_inverse_std_variances = audio_feat.cmvn.inverse_std_variances
        # 特徴量を GPU で求めるか。extract() が計算の経路を選ぶのに使う
        # torchaudio の Kaldi 互換 fbank は Kaldi の mel 尺度と一部の窓の種類だけを実装しているので、
        # 研究実装の設定がそれ以外 (librosa 互換・HTK 互換の mel・hann などの窓) なら CPU の fbank で求める
        # GPU での区切り方は端を切り捨てるフレーム分割 (snip_edges) を前提にしているので、端を折り返す設定も CPU で求める
        mel_options = self.fbank_options.mel_opts
        self.use_gpu = (
            use_gpu is True
            and bool(mel_options.is_librosa) is False
            and bool(mel_options.htk_mode) is False
            and self.fbank_options.frame_opts.window_type in TORCHAUDIO_KALDI_WINDOW_TYPES
            and bool(self.fbank_options.frame_opts.snip_edges) is True
        )

    def extract(self, audio: NDArray[np.int16]) -> tuple[torch.Tensor, float]:
        """
        16kHz の int16 PCM 波形から、検出器へ渡す特徴量を求める。

        検出器の研究実装は全長の波形を Python のリストへ変換して fbank に渡し、フレームを1つずつ配列にしてから積み上げ、CMVN を float64 の全長の配列で計算する。
        長い音声ではこの中間データが音声の何十倍ものメモリになるので、波形を区切って計算し、出来上がったフレームを取り出しては捨てる。
        fbank は各フレームを自分の窓の中のサンプルだけから計算し、CMVN もフレームごとの計算なので、区切って求めても研究実装と同じ値になる。

        Args:
            audio (NDArray[np.int16]): 16kHz mono の int16 PCM 波形

        Returns:
            tuple[torch.Tensor, float]: (フレーム数, mel のビン数) の float32 特徴量と、音声の長さ (秒)。GPU で求めた場合は GPU 上のテンソル
        """

        duration_sec = audio.shape[0] / AudioIO.MODEL_SAMPLE_RATE_HZ
        if self.use_gpu is True:
            # 同じ GPU をほかの処理が使っていて VRAM が足りないときは、検出を止めずに CPU の fbank で求め直す
            # GPU の計算の途中で確保した一時テンソルは、例外が持つ _extract_on_gpu() のフレームとともに except 節を抜けた時点で手放される
            try:
                return self._extract_on_gpu(audio), duration_sec
            except torch.cuda.OutOfMemoryError:
                logging.warning('GPU ran out of memory while extracting detection features. Falling back to CPU.')
            # 手放した一時テンソルの領域を PyTorch のキャッシュから GPU へ返し、後に続く検出器の推論が使えるようにする
            torch.cuda.empty_cache()
        return self._extract_on_cpu(audio), duration_sec

    def _extract_on_cpu(self, audio: NDArray[np.int16]) -> torch.Tensor:
        """
        kaldi_native_fbank で特徴量を求める。研究実装と同じ fbank を使うので、値は研究実装と完全に一致する。

        Args:
            audio (NDArray[np.int16]): 16kHz mono の int16 PCM 波形

        Returns:
            torch.Tensor: (フレーム数, mel のビン数) の float32 特徴量
        """

        sample_rate = AudioIO.MODEL_SAMPLE_RATE_HZ

        # 研究実装と同じく、推論時はディザを掛けない
        self.fbank_options.frame_opts.dither = 0.0
        fbank = knf.OnlineFbank(self.fbank_options)

        # 波形を区切って渡し、そのたびに出来上がったフレームを取り出して fbank の内部から捨てる
        # フレームの番号は捨てた後も通し番号のままなので、取り出し済みの数から続きを読む
        feature_chunks: list[NDArray[np.float32]] = []
        read_frame_count = 0
        for chunk_start in range(0, audio.shape[0], FEATURE_CHUNK_SAMPLES):
            # fbank は 1 次元の float32 の配列をそのまま受け取れる
            # 研究実装のように Python のリストへ変換すると、サンプルごとに Python の数値オブジェクトを作る分だけ遅くなる
            # int16 の値は float32 で誤差なく表せるので、リストを経由した場合と同じ値が fbank に渡る
            ## kaldi_native_fbank の型スタブは引数を List[float] と書いているが、拡張モジュールの実際の引数は数値の Sequence で、
            ## NumPy の配列も受け付ける (OnlineFbank.accept_waveform.__doc__ のシグネチャを参照)。スタブとの食い違いだけを抑止する
            fbank.accept_waveform(
                sample_rate,
                audio[chunk_start : chunk_start + FEATURE_CHUNK_SAMPLES].astype(np.float32),  # pyright: ignore[reportArgumentType]
            )
            ready_frame_count = fbank.num_frames_ready
            if ready_frame_count == read_frame_count:
                continue
            # fbank はフレームを1つずつしか返さないので、返ったリストから一度に float32 の行列を作る
            frames = np.array(
                [fbank.get_frame(index) for index in range(read_frame_count, ready_frame_count)], dtype=np.float32
            )
            fbank.pop(ready_frame_count - read_frame_count)
            read_frame_count = ready_frame_count

            # CMVN は研究実装と同じく float64 で計算し、最後に float32 へ丸める
            if self.cmvn_means is not None and self.cmvn_inverse_std_variances is not None:
                frames = ((frames - self.cmvn_means) * self.cmvn_inverse_std_variances).astype(np.float32)
            feature_chunks.append(frames)

        # フレームが1つも取れない短い入力は、研究実装と同じく (0, mel のビン数) の特徴量にする
        if len(feature_chunks) == 0:
            return torch.zeros((0, self.fbank_options.mel_opts.num_bins), dtype=torch.float32)
        return torch.from_numpy(np.concatenate(feature_chunks))

    def _extract_on_gpu(self, audio: NDArray[np.int16]) -> torch.Tensor:
        """
        torchaudio の Kaldi 互換 fbank で、特徴量を GPU 上で求める。

        研究実装の fbank は float32 の FFT で計算するので、FFT の実装が違う GPU では丸め誤差の分だけ値がずれる。
        ずれが大きくなるのは、音量の大きいフレームの中でごく弱い帯域で、FFT の丸め誤差が帯域のパワーに対して相対的に大きくなるためである。
        GPU では float64 で計算して丸め誤差を研究実装より小さく抑え、検出器の出力する区間が CPU で求めた場合と揃うようにする。
        計算は GPU_FEATURE_CHUNK_FRAMES フレームずつ行う。各フレームは自分の窓の中のサンプルだけから計算されるので、
        区切りの前後のフレームに要る範囲の波形を重ねて渡せば、区切らずに計算した場合とフレームの数も値も変わらない。

        Args:
            audio (NDArray[np.int16]): 16kHz mono の int16 PCM 波形

        Returns:
            torch.Tensor: GPU 上の (フレーム数, mel のビン数) の float32 特徴量
        """

        frame_options = self.fbank_options.frame_opts
        mel_options = self.fbank_options.mel_opts
        device = torch.device('cuda')

        # フレームの窓の長さとずらし幅 (サンプル数) から、端を切り捨てるフレーム分割 (snip_edges) でのフレーム数を求める
        # 窓の長さに満たない入力からはフレームが1つも取れない
        window_samples = int(frame_options.samp_freq * frame_options.frame_length_ms / 1000)
        shift_samples = int(frame_options.samp_freq * frame_options.frame_shift_ms / 1000)
        frame_count = 0 if audio.shape[0] < window_samples else 1 + (audio.shape[0] - window_samples) // shift_samples
        if frame_count == 0:
            return torch.zeros((0, mel_options.num_bins), dtype=torch.float32, device=device)

        # CMVN の統計量は研究実装と同じく float64 のまま GPU へ置く
        cmvn_means: torch.Tensor | None = None
        cmvn_inverse_std_variances: torch.Tensor | None = None
        if self.cmvn_means is not None and self.cmvn_inverse_std_variances is not None:
            cmvn_means = torch.from_numpy(self.cmvn_means).to(device=device, dtype=torch.float64)
            cmvn_inverse_std_variances = torch.from_numpy(self.cmvn_inverse_std_variances).to(
                device=device, dtype=torch.float64
            )

        # 出力先を先に確保し、区切りごとの結果を書き込む。区切りの結果を連結すると、連結の間だけ出力の2倍のメモリを使うため
        # 対数エネルギーを使う設定 (use_energy) では、mel のビンに加えてエネルギーの列が1つ増える
        feature_dimension = mel_options.num_bins + (1 if bool(self.fbank_options.use_energy) is True else 0)
        features = torch.empty((frame_count, feature_dimension), dtype=torch.float32, device=device)
        for chunk_start_frame in range(0, frame_count, GPU_FEATURE_CHUNK_FRAMES):
            chunk_end_frame = min(frame_count, chunk_start_frame + GPU_FEATURE_CHUNK_FRAMES)
            # 区切りの最初のフレームの窓の先頭から、最後のフレームの窓の末尾までの波形を渡す
            sample_start = chunk_start_frame * shift_samples
            sample_end = (chunk_end_frame - 1) * shift_samples + window_samples
            waveform = torch.from_numpy(audio[sample_start:sample_end]).to(device=device, dtype=torch.float64)

            # 研究実装の fbank の設定をそのまま引数にする。推論時はディザを掛けない
            chunk_features = torchaudio_kaldi.fbank(
                waveform.unsqueeze(0),
                blackman_coeff=frame_options.blackman_coeff,
                dither=0.0,
                energy_floor=self.fbank_options.energy_floor,
                frame_length=frame_options.frame_length_ms,
                frame_shift=frame_options.frame_shift_ms,
                high_freq=mel_options.high_freq,
                htk_compat=bool(self.fbank_options.htk_compat),
                low_freq=mel_options.low_freq,
                num_mel_bins=mel_options.num_bins,
                preemphasis_coefficient=frame_options.preemph_coeff,
                raw_energy=bool(self.fbank_options.raw_energy),
                remove_dc_offset=bool(frame_options.remove_dc_offset),
                round_to_power_of_two=bool(frame_options.round_to_power_of_two),
                sample_frequency=frame_options.samp_freq,
                snip_edges=True,
                use_energy=bool(self.fbank_options.use_energy),
                use_log_fbank=bool(self.fbank_options.use_log_fbank),
                use_power=bool(self.fbank_options.use_power),
                vtln_high=mel_options.vtln_high,
                vtln_low=mel_options.vtln_low,
                window_type=frame_options.window_type,
            )
            del waveform

            # CMVN は研究実装と同じく float64 で計算し、最後に float32 へ丸める
            if cmvn_means is not None and cmvn_inverse_std_variances is not None:
                chunk_features = (chunk_features - cmvn_means) * cmvn_inverse_std_variances
            features[chunk_start_frame:chunk_end_frame] = chunk_features.to(torch.float32)
            del chunk_features
        return features


class AudioEventDetection:
    """
    FireRedAed による音響イベント (発話・歌唱・音楽) の検出を担う。
    """

    @staticmethod
    def detect_segments(
        audio: NDArray[np.float32],
        sample_rate: int,
        is_loudness_normalized: bool = False,
    ) -> list[AudioEventSegment]:
        """
        FireRedAed で発話・歌唱・音楽の区間を検出する。

        検出は常にファイル全体を目標ラウドネスへ揃えた波形に対して行う。
        小さく録れた音源でも検出器へ同じ水準の入力を渡すためで、このゲインは検出のためだけに使い呼び出し側の音声には影響しない。
        呼び出し側がすでにファイル全体を目標ラウドネス (AudioPreprocessing.TARGET_LOUDNESS_LUFS) へ揃えた波形を持っている場合は、is_loudness_normalized を True にすると、ここでの測定と調整を省く。
        長い音声ではラウドネスの測定に時間とメモリを使うので、同じ調整を2回行わないためである。
        16kHz 以外の入力は省いた場合もリサンプルする。リサンプルでラウドネスはわずかに変わるが、その差は調整し直さない。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): 入力サンプリング周波数
            is_loudness_normalized (bool): audio がすでにファイル全体を目標ラウドネスへ揃えた波形か。True ならラウドネスの調整を省く

        Returns:
            list[AudioEventSegment]: 音響イベント区間一覧 (時系列順)
        """

        decision_audio = AudioIO.resample_for_model(audio, sample_rate)
        # 呼び出し側が目標ラウドネスへ揃え済みなら、同じ調整を繰り返さない
        if is_loudness_normalized is False:
            decision_audio = AudioPreprocessing.normalize_loudness(decision_audio, AudioIO.MODEL_SAMPLE_RATE_HZ)

        # FireRedAed の研究実装に合わせ、16kHz float32 を int16 PCM 相当に変換して渡す
        # 全長の float32 の一時配列を作らないよう、区切って変換しながら int16 の出力先へ書き込む
        int16_audio = np.empty(len(decision_audio), dtype=np.int16)
        for chunk_start in range(0, len(decision_audio), INT16_CONVERSION_CHUNK_SAMPLES):
            chunk_end = chunk_start + INT16_CONVERSION_CHUNK_SAMPLES
            scaled_chunk = np.clip(decision_audio[chunk_start:chunk_end], -1.0, 1.0)
            scaled_chunk *= 32767.0
            int16_audio[chunk_start:chunk_end] = scaled_chunk.astype(np.int16)

        detector = AudioEventDetection._create_firered_aed()
        result, probs = detector.detect(int16_audio)
        # int16 の波形は検出器の入力にだけ使う。以降の判定し直しと境界の伸長は float32 の波形を使うので、ここで手放す
        del int16_audio
        payload = cast(dict[str, Any], result)
        timestamps_by_event = cast(dict[str, list[tuple[float, float]]], payload['event2timestamps'])
        # probs は (フレーム数, イベント種別数) の並びで、列の順序は検出器の IDX2EVENT と一致する
        frame_probs = cast(torch.Tensor, probs).numpy()

        segments: list[AudioEventSegment] = []
        for event_index, event_name in FireRedAed.IDX2EVENT.items():
            for start_sec, end_sec in timestamps_by_event.get(event_name, []):
                if float(end_sec) <= float(start_sec):
                    continue
                segments.append(
                    AudioEventSegment(
                        event=cast(AudioEventType, event_name),
                        start_sec=float(start_sec),
                        end_sec=float(end_sec),
                        confidence=AudioEventDetection._compute_confidence(
                            frame_probs, int(event_index), float(start_sec), float(end_sec)
                        ),
                    )
                )

        # 短い歌唱・音楽を通常版 VAD で判定し直してから、発話の先頭と終端を子音の立ち上がりや残響に合わせて伸ばす
        # 先に判定し直すのは、伸ばした境界が偽陽性の位置で止められないようにするためと、発話と判明した範囲の境界も同じ規則で伸ばすため
        segments = AudioEventDetection.recheck_short_non_speech_segments(
            segments, decision_audio, AudioIO.MODEL_SAMPLE_RATE_HZ
        )
        segments = AudioEventDetection.extend_speech_boundaries(segments, decision_audio, AudioIO.MODEL_SAMPLE_RATE_HZ)

        # イベント種別ごとに独立して後処理されるため、時系列順に並べ直してから返す
        segments.sort(key=lambda segment: (segment.start_sec, segment.end_sec))
        speech_count = len([segment for segment in segments if segment.event == 'speech'])
        logging.info(
            f'Audio event detection completed. backend: fireredvad (AED), '
            f'segments: {len(segments)}, speech: {speech_count}, non_speech: {len(segments) - speech_count}'
        )
        return segments

    @staticmethod
    def recheck_short_non_speech_segments(
        segments: list[AudioEventSegment],
        audio: NDArray[np.float32],
        sample_rate: int,
    ) -> list[AudioEventSegment]:
        """
        NON_SPEECH_MIN_DURATION_SECONDS に満たない歌唱・音楽の区間を、通常版 VAD (発話 / 非発話の二値) で判定し直す。

        音響イベント検出器は、歌うような喋り方や笑い声、掛け声を短い歌唱として返すことがある。
        そのまま捨てると、その範囲は下流から音のない隙間に見えて無音短縮で削られ、発話の途中が飛ぶ。
        そこで短い歌唱・音楽の範囲だけを通常版 VAD に掛け、発話と出た部分は発話区間として採用し、発話が出なければ偽陽性として除外する。
        ファイル全体を二値 VAD に掛けないのは、本物の歌唱や BGM を発話へ巻き込まないためで、掛け直す範囲は短い歌唱・音楽に限る。

        Args:
            segments (list[AudioEventSegment]): 音響イベント検出器が返した区間
            audio (NDArray[np.float32]): 検出に使ったのと同じ、目標ラウドネスへ揃えた mono 音声
            sample_rate (int): audio のサンプリング周波数

        Returns:
            list[AudioEventSegment]: 発話区間 (判定し直しで発話と分かった範囲を含む) と、十分な長さを持つ歌唱・音楽の区間
        """

        # 発話区間はどれだけ短くても境界情報として残す。歌唱・音楽はまず隣り合うもの同士をまとめてから長さを判定する
        kept_segments: list[AudioEventSegment] = [segment for segment in segments if segment.event == 'speech']
        non_speech_segments = sorted(
            [segment for segment in segments if segment.event != 'speech'],
            key=lambda segment: (segment.start_sec, segment.end_sec),
        )

        # 検出器は歌唱の周りを細切れに返すので、隙間が NON_SPEECH_RECHECK_MERGE_GAP_SECONDS 未満の歌唱・音楽は 1 つの範囲として扱う
        # 範囲の長さで本物かどうかを判定し、本物なら元の細切れの区間をそのまま残す
        groups: list[list[AudioEventSegment]] = []
        for segment in non_speech_segments:
            if (
                len(groups) > 0
                and segment.start_sec - max(item.end_sec for item in groups[-1]) < NON_SPEECH_RECHECK_MERGE_GAP_SECONDS
            ):
                groups[-1].append(segment)
                continue
            groups.append([segment])
        recheck_ranges: list[tuple[float, float]] = []
        for group in groups:
            group_start_sec = min(item.start_sec for item in group)
            group_end_sec = max(item.end_sec for item in group)
            if group_end_sec - group_start_sec >= NON_SPEECH_MIN_DURATION_SECONDS:
                kept_segments.extend(group)
                continue
            recheck_ranges.append((group_start_sec, group_end_sec))
        if len(recheck_ranges) == 0:
            return kept_segments

        # 短い歌唱・音楽の範囲を前後の余白ごと切り出し、通常版 VAD に掛ける
        # 判定し直した範囲同士が重なることがあるので、得られた発話区間は後で結合する
        detector = AudioEventDetection._create_firered_vad()
        recovered_count = 0
        dropped_count = 0
        duration_sec = len(audio) / sample_rate
        for group_start_sec, group_end_sec in recheck_ranges:
            range_start_sec = max(0.0, group_start_sec - NON_SPEECH_RECHECK_MARGIN_SECONDS)
            range_end_sec = min(duration_sec, group_end_sec + NON_SPEECH_RECHECK_MARGIN_SECONDS)
            start_index = int(range_start_sec * sample_rate)
            end_index = int(range_end_sec * sample_rate)
            if end_index <= start_index:
                dropped_count += 1
                continue

            # FireRedVad の研究実装に合わせ、float32 を int16 PCM 相当に変換して渡す
            int16_audio = (np.clip(audio[start_index:end_index], -1.0, 1.0) * 32767.0).astype(np.int16)
            result, probs = detector.detect(int16_audio)
            payload = cast(dict[str, Any], result)
            timestamps = cast(list[tuple[float, float]], payload['timestamps'])
            frame_probs = cast(torch.Tensor, probs).numpy().reshape(-1, 1)
            if len(timestamps) == 0:
                dropped_count += 1
                continue

            # VAD の時刻は切り出した範囲の先頭が 0 なので、元の時間軸へ戻す
            for local_start_sec, local_end_sec in timestamps:
                if float(local_end_sec) <= float(local_start_sec):
                    continue
                kept_segments.append(
                    AudioEventSegment(
                        event='speech',
                        start_sec=range_start_sec + float(local_start_sec),
                        end_sec=range_start_sec + float(local_end_sec),
                        confidence=AudioEventDetection._compute_confidence(
                            frame_probs, 0, float(local_start_sec), float(local_end_sec)
                        ),
                    )
                )
            recovered_count += 1

        # 判定し直しで得た発話区間は既存の発話区間と重なることがあるので、重なる発話区間同士は 1 つに結合する
        speech_segments = sorted(
            [segment for segment in kept_segments if segment.event == 'speech'],
            key=lambda segment: (segment.start_sec, segment.end_sec),
        )
        merged_speech: list[AudioEventSegment] = []
        for segment in speech_segments:
            if len(merged_speech) > 0 and segment.start_sec <= merged_speech[-1].end_sec:
                previous = merged_speech[-1]
                merged_speech[-1] = AudioEventSegment(
                    event='speech',
                    start_sec=previous.start_sec,
                    end_sec=max(previous.end_sec, segment.end_sec),
                    confidence=max(previous.confidence, segment.confidence),
                )
                continue
            merged_speech.append(segment)
        kept_non_speech = [segment for segment in kept_segments if segment.event != 'speech']

        logging.info(
            f'Rechecked short non-speech segments with the plain VAD. '
            f'recovered as speech: {recovered_count}, dropped as false positives: {dropped_count}'
        )
        return merged_speech + kept_non_speech

    @staticmethod
    def extend_speech_boundaries(
        segments: list[AudioEventSegment],
        audio: NDArray[np.float32],
        sample_rate: int,
    ) -> list[AudioEventSegment]:
        """
        各発話区間の先頭と終端を、休止区間の無音レベルへ落ち着く位置まで外側へ伸ばす。

        検出器は無声子音の立ち上がりや語尾の残響の途中で区間を閉じることが多く、そのまま切り出すと語頭や語尾が欠ける。
        境界の外側を短い窓ごとの RMS で追い、無音レベルが SPEECH_BOUNDARY_HOLD_SECONDS 続いた位置を新しい境界にする。
        無音レベルは「隣のイベントまでの休止区間で観測した最小 RMS + SPEECH_BOUNDARY_FLOOR_MARGIN_DB」と SPEECH_BOUNDARY_ABSOLUTE_FLOOR_DBFS の大きい方とする。
        隣のイベントまでに無音へ落ちなければ、音が途切れずに続いているので隣のイベントの境界まで伸ばす。
        SPEECH_BOUNDARY_MAX_EXTENSION_SECONDS の範囲でも無音へ落ちなければ、BGM などが続いているとみなして境界は動かさない。
        終端を先に伸ばし、その結果を次の区間の先頭側の探索範囲の上限にするので、伸ばした区間同士が重なることはない。
        窓の番号から戻した秒は隣の区間の秒をわずかに越えることがあるため、隣の区間の秒そのものでも抑えて、重なりが外へ出ないようにする。

        Args:
            segments (list[AudioEventSegment]): 偽陽性を除外済みの音響イベント区間
            audio (NDArray[np.float32]): 検出に使ったのと同じ、目標ラウドネスへ揃えた mono 音声
            sample_rate (int): audio のサンプリング周波数

        Returns:
            list[AudioEventSegment]: 発話区間の先頭と終端を伸ばした音響イベント区間
        """

        # 窓ごとの RMS を dBFS で先に求めておく。無音の窓で log が発散しないよう微小値を足す
        window_samples = max(1, round(sample_rate * SPEECH_BOUNDARY_WINDOW_SECONDS))
        window_count = len(audio) // window_samples
        if window_count == 0:
            return segments
        windowed_audio = audio[: window_count * window_samples].reshape(window_count, window_samples)
        # 二乗平均は float64 で求めるが、全長を一度に float64 へ広げず SPEECH_BOUNDARY_RMS_CHUNK_WINDOWS 窓ずつ計算する
        window_mean_squares = np.empty(window_count, dtype=np.float64)
        for chunk_start in range(0, window_count, SPEECH_BOUNDARY_RMS_CHUNK_WINDOWS):
            chunk_end = chunk_start + SPEECH_BOUNDARY_RMS_CHUNK_WINDOWS
            window_mean_squares[chunk_start:chunk_end] = np.mean(
                windowed_audio[chunk_start:chunk_end].astype(np.float64) ** 2, axis=1
            )
        window_rms_db = 20.0 * np.log10(np.sqrt(window_mean_squares) + 1e-9)

        # 境界は窓の番号で扱い、最後に秒へ戻す
        # 探索範囲の上限・下限には発話以外のイベントも含め、歌唱や音楽の中へ発話を伸ばさない
        sorted_segments = sorted(segments, key=lambda segment: (segment.start_sec, segment.end_sec))
        start_windows = np.array(
            [round(segment.start_sec / SPEECH_BOUNDARY_WINDOW_SECONDS) for segment in sorted_segments], dtype=np.int64
        )
        end_windows = np.array(
            [round(segment.end_sec / SPEECH_BOUNDARY_WINDOW_SECONDS) for segment in sorted_segments], dtype=np.int64
        )
        # 境界の秒も別に持つ。窓の番号は丸めた値なので、隣の区間と接する境界は窓ではなく隣の区間の秒に合わせる必要がある
        start_secs = np.array([segment.start_sec for segment in sorted_segments], dtype=np.float64)
        end_secs = np.array([segment.end_sec for segment in sorted_segments], dtype=np.float64)

        # ***** 終端を後ろへ伸ばす *****
        # 自分の終端より後まで続く他のイベントのうち、最も早く始まるものの開始を上限にする
        # そのイベントが自分と重なっていれば上限が終端より前になり、境界は動かない
        extended_end_indices: set[int] = set()
        extended_end_count = 0
        for index, segment in enumerate(sorted_segments):
            if segment.event != 'speech':
                continue
            later_mask = end_windows > end_windows[index]
            later_starts = start_windows[later_mask]
            next_start_window = int(later_starts.min()) if len(later_starts) > 0 else window_count
            # 窓の番号へ丸めた上限と、丸める前の開始秒の上限を両方持つ (窓の番号から戻した秒が隣の開始秒を越えることがあるため)
            next_start_sec = float(start_secs[later_mask].min()) if len(later_starts) > 0 else float('inf')
            new_end_window = AudioEventDetection._find_silence_boundary(
                window_rms_db, int(end_windows[index]), next_start_window, 1
            )
            if new_end_window is not None and new_end_window > end_windows[index]:
                new_end_sec = min(float(new_end_window) * SPEECH_BOUNDARY_WINDOW_SECONDS, next_start_sec)
                # 隣の開始秒で抑えた結果として元の終端より後ろへ動かないなら、境界は伸ばさない
                if new_end_sec > end_secs[index]:
                    end_windows[index] = new_end_window
                    end_secs[index] = new_end_sec
                    extended_end_indices.add(index)
                    extended_end_count += 1

        # ***** 先頭を前へ伸ばす *****
        # 自分の先頭より前に始まる他のイベントのうち、最も遅く終わるものの終端を下限にする
        # 終端は上で伸ばした後の値なので、伸ばした区間同士は重ならない
        extended_start_indices: set[int] = set()
        extended_start_count = 0
        for index, segment in enumerate(sorted_segments):
            if segment.event != 'speech':
                continue
            earlier_mask = start_windows < start_windows[index]
            earlier_ends = end_windows[earlier_mask]
            previous_end_window = int(earlier_ends.max()) if len(earlier_ends) > 0 else 0
            # 終端側と同じく、窓の番号から戻した秒が前の区間の終端秒を下回らないよう、伸ばした後の終端秒を下限に持つ
            previous_end_sec = float(end_secs[earlier_mask].max()) if len(earlier_ends) > 0 else 0.0
            new_start_window = AudioEventDetection._find_silence_boundary(
                window_rms_db, int(start_windows[index]), previous_end_window, -1
            )
            if new_start_window is not None and new_start_window < start_windows[index]:
                new_start_sec = max(float(new_start_window) * SPEECH_BOUNDARY_WINDOW_SECONDS, previous_end_sec)
                # 前の終端秒で抑えた結果として元の先頭より前へ動かないなら、境界は伸ばさない
                if new_start_sec < start_secs[index]:
                    start_windows[index] = new_start_window
                    start_secs[index] = new_start_sec
                    extended_start_indices.add(index)
                    extended_start_count += 1

        extended_segments: list[AudioEventSegment] = []
        for index, segment in enumerate(sorted_segments):
            # 伸ばした境界だけ求めた秒へ置き、それ以外は検出器が出した秒数を保つ
            update: dict[str, float] = {}
            if index in extended_start_indices:
                update['start_sec'] = float(start_secs[index])
            if index in extended_end_indices:
                update['end_sec'] = float(end_secs[index])
            extended_segments.append(segment.model_copy(update=update) if len(update) > 0 else segment)

        if extended_start_count > 0 or extended_end_count > 0:
            logging.info(
                f'Extended speech segment boundaries to the silence level. '
                f'starts: {extended_start_count}, ends: {extended_end_count}'
            )
        return extended_segments

    @staticmethod
    def _find_silence_boundary(
        window_rms_db: NDArray[np.float64],
        boundary_window: int,
        limit_window: int,
        direction: int,
    ) -> int | None:
        """
        発話区間の境界から外側へ窓を進め、無音レベルが SPEECH_BOUNDARY_HOLD_SECONDS 続いた位置を探す。

        Args:
            window_rms_db (NDArray[np.float64]): 窓ごとの RMS (dBFS)
            boundary_window (int): 探索を始める境界の窓番号 (終端なら区間の終わり、先頭なら区間の始まり)
            limit_window (int): 隣のイベントの境界の窓番号。終端探索では上限 (この窓は含まない)、先頭探索では下限 (この窓を含む)
            direction (int): 終端を後ろへ探すなら 1、先頭を前へ探すなら -1

        Returns:
            int | None: 新しい境界の窓番号。最大伸長の範囲で無音へ落ちなかった場合は None
        """

        hold_windows = max(1, round(SPEECH_BOUNDARY_HOLD_SECONDS / SPEECH_BOUNDARY_WINDOW_SECONDS))
        max_extension_windows = round(SPEECH_BOUNDARY_MAX_EXTENSION_SECONDS / SPEECH_BOUNDARY_WINDOW_SECONDS)

        # 探索する窓の並びを方向ごとに組み立て、最大伸長で打ち切られたかを覚えておく
        if direction > 0:
            search_end_window = min(limit_window, boundary_window + max_extension_windows)
            is_cut_by_max_extension = search_end_window < limit_window
            search_windows = range(boundary_window, search_end_window)
        else:
            search_start_window = max(limit_window, boundary_window - max_extension_windows)
            is_cut_by_max_extension = search_start_window > limit_window
            search_windows = range(boundary_window - 1, search_start_window - 1, -1)
        if len(search_windows) == 0:
            return None

        floor_db = float(np.min(window_rms_db[min(search_windows) : max(search_windows) + 1]))
        silence_threshold_db = max(floor_db + SPEECH_BOUNDARY_FLOOR_MARGIN_DB, SPEECH_BOUNDARY_ABSOLUTE_FLOOR_DBFS)

        # 無音レベルの窓が hold_windows 個続いた最初の窓を新しい境界にする
        silent_run = 0
        for window_index in search_windows:
            if window_rms_db[window_index] < silence_threshold_db:
                silent_run += 1
                if silent_run >= hold_windows:
                    # 終端側は無音の並びの先頭の窓、先頭側は無音の並びの直後 (区間側) の窓が境界になる
                    if direction > 0:
                        return window_index - hold_windows + 1
                    return window_index + hold_windows
            else:
                silent_run = 0

        # 隣のイベントまで音が続いていればその境界まで伸ばし、最大伸長で打ち切られた場合は動かさない
        if is_cut_by_max_extension is True:
            return None
        return limit_window

    @staticmethod
    def _compute_confidence(
        frame_probs: NDArray[np.float32],
        event_index: int,
        start_sec: float,
        end_sec: float,
    ) -> float:
        """
        区間に含まれるフレームの平均確信度を求める。

        Args:
            frame_probs (NDArray[np.float32]): フレームごとのイベント確率 (フレーム数 × イベント種別数)
            event_index (int): 対象イベントの列インデックス
            start_sec (float): 区間の開始秒
            end_sec (float): 区間の終了秒

        Returns:
            float: 0.0〜1.0 の平均確信度。フレームが取れない場合は 0.0
        """

        start_frame = max(0, int(start_sec / DETECTION_FRAME_SHIFT_SECONDS))
        end_frame = min(frame_probs.shape[0], int(np.ceil(end_sec / DETECTION_FRAME_SHIFT_SECONDS)))
        if end_frame <= start_frame:
            return 0.0

        # 検出器の後処理は平滑化した確率で境界を決めるため、平均は生の確率から取って区間全体の確からしさを表す
        mean_probability = float(np.mean(frame_probs[start_frame:end_frame, event_index]))
        return float(min(max(mean_probability, 0.0), 1.0))

    @staticmethod
    def load_detectors() -> None:
        """
        音響イベント検出器と通常版 VAD をプロセス内のキャッシュへ読み込む。
        最初の検出に読み込み時間を混ぜたくない呼び出し側 (複数ファイルを続けて処理するパイプラインなど) が、処理の前に呼ぶ。
        """

        AudioEventDetection._create_firered_aed()
        AudioEventDetection._create_firered_vad()

    @staticmethod
    def release_detectors() -> None:
        """
        キャッシュしている検出器への参照を捨て、GPU と CPU のメモリを解放できる状態にする。
        次に検出を呼べば改めて読み込まれるので、検出の後に別の大きなモデルを同じ GPU へ載せる呼び出し側が使う。
        """

        AudioEventDetection._create_firered_aed.cache_clear()
        AudioEventDetection._create_firered_vad.cache_clear()

    @staticmethod
    @lru_cache(maxsize=1)
    def _resolve_firered_aed_model_dir() -> Path:
        """
        Hugging Face から FireRedAed の重みディレクトリを取得する。
        通常版 VAD の重みも同じスナップショットにあるので、一度の取得で両方が揃うようにしておく。

        Returns:
            Path: `cmvn.ark` と `model.pth.tar` を含む AED ディレクトリ

        Raises:
            FileNotFoundError: 必要な重みファイルが見つからない場合
        """

        # FireRedVAD の PyPI パッケージは推論コードのみなので、公式 HF リポジトリから重みを取得する
        ## 失敗時に別の検出器へ切り替えるとアノテーション基準が変わるため、取得エラーはそのまま API エラーにする
        snapshot_path = Path(
            snapshot_download(
                repo_id='FireRedTeam/FireRedVAD',
                allow_patterns=['AED/*', 'VAD/*', 'config.yaml', 'README.md'],
            )
        )
        model_dir = snapshot_path / 'AED'

        # `from_pretrained()` が必要とするファイルを明示確認し、欠損時は原因を隠さず落とす
        if (model_dir / 'cmvn.ark').exists() is False or (model_dir / 'model.pth.tar').exists() is False:
            raise FileNotFoundError(f'FireRedAed model files were not found. model_dir: {model_dir}')

        return model_dir

    @staticmethod
    @lru_cache(maxsize=1)
    def _create_firered_aed() -> FireRedAed:
        """
        FireRedAed の推論器を初期化する。

        Returns:
            FireRedAed: 初期化済みの FireRedAed 推論器
        """

        model_dir = AudioEventDetection._resolve_firered_aed_model_dir()

        # GPU が利用可能な環境では FireRedVAD の公式実装にそのまま任せる
        ## CPU 環境でも同じモデルを使い、軽量な代替検出器へ切り替えない
        config = FireRedAedConfig(
            use_gpu=torch.cuda.is_available(),
            speech_threshold=0.4,
            min_event_frame=DETECTION_MIN_EVENT_FRAMES,
            min_silence_frame=DETECTION_MIN_SILENCE_FRAMES,
            merge_silence_frame=0,
        )
        detector = FireRedAed.from_pretrained(str(model_dir), config)
        # 特徴量抽出だけを、同じ値を少ないメモリで求める実装へ差し替える (理由は FireRedFeatureExtraction を参照)
        detector.audio_feat = FireRedFeatureExtraction(detector.audio_feat, use_gpu=config.use_gpu)
        return detector

    @staticmethod
    @lru_cache(maxsize=1)
    def _create_firered_vad() -> FireRedVad:
        """
        短い歌唱・音楽を判定し直すための、通常版 FireRedVad (発話 / 非発話の二値) の推論器を初期化する。

        Returns:
            FireRedVad: 初期化済みの FireRedVad 推論器

        Raises:
            FileNotFoundError: 必要な重みファイルが見つからない場合
        """

        # AED と同じスナップショットの VAD ディレクトリを使う (取得は `_resolve_firered_aed_model_dir()` が済ませている)
        model_dir = AudioEventDetection._resolve_firered_aed_model_dir().parent / 'VAD'
        if (model_dir / 'cmvn.ark').exists() is False or (model_dir / 'model.pth.tar').exists() is False:
            raise FileNotFoundError(f'FireRedVad model files were not found. model_dir: {model_dir}')

        # 境界の細かさは AED と同じ設定にし、掛け直した範囲でも同じ粒度の区間が返るようにする
        config = FireRedVadConfig(
            use_gpu=torch.cuda.is_available(),
            speech_threshold=0.4,
            min_speech_frame=DETECTION_MIN_EVENT_FRAMES,
            min_silence_frame=DETECTION_MIN_SILENCE_FRAMES,
            merge_silence_frame=0,
        )
        detector = FireRedVad.from_pretrained(str(model_dir), config)
        # 音響イベント検出器と同じく、特徴量抽出を同じ値を少ないメモリで求める実装へ差し替える
        detector.audio_feat = FireRedFeatureExtraction(detector.audio_feat, use_gpu=config.use_gpu)
        return detector
