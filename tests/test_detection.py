"""
音響イベント検出の特徴量抽出と、検出の入口のラウドネス調整を検証する。
検出器の重みは読み込まず、特徴量は研究実装の fbank と比べ、検出器は入力を記録する代わりの実装へ差し替える。
"""

from pathlib import Path
from typing import Any

import kaldiio
import numpy as np
import pytest
import torch
from fireredvad.core.audio_feat import AudioFeat, KaldifeatFbank
from numpy.typing import NDArray

from stenciler.audio import detection
from stenciler.audio.detection import AudioEventDetection, FireRedFeatureExtraction
from stenciler.audio.io import AudioIO
from stenciler.audio.preprocessing import AudioPreprocessing
from stenciler.schemas import AudioEventSegment


def create_audio_feat(directory: Path) -> AudioFeat:
    """
    研究実装と同じ fbank の設定に、合成した統計量の CMVN を組み合わせた特徴量抽出器を作る。
    検出器の重みに含まれる CMVN の統計量ファイルの代わりに、同じ Kaldi の形式で合成した統計量を書き出して読み込む。

    Args:
        directory (Path): 統計量ファイルを書き出す一時ディレクトリ

    Returns:
        AudioFeat: 合成した統計量の CMVN を持つ特徴量抽出器
    """

    # Kaldi の CMVN の統計量は、1 行目に各ビンの値の合計と件数、2 行目に各ビンの値の 2 乗の合計を持つ
    rng = np.random.default_rng(1)
    mel_bin_count = 80
    frame_count = 1000.0
    means = rng.normal(loc=10.0, scale=2.0, size=mel_bin_count)
    variances = rng.uniform(3.0, 25.0, size=mel_bin_count)
    stats = np.zeros((2, mel_bin_count + 1))
    stats[0, :mel_bin_count] = means * frame_count
    stats[0, mel_bin_count] = frame_count
    stats[1, :mel_bin_count] = (variances + means**2) * frame_count
    cmvn_path = directory / 'cmvn.ark'
    kaldiio.save_mat(str(cmvn_path), stats)
    return AudioFeat(str(cmvn_path))


def create_pcm(sample_count: int) -> NDArray[np.int16]:
    """
    声の代わりに、高調波を重ねた音と雑音と無音を並べた int16 PCM の波形を作る。

    Args:
        sample_count (int): サンプル数

    Returns:
        NDArray[np.int16]: 16kHz の int16 PCM 波形
    """

    rng = np.random.default_rng(0)
    time = np.arange(sample_count) / 16000
    waveform = np.zeros(sample_count)
    for harmonic in range(1, 6):
        waveform += np.sin(2 * np.pi * 180.0 * harmonic * time) / harmonic
    waveform = 0.3 * waveform + 0.02 * rng.normal(size=sample_count)
    # 途中に無音を挟み、対数を取ったときに値の小さいフレームも含める
    waveform[sample_count // 3 : sample_count // 3 + 4000] = 0.0
    return (np.clip(waveform, -1.0, 1.0) * 32767.0).astype(np.int16)


def compute_reference_features(audio_feat: AudioFeat, audio: NDArray[np.int16]) -> NDArray[np.float32]:
    """
    研究実装の fbank (全長を Python のリストで渡す) と float64 の CMVN で、特徴量の期待値を求める。

    Args:
        audio_feat (AudioFeat): CMVN を持つ特徴量抽出器
        audio (NDArray[np.int16]): 16kHz の int16 PCM 波形

    Returns:
        NDArray[np.float32]: (フレーム数, mel のビン数) の特徴量
    """

    fbank = KaldifeatFbank(num_mel_bins=audio_feat.fbank.opts.mel_opts.num_bins)
    features = fbank((16000, audio))
    cmvn = audio_feat.cmvn
    assert cmvn is not None
    return ((features - cmvn.means) * cmvn.inverse_std_variances).astype(np.float32)


class RecordingDetector:
    """検出器の代わりに、渡された int16 の波形を記録して、決めておいた検出結果を返す。"""

    def __init__(self, payload: dict[str, Any] | None = None, event_count: int = 3) -> None:
        """
        Args:
            payload (dict[str, Any] | None): detect() が返す検出結果。None なら音響イベント検出器の区間の無い結果を返す
            event_count (int): 確率の列数。音響イベント検出器は 3、通常版 VAD は 1
        """

        # detect() に渡された波形。検出の入口がどの波形を検出器へ渡したかを、テストが検証するのに使う
        self.inputs: list[NDArray[np.int16]] = []
        # detect() が返す検出結果と確率の列数。テストごとに、検出器が見つけたことにする区間を決める
        self.payload: dict[str, Any] = payload if payload is not None else {'event2timestamps': {}}
        self.event_count = event_count

    def detect(self, audio: NDArray[np.int16]) -> tuple[dict[str, Any], torch.Tensor]:
        """
        渡された波形を記録し、決めておいた検出結果と、10ms ごとに 0 の確率を返す。

        Args:
            audio (NDArray[np.int16]): 検出器へ渡された波形

        Returns:
            tuple[dict[str, Any], torch.Tensor]: 検出結果と、(フレーム数, イベント種別数) の確率
        """

        self.inputs.append(audio.copy())
        frame_count = len(audio) // 160
        probabilities = torch.zeros((frame_count, self.event_count))
        if self.event_count == 1:
            probabilities = probabilities.squeeze(1)
        return self.payload, probabilities


def compute_expected_decision_pcm(
    audio: NDArray[np.float32],
    sample_rate: int,
    is_loudness_normalized: bool,
) -> tuple[NDArray[np.float32], NDArray[np.int16]]:
    """
    検出の入口が検出器へ渡すはずの 16kHz の波形と int16 PCM を求める。

    Args:
        audio (NDArray[np.float32]): 呼び出し側が渡す mono 音声
        sample_rate (int): audio のサンプリング周波数
        is_loudness_normalized (bool): 呼び出し側が目標ラウドネスへ揃え済みとして渡すか

    Returns:
        tuple[NDArray[np.float32], NDArray[np.int16]]: 検出に使う 16kHz の波形と、検出器へ渡す int16 PCM
    """

    decision_audio = AudioIO.resample_for_model(audio, sample_rate)
    if is_loudness_normalized is False:
        decision_audio = AudioPreprocessing.normalize_loudness(decision_audio, AudioIO.MODEL_SAMPLE_RATE_HZ)
    return decision_audio, (np.clip(decision_audio, -1.0, 1.0) * 32767.0).astype(np.int16)


@pytest.mark.parametrize('sample_count', [16000 * 3 + 123, 399, 400, 560])
def test_cpu_features_match_research_implementation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sample_count: int,
) -> None:
    # 区切りを小さくして、区切りの境目をまたぐフレームを多く含める
    monkeypatch.setattr(detection, 'FEATURE_CHUNK_SAMPLES', 1237)
    audio_feat = create_audio_feat(tmp_path)
    audio = create_pcm(sample_count)

    features, duration_sec = FireRedFeatureExtraction(audio_feat, use_gpu=False).extract(audio)

    # 窓の長さ (400 サンプル) に満たない入力からはフレームが取れない
    expected = compute_reference_features(audio_feat, audio) if sample_count >= 400 else np.zeros((0, 80), np.float32)
    assert features.dtype == torch.float32
    assert duration_sec == sample_count / 16000
    assert tuple(features.shape) == expected.shape
    np.testing.assert_array_equal(features.numpy(), expected)


@pytest.mark.skipif(torch.cuda.is_available() is False, reason='CUDA が使えない環境では GPU の経路を検証できない')
@pytest.mark.parametrize('sample_count', [16000 * 3 + 123, 399, 400, 560])
def test_gpu_features_match_cpu_features(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sample_count: int) -> None:
    audio_feat = create_audio_feat(tmp_path)
    audio = create_pcm(sample_count)
    cpu_features, _ = FireRedFeatureExtraction(audio_feat, use_gpu=False).extract(audio)
    unchunked_features, _ = FireRedFeatureExtraction(audio_feat, use_gpu=True).extract(audio)
    # 区切りを小さくして、区切りの境目で窓の重なりを正しく渡せているかを検証する
    monkeypatch.setattr(detection, 'GPU_FEATURE_CHUNK_FRAMES', 7)
    chunked_features, _ = FireRedFeatureExtraction(audio_feat, use_gpu=True).extract(audio)

    assert unchunked_features.is_cuda is True
    assert unchunked_features.dtype == torch.float32
    assert unchunked_features.shape == cpu_features.shape
    assert chunked_features.shape == cpu_features.shape
    # 研究実装の fbank との差は、FFT の実装の違いによる丸め誤差だけを許す
    np.testing.assert_allclose(unchunked_features.cpu().numpy(), cpu_features.numpy(), rtol=0.0, atol=1e-2)
    np.testing.assert_allclose(chunked_features.cpu().numpy(), unchunked_features.cpu().numpy(), rtol=0.0, atol=1e-5)


@pytest.mark.skipif(torch.cuda.is_available() is False, reason='CUDA が使えない環境では GPU の経路を検証できない')
def test_gpu_out_of_memory_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio_feat = create_audio_feat(tmp_path)
    audio = create_pcm(16000 * 2)
    cpu_features, _ = FireRedFeatureExtraction(audio_feat, use_gpu=False).extract(audio)
    empty_cache_calls: list[None] = []

    def raise_out_of_memory(*args: Any, **kwargs: Any) -> torch.Tensor:
        """
        GPU の fbank の代わりに、VRAM が足りないときの例外を送出する。

        Args:
            *args (Any): fbank の位置引数
            **kwargs (Any): fbank のキーワード引数

        Returns:
            torch.Tensor: 返らない

        Raises:
            torch.cuda.OutOfMemoryError: 常に送出する
        """

        raise torch.cuda.OutOfMemoryError('CUDA out of memory.')

    monkeypatch.setattr(detection.torchaudio_kaldi, 'fbank', raise_out_of_memory)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: empty_cache_calls.append(None))

    features, _ = FireRedFeatureExtraction(audio_feat, use_gpu=True).extract(audio)

    # 検出を止めずに CPU の fbank で求め直し、確保済みの領域を GPU へ返す
    assert features.is_cuda is False
    np.testing.assert_array_equal(features.numpy(), cpu_features.numpy())
    assert len(empty_cache_calls) == 1


@pytest.mark.parametrize(
    ('window_type', 'is_gpu_supported'), [('povey', True), ('hamming', True), ('hann', False), ('sine', False)]
)
def test_unsupported_window_types_use_cpu_fbank(window_type: str, is_gpu_supported: bool) -> None:
    # torchaudio の Kaldi 互換 fbank が扱えない窓の種類では、GPU があっても CPU の fbank で求める
    audio_feat = AudioFeat('')
    audio_feat.fbank.opts.frame_opts.window_type = window_type
    audio = create_pcm(16000)

    extraction = FireRedFeatureExtraction(audio_feat, use_gpu=True)

    assert extraction.use_gpu is is_gpu_supported
    if is_gpu_supported is False:
        features, _ = extraction.extract(audio)
        expected, _ = FireRedFeatureExtraction(audio_feat, use_gpu=False).extract(audio)
        assert features.is_cuda is False
        np.testing.assert_array_equal(features.numpy(), expected.numpy())


@pytest.mark.skipif(torch.cuda.is_available() is False, reason='CUDA が使えない環境では GPU の経路を検証できない')
def test_gpu_features_include_energy_column(monkeypatch: pytest.MonkeyPatch) -> None:
    # 対数エネルギーを使う設定では、mel のビンにエネルギーの列が 1 つ増え、GPU と CPU で同じ並びになる
    audio_feat = AudioFeat('')
    audio_feat.fbank.opts.use_energy = True
    audio = create_pcm(16000 * 2 + 77)
    cpu_features, _ = FireRedFeatureExtraction(audio_feat, use_gpu=False).extract(audio)
    monkeypatch.setattr(detection, 'GPU_FEATURE_CHUNK_FRAMES', 13)

    gpu_features, _ = FireRedFeatureExtraction(audio_feat, use_gpu=True).extract(audio)

    assert cpu_features.shape[1] == 81
    assert gpu_features.shape == cpu_features.shape
    np.testing.assert_allclose(gpu_features.cpu().numpy(), cpu_features.numpy(), rtol=0.0, atol=1e-2)


@pytest.mark.parametrize('is_loudness_normalized', [False, True])
@pytest.mark.parametrize('sample_rate', [16000, 8000])
def test_detect_segments_skips_loudness_normalization_when_requested(
    monkeypatch: pytest.MonkeyPatch,
    is_loudness_normalized: bool,
    sample_rate: int,
) -> None:
    detector = RecordingDetector()
    monkeypatch.setattr(AudioEventDetection, '_create_firered_aed', staticmethod(lambda: detector))
    normalized_lengths: list[int] = []
    original_normalize_loudness = AudioPreprocessing.normalize_loudness

    def record_normalize_loudness(audio: NDArray[np.float32], rate: int) -> NDArray[np.float32]:
        """
        ラウドネスの調整が呼ばれたことを記録してから、元の調整を行う。

        Args:
            audio (NDArray[np.float32]): mono 音声
            rate (int): サンプリング周波数

        Returns:
            NDArray[np.float32]: 目標ラウドネスへ揃えた音声
        """

        normalized_lengths.append(len(audio))
        return original_normalize_loudness(audio, rate)

    monkeypatch.setattr(AudioPreprocessing, 'normalize_loudness', staticmethod(record_normalize_loudness))
    # 目標ラウドネスより十分小さい音にして、調整したかどうかで検出器へ渡る波形の大きさが変わるようにする
    audio = create_pcm(sample_rate * 2).astype(np.float32) / 32767.0 * 0.05
    audio_before = audio.copy()

    segments = AudioEventDetection.detect_segments(audio, sample_rate, is_loudness_normalized=is_loudness_normalized)

    assert segments == []
    assert len(detector.inputs) == 1
    # 呼び出し側の波形は書き換えない
    np.testing.assert_array_equal(audio, audio_before)
    # 期待値の計算も調整を呼ぶので、検出の入口が調整した回数はその前に検査する
    assert normalized_lengths == ([] if is_loudness_normalized is True else [32000])
    # 16kHz 以外の入力は、調整を省いた場合もリサンプルしてから検出器へ渡す
    # 検出器へ渡る PCM は、リサンプル (と調整) をした波形を int16 にしたものと全サンプルで一致する
    _, expected_pcm = compute_expected_decision_pcm(audio_before, sample_rate, is_loudness_normalized)
    np.testing.assert_array_equal(detector.inputs[0], expected_pcm)
    # 調整したかどうかで、検出器へ渡る波形の大きさが変わる
    if is_loudness_normalized is True:
        assert np.abs(detector.inputs[0]).max() < 32767 * 0.06
    else:
        assert np.abs(detector.inputs[0]).max() > 32767 * 0.06


@pytest.mark.parametrize('is_loudness_normalized', [False, True])
@pytest.mark.parametrize('sample_rate', [16000, 8000])
def test_detect_segments_rechecks_short_singing_on_the_same_decision_audio(
    monkeypatch: pytest.MonkeyPatch,
    is_loudness_normalized: bool,
    sample_rate: int,
) -> None:
    # 1.0〜2.3 秒だけ音が鳴り、ほかは無音の 4 秒の音声
    # 音響イベント検出器は 1.0〜2.0 秒を短い歌唱として返し、通常版 VAD は判定し直した範囲 (前後 1 秒の余白付き) の 1.0〜2.0 秒を発話として返す
    duration_samples = sample_rate * 4
    audio = np.zeros(duration_samples, dtype=np.float32)
    tone = create_pcm(int(sample_rate * 1.3)).astype(np.float32) / 32767.0
    audio[sample_rate : sample_rate + len(tone)] = tone
    aed = RecordingDetector({'event2timestamps': {'singing': [(1.0, 2.0)]}})
    vad = RecordingDetector({'timestamps': [(1.0, 2.0)]}, event_count=1)
    monkeypatch.setattr(AudioEventDetection, '_create_firered_aed', staticmethod(lambda: aed))
    monkeypatch.setattr(AudioEventDetection, '_create_firered_vad', staticmethod(lambda: vad))

    segments = AudioEventDetection.detect_segments(audio, sample_rate, is_loudness_normalized=is_loudness_normalized)

    # 音響イベント検出器と通常版 VAD は、どちらも同じ検出用の波形から作った PCM を受け取る
    decision_audio, expected_pcm = compute_expected_decision_pcm(audio, sample_rate, is_loudness_normalized)
    np.testing.assert_array_equal(aed.inputs[0], expected_pcm)
    assert len(vad.inputs) == 1
    np.testing.assert_array_equal(vad.inputs[0], expected_pcm[: int(3.0 * AudioIO.MODEL_SAMPLE_RATE_HZ)])

    # 短い歌唱は発話として取り戻され、終端は音が鳴り止む 2.3 秒付近まで伸びる
    # 伸ばした位置は、同じ検出用の波形で境界の伸長を直接呼んだ結果と一致する
    expected_segments = AudioEventDetection.extend_speech_boundaries(
        [AudioEventSegment(event='speech', start_sec=1.0, end_sec=2.0, confidence=0.0)],
        decision_audio,
        AudioIO.MODEL_SAMPLE_RATE_HZ,
    )
    assert [(segment.event, segment.start_sec, segment.end_sec) for segment in segments] == [
        (segment.event, segment.start_sec, segment.end_sec) for segment in expected_segments
    ]
    assert segments[0].event == 'speech'
    assert segments[0].start_sec == pytest.approx(1.0, abs=0.05)
    assert 2.25 <= segments[0].end_sec <= 2.5


def test_detect_segments_normalizes_loudness_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    # 引数を追加する前の呼び出し方 (位置引数 2 つ) では、これまでどおりラウドネスを揃えてから検出器へ渡す
    detector = RecordingDetector()
    monkeypatch.setattr(AudioEventDetection, '_create_firered_aed', staticmethod(lambda: detector))
    audio = create_pcm(32000).astype(np.float32) / 32767.0 * 0.05

    AudioEventDetection.detect_segments(audio, 16000)

    normalized = AudioPreprocessing.normalize_loudness(audio, 16000)
    expected = (np.clip(normalized, -1.0, 1.0) * 32767.0).astype(np.int16)
    np.testing.assert_array_equal(detector.inputs[0], expected)
