from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from fireredvad import FireRedAed, FireRedAedConfig
from huggingface_hub import snapshot_download
from numpy.typing import NDArray

from stenciler import logging
from stenciler.schemas import AudioEventSegment, AudioEventType
from stenciler.utils.audio_io import AudioIO
from stenciler.utils.audio_preprocessing import AudioPreprocessing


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


class AudioEventDetection:
    """
    FireRedAed による音響イベント (発話・歌唱・音楽) の検出を担う。
    """

    @staticmethod
    def detect_segments(audio: NDArray[np.float32], sample_rate: int) -> list[AudioEventSegment]:
        """
        FireRedAed で発話・歌唱・音楽の区間を検出する。

        検出は常にファイル全体を目標ラウドネスへ揃えた波形に対して行う。
        小さく録れた音源でも検出器へ同じ水準の入力を渡すためで、このゲインは検出のためだけに使い呼び出し側の音声には影響しない。

        Args:
            audio (NDArray[np.float32]): mono 音声
            sample_rate (int): 入力サンプリング周波数

        Returns:
            list[AudioEventSegment]: 音響イベント区間一覧 (時系列順)
        """

        decision_audio = AudioIO.resample_for_model(audio, sample_rate)
        decision_audio = AudioPreprocessing.normalize_loudness(decision_audio, AudioIO.MODEL_SAMPLE_RATE_HZ)

        # FireRedAed の研究実装に合わせ、16kHz float32 を int16 PCM 相当に変換して渡す
        int16_audio = np.clip(decision_audio, -1.0, 1.0)
        int16_audio = (int16_audio * 32767.0).astype(np.int16)

        detector = AudioEventDetection._create_firered_aed()
        result, probs = detector.detect(int16_audio)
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

        # イベント種別ごとに独立して後処理されるため、時系列順に並べ直してから返す
        segments.sort(key=lambda segment: (segment.start_sec, segment.end_sec))
        speech_count = len([segment for segment in segments if segment.event == 'speech'])
        logging.info(
            f'Audio event detection completed. backend: fireredvad (AED), '
            f'segments: {len(segments)}, speech: {speech_count}, non_speech: {len(segments) - speech_count}'
        )
        return segments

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
    @lru_cache(maxsize=1)
    def _resolve_firered_aed_model_dir() -> Path:
        """
        Hugging Face から FireRedAed の重みディレクトリを取得する。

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
                allow_patterns=['AED/*', 'config.yaml', 'README.md'],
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
        return FireRedAed.from_pretrained(str(model_dir), config)
