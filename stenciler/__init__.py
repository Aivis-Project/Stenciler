"""
Stenciler のサーバー側に実装されている各種音声処理をライブラリとして呼び出すための公開 API 。

Web UI (FastAPI) を起動せずに、音響イベントの検出 / 前処理 / 話者割当 / 話者境界の分割 / 未知の声の判定といった処理を他のプログラムから呼び出せる。
ライブラリとしての Stenciler を構成する各モジュールは、Web UI 実装である `stenciler.app` や `stenciler.routers` に依存してはならない。
呼び出し側が入力の準備や結果の扱いに使う定数 (埋め込みのサンプリングレートと窓の長さ・割当の margin の閾値・話者ダイアライゼーションのモデル ID) も公開 API に含める。
"""

from stenciler.audio.detection import AudioEventDetection
from stenciler.audio.io import AudioIO
from stenciler.audio.preprocessing import AudioPreprocessing
from stenciler.schemas import AudioEventSegment, RegionPayload, RegionTrust
from stenciler.speakers.assignment import (
    ASSIGN_MARGIN_THRESHOLD,
    CLUSTER_WINDOW_SECONDS,
    CLUSTERING_SAMPLE_RATE_HZ,
    AnchorPool,
    AssignmentResult,
    AudioSamples,
    SegmentAssignment,
    SpeakerAssignment,
    SpeakerProposal,
)
from stenciler.speakers.boundaries import SpeechBoundaries
from stenciler.speakers.judgement import JudgedSpeakerVote, SpeakerRegionJudgement, SpeakerVote
from stenciler.speakers.voices import DIARIZATION_MODEL_ID, UnknownVoiceDetection, UnknownVoiceMap


__all__ = [
    'ASSIGN_MARGIN_THRESHOLD',
    'CLUSTERING_SAMPLE_RATE_HZ',
    'CLUSTER_WINDOW_SECONDS',
    'DIARIZATION_MODEL_ID',
    'AnchorPool',
    'AssignmentResult',
    'AudioEventDetection',
    'AudioEventSegment',
    'AudioIO',
    'AudioPreprocessing',
    'AudioSamples',
    'JudgedSpeakerVote',
    'RegionPayload',
    'RegionTrust',
    'SegmentAssignment',
    'SpeakerAssignment',
    'SpeakerProposal',
    'SpeakerRegionJudgement',
    'SpeakerVote',
    'SpeechBoundaries',
    'UnknownVoiceDetection',
    'UnknownVoiceMap',
]
