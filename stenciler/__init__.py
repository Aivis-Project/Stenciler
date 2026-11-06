"""
Stenciler の音声処理をライブラリとして使うための公開 API。

WebUI (FastAPI) を起動せずに、音響イベントの検出・前処理・話者割当・話者境界の分割・未知の声の判定を他のプログラムから呼び出せる。
ここから読み込める名前は `stenciler.app` や `stenciler.routers` に依存しない。
"""

from stenciler.audio.detection import AudioEventDetection
from stenciler.audio.io import AudioIO
from stenciler.audio.preprocessing import AudioPreprocessing
from stenciler.schemas import AudioEventSegment, RegionPayload, RegionTrust
from stenciler.speakers.assignment import (
    AnchorPool,
    AssignmentResult,
    SegmentAssignment,
    SpeakerAssignment,
    SpeakerProposal,
)
from stenciler.speakers.boundaries import SpeechBoundaries
from stenciler.speakers.judgement import JudgedSpeakerVote, SpeakerRegionJudgement, SpeakerVote
from stenciler.speakers.voices import UnknownVoiceDetection, UnknownVoiceMap


__all__ = [
    'AnchorPool',
    'AssignmentResult',
    'AudioEventDetection',
    'AudioEventSegment',
    'AudioIO',
    'AudioPreprocessing',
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
