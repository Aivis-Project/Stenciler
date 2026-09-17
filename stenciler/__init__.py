"""
Stenciler の音声処理をライブラリとして使うための公開 API。

WebUI (FastAPI) を起動せずに、音響イベントの検出・前処理・話者割当・話者境界の分割を他のプログラムから呼び出せる。
ここから読み込める名前は `stenciler.app` や `stenciler.routers` に依存しない。
"""

from stenciler.schemas import AudioEventSegment, RegionPayload, RegionTrust
from stenciler.utils.audio_io import AudioIO
from stenciler.utils.audio_preprocessing import AudioPreprocessing
from stenciler.utils.boundaries import SpeechBoundaries
from stenciler.utils.clustering import AnchorPool, AssignmentResult, SegmentAssignment, SpeakerAssignment
from stenciler.utils.detection import AudioEventDetection


__all__ = [
    'AnchorPool',
    'AssignmentResult',
    'AudioEventDetection',
    'AudioEventSegment',
    'AudioIO',
    'AudioPreprocessing',
    'RegionPayload',
    'RegionTrust',
    'SegmentAssignment',
    'SpeakerAssignment',
    'SpeechBoundaries',
]
