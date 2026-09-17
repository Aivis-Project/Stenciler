"""
テスト共通の fixture。話者埋め込みモデルや音声には依存せず、合成した埋め込みと波形で割当・境界の規則を検証する。
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from stenciler.speakers.assignment import CLUSTERING_SAMPLE_RATE_HZ


def unit(vector: NDArray[np.float64]) -> NDArray[np.float32]:
    """L2 正規化した float32 のベクトルを返す。"""

    return (vector / np.linalg.norm(vector)).astype(np.float32)


@pytest.fixture
def speaker_centers() -> dict[str, NDArray[np.float32]]:
    """互いにほぼ直交する 3 話者 (a・b・c) の中心ベクトル。"""

    rng = np.random.default_rng(0)
    return {name: unit(rng.normal(size=32)) for name in ('a', 'b', 'c')}


@pytest.fixture
def sample_around() -> Callable[[NDArray[np.float32], int, int, float], NDArray[np.float32]]:
    """中心ベクトルの周りに散らした埋め込み (演技の振れの代わり) を作る関数。"""

    def _sample(center: NDArray[np.float32], count: int, seed: int, noise: float = 0.35) -> NDArray[np.float32]:
        rng = np.random.default_rng(seed)
        return np.stack([unit(center + noise * rng.normal(size=center.shape[0])) for _ in range(count)], axis=0)

    return _sample


@pytest.fixture
def tone() -> Callable[[float, float], NDArray[np.float32]]:
    """指定した長さと振幅の 220Hz の正弦波 (16kHz) を作る関数。"""

    def _tone(seconds: float, amplitude: float) -> NDArray[np.float32]:
        t = np.arange(round(seconds * CLUSTERING_SAMPLE_RATE_HZ)) / CLUSTERING_SAMPLE_RATE_HZ
        return (amplitude * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)

    return _tone
