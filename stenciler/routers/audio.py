from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, cast

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
import torchaudio
from anime_speaker_embedding import AnimeSpeakerEmbedding
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response
from fireredvad import FireRedVad, FireRedVadConfig
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from pydantic import ValidationError

from stenciler import logging
from stenciler.schemas import ClusterResponse, RegionPayload, VADSegment


router = APIRouter(
    tags=['Audio'],
    prefix='/api',
)

FIREREDVAD_REPO_ID = 'FireRedTeam/FireRedVAD'
FIREREDVAD_SAMPLE_RATE = 16000
TARGET_LOUDNESS_LUFS = -23.0
LONG_SILENCE_THRESHOLD_SECONDS = 6.0
TRIMMED_SILENCE_SECONDS = 5.0
SILENCE_EDGE_MARGIN_SECONDS = 1.5
CLUSTER_WINDOW_SECONDS = 4.0
CLUSTER_ASSIGN_MIN_COSINE = 0.52


def _ReadAudioFile(audio_file: UploadFile) -> tuple[NDArray[np.float32], int]:
    """
    アップロードされた音声ファイルを mono float32 として読み込む。

    Args:
        audio_file (UploadFile): アップロードされた音声ファイル

    Returns:
        tuple[NDArray[np.float32], int]: mono 音声波形とサンプリング周波数
    """

    # FastAPI の UploadFile はファイル名だけでは入力形式を保証できないため、
    # `soundfile` に実データを渡して libsndfile 側で形式判定させる
    audio_bytes = audio_file.file.read()
    if len(audio_bytes) == 0:
        logging.warning('Audio file is empty.')
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail='音声ファイルが空です。',
        )

    try:
        audio_data, sample_rate = sf.read(BytesIO(audio_bytes), dtype='float32', always_2d=True)
    except Exception as ex:
        logging.warning('Audio file could not be decoded:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail='音声ファイルを読み込めませんでした。FLAC / WAV / MP3 の音声ファイルを選択してください。',
        ) from ex

    # Stenciler は話者区間マスクが目的なので、複数チャンネル入力は平均して同じ時間軸へ落とす
    ## チャンネル別編集を許すとマスクの意味が曖昧になるため、サーバー API は常に mono を返す
    mono_audio = np.mean(audio_data, axis=1).astype(np.float32)
    return mono_audio, int(sample_rate)


def _ResampleForModel(audio: NDArray[np.float32], sample_rate: int) -> NDArray[np.float32]:
    """
    推論モデル用に 16kHz mono float32 へ変換する。

    Args:
        audio (NDArray[np.float32]): 入力音声
        sample_rate (int): 入力サンプリング周波数

    Returns:
        NDArray[np.float32]: 16kHz 音声
    """

    # FireRedVAD と anime-speaker-embedding は 16kHz 前提なので、入口で必ず揃える
    if sample_rate == FIREREDVAD_SAMPLE_RATE:
        return audio.astype(np.float32)

    resampled_audio = librosa.resample(
        audio,
        orig_sr=sample_rate,
        target_sr=FIREREDVAD_SAMPLE_RATE,
    )
    return resampled_audio.astype(np.float32)


@lru_cache(maxsize=1)
def _ResolveFireRedVADModelDir() -> Path:
    """
    Hugging Face から FireRedVAD の VAD 重みディレクトリを取得する。

    Returns:
        Path: `cmvn.ark` と `model.pth.tar` を含む VAD ディレクトリ
    """

    # FireRedVAD の PyPI パッケージは推論コードのみなので、公式 HF リポジトリから重みを取得する
    ## 失敗時に別の VAD へ切り替えるとアノテーション基準が変わるため、取得エラーはそのまま API エラーにする
    snapshot_path = Path(
        snapshot_download(
            repo_id=FIREREDVAD_REPO_ID,
            allow_patterns=['VAD/*', 'config.yaml', 'README.md'],
        )
    )
    model_dir = snapshot_path / 'VAD'

    # `from_pretrained()` が必要とするファイルを明示確認し、欠損時は原因を隠さず落とす
    if (model_dir / 'cmvn.ark').exists() is False or (model_dir / 'model.pth.tar').exists() is False:
        raise FileNotFoundError(f'FireRedVAD model files were not found. model_dir: {model_dir}')

    return model_dir


@lru_cache(maxsize=1)
def _CreateFireRedVAD() -> FireRedVad:
    """
    FireRedVAD の推論器を初期化する。

    Returns:
        FireRedVad: 初期化済みの FireRedVAD 推論器
    """

    model_dir = _ResolveFireRedVADModelDir()

    # GPU が利用可能な環境では FireRedVAD の公式実装にそのまま任せる
    ## CPU 環境でも同じモデルを使い、軽量な代替 VAD へ切り替えない
    config = FireRedVadConfig(
        use_gpu=torch.cuda.is_available(),
        speech_threshold=0.4,
        min_speech_frame=12,
        min_silence_frame=10,
        merge_silence_frame=0,
    )
    return FireRedVad.from_pretrained(str(model_dir), config)


def _RunFireRedVAD(audio: NDArray[np.float32], sample_rate: int) -> list[VADSegment]:
    """
    FireRedVAD で発話区間を検出する。

    Args:
        audio (NDArray[np.float32]): mono 音声
        sample_rate (int): 入力サンプリング周波数

    Returns:
        list[VADSegment]: 発話区間一覧
    """

    decision_audio = _ResampleForModel(audio, sample_rate)

    # FireRedVAD の研究実装に合わせ、16kHz float32 を int16 PCM 相当に変換して渡す
    int16_audio = np.clip(decision_audio, -1.0, 1.0)
    int16_audio = (int16_audio * 32767.0).astype(np.int16)

    vad = _CreateFireRedVAD()
    result, _probs = vad.detect(int16_audio)
    payload = cast(dict[str, Any], result)
    timestamps = cast(list[tuple[float, float]], payload['timestamps'])

    segments = [
        VADSegment(
            start_sec=float(start_sec),
            end_sec=float(end_sec),
            confidence=1.0,
        )
        for start_sec, end_sec in timestamps
        if float(end_sec) > float(start_sec)
    ]
    logging.info(f'VAD completed. backend: fireredvad, segments: {len(segments)}')
    return segments


def _NormalizeLoudness(audio: NDArray[np.float32], sample_rate: int) -> NDArray[np.float32]:
    """
    pyln で LUFS ベースのラウドネスノーマライズを行う。

    Args:
        audio (NDArray[np.float32]): mono 音声
        sample_rate (int): サンプリング周波数

    Returns:
        NDArray[np.float32]: ノーマライズ済み音声
    """

    meter = pyln.Meter(sample_rate)
    loudness = meter.integrated_loudness(audio)

    # 完全無音に近い入力は LUFS が非有限値になりうるため、前処理不能な入力として明示的に拒否する
    if np.isfinite(loudness) is False:
        logging.warning('Audio loudness is not finite. The uploaded audio is likely silent.')
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail='音声がほぼ無音のため処理できません。',
        )

    normalized_audio = pyln.normalize.loudness(audio, loudness, TARGET_LOUDNESS_LUFS)
    return np.clip(normalized_audio, -1.0, 1.0).astype(np.float32)


def _TrimLongSilences(
    audio: NDArray[np.float32],
    sample_rate: int,
    segments: list[VADSegment],
) -> NDArray[np.float32]:
    """
    6秒以上の無音を5秒へ短縮する。

    Args:
        audio (NDArray[np.float32]): mono 音声
        sample_rate (int): サンプリング周波数
        segments (list[VADSegment]): FireRedVAD の発話区間

    Returns:
        NDArray[np.float32]: 長い無音を短縮した音声
    """

    # 発話区間がない場合は切り詰め基準がないため、ノーマライズだけ行った音声を返す
    if len(segments) == 0:
        return audio

    keep_ranges: list[tuple[float, float]] = []
    cursor_sec = 0.0
    duration_sec = len(audio) / sample_rate

    for segment in sorted(segments, key=lambda item: item.start_sec):
        gap_start_sec = cursor_sec
        gap_end_sec = min(segment.start_sec, duration_sec)
        gap_duration_sec = gap_end_sec - gap_start_sec

        # 長い無音だけを短縮し、短い間はアノテーション時の文脈としてそのまま残す
        if gap_duration_sec >= LONG_SILENCE_THRESHOLD_SECONDS:
            keep_start_end = min(gap_start_sec + SILENCE_EDGE_MARGIN_SECONDS, gap_end_sec)
            keep_end_start = max(gap_end_sec - SILENCE_EDGE_MARGIN_SECONDS, keep_start_end)
            middle_keep_sec = max(
                0.0, TRIMMED_SILENCE_SECONDS - (keep_start_end - gap_start_sec) - (gap_end_sec - keep_end_start)
            )
            middle_start = max(keep_start_end, (keep_start_end + keep_end_start - middle_keep_sec) / 2.0)
            middle_end = min(keep_end_start, middle_start + middle_keep_sec)
            keep_ranges.extend(
                [
                    (gap_start_sec, keep_start_end),
                    (middle_start, middle_end),
                    (keep_end_start, gap_end_sec),
                ]
            )
        else:
            keep_ranges.append((gap_start_sec, gap_end_sec))

        keep_ranges.append((max(segment.start_sec, 0.0), min(segment.end_sec, duration_sec)))
        cursor_sec = max(cursor_sec, segment.end_sec)

    # 最終発話以降の長い余白も同じ規則で扱う
    if cursor_sec < duration_sec:
        tail_duration_sec = duration_sec - cursor_sec
        if tail_duration_sec >= LONG_SILENCE_THRESHOLD_SECONDS:
            keep_ranges.append((cursor_sec, min(cursor_sec + TRIMMED_SILENCE_SECONDS, duration_sec)))
        else:
            keep_ranges.append((cursor_sec, duration_sec))

    chunks: list[NDArray[np.float32]] = []
    for start_sec, end_sec in keep_ranges:
        start_index = max(0, round(start_sec * sample_rate))
        end_index = min(len(audio), round(end_sec * sample_rate))
        if end_index > start_index:
            chunks.append(audio[start_index:end_index])

    if len(chunks) == 0:
        return audio

    return np.concatenate(chunks).astype(np.float32)


def _EncodeFLAC(audio: NDArray[np.float32], sample_rate: int) -> bytes:
    """
    mono float32 音声を FLAC にエンコードする。

    Args:
        audio (NDArray[np.float32]): mono 音声
        sample_rate (int): サンプリング周波数

    Returns:
        bytes: FLAC バイト列
    """

    output = BytesIO()
    sf.write(output, audio, sample_rate, format='FLAC')
    return output.getvalue()


@lru_cache(maxsize=1)
def _CreateSpeakerEmbeddingModel() -> AnimeSpeakerEmbedding:
    """
    anime-speaker-embedding の VA 版モデルを初期化する。

    Returns:
        AnimeSpeakerEmbedding: 初期化済みモデル
    """

    # 要件定義書では anime-speaker-embedding の VA 版を使うため、variant を固定する
    model = AnimeSpeakerEmbedding(variant='va')
    model.eval()
    return model


def _ExtractEmbedding(
    decision_audio: NDArray[np.float32],
    start_sec: float,
    end_sec: float,
) -> NDArray[np.float32]:
    """
    指定区間から VA embedding を抽出する。

    Args:
        decision_audio (NDArray[np.float32]): 16kHz 音声
        start_sec (float): 開始時刻
        end_sec (float): 終了時刻

    Returns:
        NDArray[np.float32]: L2 正規化済み embedding
    """

    model = _CreateSpeakerEmbeddingModel()
    audio_length = len(decision_audio)
    start_index = max(0, round(start_sec * FIREREDVAD_SAMPLE_RATE))
    end_index = min(audio_length, round(end_sec * FIREREDVAD_SAMPLE_RATE))

    # 4秒窓を基準にし、短いアンカーや短い VAD 区間はゼロ詰めで同じモデル経路に通す
    window_length = round(CLUSTER_WINDOW_SECONDS * FIREREDVAD_SAMPLE_RATE)
    waveform = decision_audio[start_index:end_index]
    if waveform.shape[0] > window_length:
        waveform = waveform[:window_length]
    if waveform.shape[0] < window_length:
        padded_waveform = np.zeros(window_length, dtype=np.float32)
        padded_waveform[: waveform.shape[0]] = waveform
        waveform = padded_waveform

    batch_tensor = torch.from_numpy(waveform.astype(np.float32)).unsqueeze(0).to(model.device)
    with torch.inference_mode():
        embedding_tensor = model(batch_tensor).squeeze(0).squeeze(0)
        embedding_tensor = torch.nn.functional.normalize(embedding_tensor, dim=0)
    return embedding_tensor.detach().cpu().numpy().astype(np.float32)


def _ParseJSONForm(value: str, label: str) -> Any:
    """
    multipart の JSON 文字列を解析する。

    Args:
        value (str): JSON 文字列
        label (str): エラー表示用の項目名

    Returns:
        Any: 解析済み JSON
    """

    try:
        return json.loads(value)
    except json.JSONDecodeError as ex:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f'Invalid JSON form field: {label}',
        ) from ex


def _ParseJSONListForm(value: str, label: str) -> list[Any]:
    """
    multipart の JSON 文字列を list として解析する。

    Args:
        value (str): JSON 文字列
        label (str): エラー表示用の項目名

    Returns:
        list[Any]: 解析済み JSON 配列
    """

    parsed_value = _ParseJSONForm(value, label)

    # フォーム上は文字列なので、API 境界で配列かどうかを確定して 422 として返す
    if isinstance(parsed_value, list) is False:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f'{label} must be a JSON array.',
        )

    return parsed_value


def _BuildSafeOutputFilename(filename: str | None) -> str:
    """
    Content-Disposition に入れる前処理済み FLAC のファイル名を作る。

    Args:
        filename (str | None): アップロード元のファイル名

    Returns:
        str: ASCII の安全なファイル名
    """

    # ブラウザ由来のファイル名でもヘッダーに入る値なので、英数字と区切り記号だけに絞る
    stem = Path(filename or 'audio').stem
    safe_stem = ''.join(
        character
        for character in stem
        if character.isascii() is True and (character.isalnum() is True or character in '-_')
    )

    # 日本語ファイル名だけの場合でも Content-Disposition が空にならないようにする
    if len(safe_stem) == 0:
        safe_stem = 'audio'

    return f'{safe_stem}_preprocessed.flac'


@router.post('/vad', response_model=list[VADSegment])
async def VADAPI(
    audio: Annotated[UploadFile, File(description='発話区間を検出する音声ファイル')],
) -> list[VADSegment]:
    """
    FireRedVAD で発話区間を検出します。<br>
    FireRedVAD の公式 Hugging Face 重みを使用し、別方式へのフォールバックは行いません。

    Args:
        audio (UploadFile): 音声ファイル

    Returns:
        list[VADSegment]: 発話区間一覧
    """

    try:
        waveform, sample_rate = _ReadAudioFile(audio)
        return _RunFireRedVAD(waveform, sample_rate)
    except HTTPException:
        raise
    except Exception as ex:
        logging.error('Failed to run FireRedVAD:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='FireRedVAD の実行に失敗しました。',
        ) from ex


@router.post(
    '/preprocess',
    response_class=Response,
    responses={
        status.HTTP_200_OK: {
            'description': '前処理済み FLAC',
            'content': {
                'audio/flac': {
                    'schema': {
                        'type': 'string',
                        'format': 'binary',
                    },
                },
            },
        },
    },
)
async def PreprocessAPI(
    audio: Annotated[UploadFile, File(description='前処理する音声ファイル')],
) -> Response:
    """
    FireRedVAD と pyln で音声を前処理し、FLAC として返します。<br>
    長い無音は5秒へ短縮し、以後のアノテーション対象音声として扱います。

    Args:
        audio (UploadFile): 音声ファイル

    Returns:
        Response: 前処理済み FLAC
    """

    try:
        waveform, sample_rate = _ReadAudioFile(audio)
        vad_segments = _RunFireRedVAD(waveform, sample_rate)
        normalized_audio = _NormalizeLoudness(waveform, sample_rate)
        trimmed_audio = _TrimLongSilences(normalized_audio, sample_rate, vad_segments)
        flac_bytes = _EncodeFLAC(trimmed_audio, sample_rate)
        output_name = _BuildSafeOutputFilename(audio.filename)
        return Response(
            content=flac_bytes,
            media_type='audio/flac',
            headers={'Content-Disposition': f'attachment; filename="{output_name}"'},
        )
    except HTTPException:
        raise
    except Exception as ex:
        logging.error('Failed to preprocess audio:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='音声の前処理に失敗しました。',
        ) from ex


@router.post('/cluster', response_model=ClusterResponse)
async def ClusterAPI(
    audio: Annotated[UploadFile, File(description='クラスタリング対象の音声ファイル')],
    regions: Annotated[str, Form(description='既存選択範囲 JSON')],
    vad_segments: Annotated[str, Form(description='VAD 区間 JSON')],
) -> ClusterResponse:
    """
    anime-speaker-embedding VA 版で話者ごとの自動選択範囲を提案します。<br>
    各話者には最低1つの手動選択範囲が必要です。

    Args:
        audio (UploadFile): 音声ファイル
        regions (str): 既存選択範囲 JSON
        vad_segments (str): VAD 区間 JSON

    Returns:
        ClusterResponse: 話者ごとの自動提案区間
    """

    try:
        region_payloads = [RegionPayload.model_validate(item) for item in _ParseJSONListForm(regions, 'regions')]
        vad_payloads = [VADSegment.model_validate(item) for item in _ParseJSONListForm(vad_segments, 'vad_segments')]

        if len(region_payloads) == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail='自動検出には各話者のアンカーになる選択範囲が必要です。',
            )

        waveform, sample_rate = _ReadAudioFile(audio)
        decision_audio = _ResampleForModel(waveform, sample_rate)

        anchors_by_speaker: dict[str, list[NDArray[np.float32]]] = {}
        for region in region_payloads:
            if region.end_sec <= region.start_sec:
                continue
            anchors_by_speaker.setdefault(region.speaker_id, []).append(
                _ExtractEmbedding(decision_audio, region.start_sec, region.end_sec)
            )

        if len(anchors_by_speaker) == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail='自動検出に使える選択範囲がありません。',
            )

        centroids_by_speaker = {
            speaker_id: [vector / max(float(np.linalg.norm(vector)), 1e-8) for vector in vectors]
            for speaker_id, vectors in anchors_by_speaker.items()
        }
        regions_by_speaker: dict[str, list[RegionPayload]] = {speaker_id: [] for speaker_id in centroids_by_speaker}

        for segment in vad_payloads:
            if segment.end_sec <= segment.start_sec:
                continue

            segment_embedding = _ExtractEmbedding(decision_audio, segment.start_sec, segment.end_sec)
            best_speaker_id: str | None = None
            best_cosine = -1.0

            # 各話者の複数アンカーに対する max-cos で、手動選択範囲の多様性を保持する
            for speaker_id, centroids in centroids_by_speaker.items():
                speaker_cosine = max(float(np.dot(segment_embedding, centroid)) for centroid in centroids)
                if speaker_cosine > best_cosine:
                    best_speaker_id = speaker_id
                    best_cosine = speaker_cosine

            # 閾値未満のセグメントは、誤った一括適用を避けるため提案対象から外す
            if best_speaker_id is not None and best_cosine >= CLUSTER_ASSIGN_MIN_COSINE:
                regions_by_speaker[best_speaker_id].append(
                    RegionPayload(
                        speaker_id=best_speaker_id,
                        start_sec=segment.start_sec,
                        end_sec=segment.end_sec,
                    )
                )

        logging.info(f'Cluster completed. speakers: {len(regions_by_speaker)}')
        return ClusterResponse(regions_by_speaker=regions_by_speaker)
    except HTTPException:
        raise
    except ValidationError as ex:
        logging.warning('Invalid cluster payload:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail='自動検出に渡された選択範囲または VAD 区間の形式が不正です。',
        ) from ex
    except Exception as ex:
        logging.error('Failed to cluster speech segments:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='話者の自動検出に失敗しました。',
        ) from ex
