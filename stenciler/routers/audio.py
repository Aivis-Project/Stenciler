from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response
from numpy.typing import NDArray
from pydantic import ValidationError

from stenciler import logging
from stenciler.audio.detection import AudioEventDetection
from stenciler.audio.io import AudioIO
from stenciler.audio.preprocessing import AudioPreprocessing
from stenciler.schemas import AudioEventSegment, ClusterResponse, RegionPayload
from stenciler.speakers.assignment import SpeakerAssignment


router = APIRouter(
    tags=['Audio'],
    prefix='/api',
)


def _ReadUploadedAudio(audio_file: UploadFile) -> tuple[NDArray[np.float32], int]:
    """
    アップロードされた音声ファイルを mono float32 として読み込む。

    Args:
        audio_file (UploadFile): アップロードされた音声ファイル

    Returns:
        tuple[NDArray[np.float32], int]: mono 音声波形とサンプリング周波数
    """

    # FastAPI の UploadFile はファイル名だけでは入力形式を保証できないため、
    # 生バイト列を `AudioIO` に渡して libsndfile 側で形式判定させる
    audio_bytes = audio_file.file.read()
    try:
        return AudioIO.read_mono_from_bytes(audio_bytes)
    except ValueError as ex:
        logging.warning('Audio file could not be read:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(ex),
        ) from ex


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


@router.post(
    '/detect',
    summary='音響イベント区間を検出する',
    response_model=list[AudioEventSegment],
)
async def DetectAPI(
    audio: Annotated[UploadFile, File(description='音響イベントを検出する音声ファイル')],
) -> list[AudioEventSegment]:
    """
    **アップロードされた音声ファイルから、発話と歌唱・音楽の区間を検出します。**<br>
    各区間の種別・開始・終了時刻 (秒) と信頼度を返します。
    """

    try:
        waveform, sample_rate = _ReadUploadedAudio(audio)
        return AudioEventDetection.detect_segments(waveform, sample_rate)
    except HTTPException:
        raise
    except Exception as ex:
        logging.error('[DetectAPI] Failed to run audio event detection:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='音響イベントの検出に失敗しました。',
        ) from ex


@router.post(
    '/preprocess',
    summary='音声を前処理して FLAC を返す',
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
    **音声ファイルをアノテーション用に前処理し、FLAC 形式で返します。**<br>
    音響イベントの検出、連続発話区間ごとのラウドネス正規化、長い無音区間の短縮を行います。
    """

    try:
        waveform, sample_rate = _ReadUploadedAudio(audio)

        # 元の波形のラウドネスで無音の入力を判定する
        file_loudness = AudioPreprocessing.measure_loudness(waveform, sample_rate)
        if AudioPreprocessing.is_measurable_loudness(file_loudness) is False:
            logging.warning('[PreprocessAPI] Audio loudness is below the measurable range. The audio is likely silent.')
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail='音声がほぼ無音のため処理できません。',
            )

        # 検出器は内部で推論用の音量に揃える。保存する音声は元の波形から区間ごとに調整する
        event_segments = AudioEventDetection.detect_segments(waveform, sample_rate)
        normalized_audio = AudioPreprocessing.normalize_continuous_speech(waveform, sample_rate, event_segments)
        trimmed_audio = AudioPreprocessing.trim_long_silences(normalized_audio, sample_rate, event_segments)
        flac_bytes = AudioIO.encode_flac(trimmed_audio, sample_rate)
        output_name = _BuildSafeOutputFilename(audio.filename)
        return Response(
            content=flac_bytes,
            media_type='audio/flac',
            headers={'Content-Disposition': f'attachment; filename="{output_name}"'},
        )
    except HTTPException:
        raise
    except Exception as ex:
        logging.error('[PreprocessAPI] Failed to preprocess audio:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='音声の前処理に失敗しました。',
        ) from ex


@router.post(
    '/cluster',
    summary='話者ごとの自動選択範囲を提案する',
    response_model=ClusterResponse,
)
async def ClusterAPI(
    audio: Annotated[UploadFile, File(description='クラスタリング対象の音声ファイル')],
    regions: Annotated[
        str,
        Form(
            description='既存選択範囲 JSON (手動リージョンのみ)。各要素の speaker_kind が normal ならアンカー、other なら提案のマスクとして使う'
        ),
    ],
    audio_event_segments: Annotated[str, Form(description='音響イベント区間 JSON')],
) -> ClusterResponse:
    """
    **話者ごとの自動選択範囲を提案します。**<br>
    各話者に最低1つの手動選択範囲 (アンカー) を指定し、音響イベント区間とあわせて送信してください。<br>
    「その他」トラック (ガヤや単独で話すモブなど、複数の声をまとめた区分) の範囲は `speaker_kind` を `other` にして送ってください。アンカーにはならず、その範囲が半分以上を占める発話区間は提案せず、その範囲をまたぐ同じ話者の結合も打ち切ります。`speaker_kind` を省いた範囲は `normal` (1人の話者のアンカー) として扱います。
    """

    try:
        region_payloads = [RegionPayload.model_validate(item) for item in _ParseJSONListForm(regions, 'regions')]
        event_payloads = [
            AudioEventSegment.model_validate(item)
            for item in _ParseJSONListForm(audio_event_segments, 'audio_event_segments')
        ]

        if len(region_payloads) == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail='自動検出には各話者のアンカーになる選択範囲が必要です。',
            )

        waveform, sample_rate = _ReadUploadedAudio(audio)
        decision_audio = AudioIO.resample_for_model(waveform, sample_rate)

        # 人が検収する前提なので、アンカーのどの話者にも似ていない声は捨てずに要確認として提案する
        proposal = SpeakerAssignment.propose_regions(
            decision_audio, region_payloads, event_payloads, should_flag_unknown_voices=True
        )
        return ClusterResponse(
            regions_by_speaker=proposal.regions_by_speaker,
            unassigned_counts=proposal.unassigned_counts,
            review_counts=proposal.review_counts,
        )
    except HTTPException:
        raise
    except ValidationError as ex:
        logging.warning('[ClusterAPI] Invalid cluster payload:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail='自動検出に渡された選択範囲または音響イベント区間の形式が不正です。',
        ) from ex
    except ValueError as ex:
        # pydantic の ValidationError は ValueError のサブクラスなので、この節は SpeakerAssignment.propose_regions が明示的に送出した「アンカーが1件もない」を捉える
        logging.warning('[ClusterAPI] Cluster request has no usable anchors:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(ex),
        ) from ex
    except Exception as ex:
        logging.error('[ClusterAPI] Failed to cluster speech segments:', exc_info=ex)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='話者の自動検出に失敗しました。',
        ) from ex
