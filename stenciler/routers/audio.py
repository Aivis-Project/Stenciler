from __future__ import annotations

import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, cast

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
from anime_speaker_embedding import AnimeSpeakerEmbedding
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response
from fireredvad import FireRedVad, FireRedVadConfig
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from pydantic import ValidationError
from sklearn.cluster import AgglomerativeClustering

from stenciler import logging
from stenciler.schemas import ClusterResponse, RegionPayload, VADSegment


router = APIRouter(
    tags=['Audio'],
    prefix='/api',
)

FIREREDVAD_REPO_ID = 'FireRedTeam/FireRedVAD'
FIREREDVAD_SAMPLE_RATE = 16000
TARGET_LOUDNESS_LUFS = -23.0
# VAD で検出した無音 (発話と発話の間) が以下以上なら短縮対象にする
## 設計意図: 2.5秒以上の無音は冗長で、エディタ上で再生やシークを繰り返す際の作業負荷が高いため短縮する
LONG_SILENCE_THRESHOLD_SECONDS = 2.5
# 短縮後に残す無音の合計秒数 (中間から削り、左右にバランスして残す)
## 設計意図: 完全に0秒に詰めると話者交代の間が突然になり聞き取りづらいので2.0秒残す
TRIMMED_SILENCE_SECONDS = 2.0
# anime-speaker-embedding の入力窓 (秒)
## 設計意図: 4秒窓は話者埋め込みが安定しやすい標準的な窓長
##   (短窓は埋め込み精度低下、長窓は窓内に複数話者を含むリスクが上がる)
CLUSTER_WINDOW_SECONDS = 4.0

# AHC (Agglomerative Hierarchical Clustering) の距離閾値
## 設計意図:
##   AHC (average linkage, cosine 距離) が
##   他方式より明確に安定した精度を示した。HDBSCAN は短窓ノイズで
##   クラスタ崩壊するので採用しない。
##   ただし音源分離後の音声では分離前と比べて cosine スケールが
##   0.1〜0.5 に縮む傾向があるため、Stenciler ではややタイトな 0.65 を採用する
##   (threshold sensitivity ±0.05 帯の中で性能はほぼ同等と確認されている)
CLUSTER_AHC_DISTANCE_THRESHOLD = 0.65

# 島 → 話者の最終割当に使う最低 cosine 類似度
## 設計意図: 旧閾値の 0.52 はクリーン音声向けで、音源分離後の音声には厳しすぎる
##   cosine 類似度が 0.40 を下回ると別話者である可能性が高いため、その手前で守る
##   anchor-guided なので「未確定の島は割り当てしない」方が安全 (人間が後で手動で拾える)
CLUSTER_ASSIGN_MIN_COSINE = 0.40

# AHC をスキップするセグメント数の下限 (これ未満は AHC を回さず 1セグメント=1島として扱う)
## 設計意図: sklearn の AgglomerativeClustering は n_samples<2 で例外を出すので退避経路
CLUSTER_AHC_MIN_SEGMENTS = 2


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
    2.5秒以上の無音を2.0秒へ短縮する。中間からのみ削り、左右の余韻は必ず残す。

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

    def append_gap(gap_start_sec: float, gap_end_sec: float) -> None:
        """
        VAD で検出された無音区間 (発話間ギャップ) を、ルールに従って keep_ranges に追加する。
        """

        gap_duration_sec = gap_end_sec - gap_start_sec
        # 閾値未満ならそのまま全部残す (短い間は文脈として重要)
        if gap_duration_sec < LONG_SILENCE_THRESHOLD_SECONDS:
            keep_ranges.append((gap_start_sec, gap_end_sec))
            return

        # 長い無音は「中間から」だけ削って2.0秒に縮める
        ## 設計意図: VAD で検出されきれてない余韻があるかもしれないので、
        ## 境界をバッサリ切って人工無音を挟むのは NG。中間から削れば左右の余韻が必ず温存される
        # 例: 10秒無音 → 中間から 8秒削る → 左 1.0秒 + 右 1.0秒 =2.0秒残る
        # 残したい合計は TRIMMED_SILENCE_SECONDS (2.0秒) なので、左右にそれぞれ 1.0秒ずつ残す
        keep_each_side_sec = TRIMMED_SILENCE_SECONDS / 2.0
        keep_ranges.append((gap_start_sec, gap_start_sec + keep_each_side_sec))
        keep_ranges.append((gap_end_sec - keep_each_side_sec, gap_end_sec))

    for segment in sorted(segments, key=lambda item: item.start_sec):
        # ひとつ前の発話末尾 (cursor) から今回の発話頭までを「無音区間」として扱う
        gap_start_sec = cursor_sec
        gap_end_sec = max(min(segment.start_sec, duration_sec), gap_start_sec)
        append_gap(gap_start_sec, gap_end_sec)

        # 発話本体は無条件にそのまま残す
        keep_ranges.append((max(segment.start_sec, 0.0), min(segment.end_sec, duration_sec)))
        cursor_sec = max(cursor_sec, segment.end_sec)

    # 最終発話以降の末尾余白も同じ規則で扱う
    if cursor_sec < duration_sec:
        append_gap(cursor_sec, duration_sec)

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
    2.5秒以上の無音は中間からのみ削って2.0秒に短縮し、以後のアノテーション対象音声として扱います。<br>
    VAD で拾えない余韻を温存するため、無音区間の左右1.0秒ずつは必ず残します。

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


def _L2Normalize(vector: NDArray[np.float32]) -> NDArray[np.float32]:
    """
    L2 ノルムで正規化したベクトルを返す。

    Args:
        vector (NDArray[np.float32]): 任意ベクトル

    Returns:
        NDArray[np.float32]: 単位長ベクトル
    """

    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


def _RunAHC(embeddings: NDArray[np.float32]) -> NDArray[np.int64]:
    """
    cosine 距離の Agglomerative Hierarchical Clustering (average linkage) でラベル付けする。

    設計意図:
        この組み合わせ (average linkage / cosine 距離 / distance_threshold) が、HDBSCAN を
        含む他方式 (complete linkage、KNN-Louvain、HDBSCAN、two_stage) との比較で最良。
        HDBSCAN は短窓ノイズで密度が崩れ、複数話者をブリッジしてクラスタが激減する経験則
        があるため採用しない。

    Args:
        embeddings (NDArray[np.float32]): セグメント別の埋め込み (N×D)

    Returns:
        NDArray[np.int64]: 各セグメントの島ラベル
    """

    # AgglomerativeClustering は n_samples<2 で例外を投げるため、退避経路を用意する
    if embeddings.shape[0] < CLUSTER_AHC_MIN_SEGMENTS:
        return np.arange(embeddings.shape[0], dtype=np.int64)

    # sklearn の AgglomerativeClustering は n_clusters=None と distance_threshold を同時に渡す API だが、
    # 型スタブが Optional を欠いているので type: ignore で型エラーを避ける
    model = AgglomerativeClustering(
        n_clusters=None,  # type: ignore[arg-type]
        metric='cosine',
        linkage='average',
        distance_threshold=CLUSTER_AHC_DISTANCE_THRESHOLD,
    )
    return np.asarray(model.fit_predict(embeddings), dtype=np.int64)


@router.post('/cluster', response_model=ClusterResponse)
async def ClusterAPI(
    audio: Annotated[UploadFile, File(description='クラスタリング対象の音声ファイル')],
    regions: Annotated[str, Form(description='既存選択範囲 JSON')],
    vad_segments: Annotated[str, Form(description='VAD 区間 JSON')],
) -> ClusterResponse:
    """
    anime-speaker-embedding VA 版 + アンカー誘導型 AHC で話者ごとの自動選択範囲を提案します。<br>
    各話者には最低1つの手動選択範囲 (アンカー) が必要です。

    アルゴリズム:<br>
    1. 全 VAD セグメントの埋め込みを抽出<br>
    2. AHC (average linkage / cosine 距離 / distance_threshold=0.65) で島にまとめる<br>
    3. 各島の代表 (mean + L2 normalize) と話者アンカーの最大 cosine で割当先を決定<br>
    4. 閾値 (0.40) 未満の島は提案対象から外す (人間が後で手動で拾える)<br>

    この手法により、同一話者の異なる演技トーンが分散して別話者に飛ぶことを防ぎ、
    ユーザーが置いた少数アンカーから「同じ話者のもっと広い演技幅」を発見できます。

    Args:
        audio (UploadFile): 音声ファイル
        regions (str): 既存選択範囲 JSON (= ユーザーアンカー)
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

        # ***** Step 1: 話者ごとのアンカー埋め込みを抽出 (L2 normalize 済み) *****
        ## 設計意図: 各アンカーをそのまま個別の centroid として保持し、
        ##   後段で「島代表 vs 各アンカーの max cosine」を取ることで、
        ##   同一話者の異なる演技トーンを失わない (multi-centroid max-cos の戦略)
        anchors_by_speaker: dict[str, list[NDArray[np.float32]]] = {}
        for region in region_payloads:
            if region.end_sec <= region.start_sec:
                continue
            raw_anchor = _ExtractEmbedding(decision_audio, region.start_sec, region.end_sec)
            anchors_by_speaker.setdefault(region.speaker_id, []).append(_L2Normalize(raw_anchor))

        if len(anchors_by_speaker) == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail='自動検出に使える選択範囲がありません。',
            )

        # ***** Step 2: 全 VAD セグメントの埋め込みを一括抽出 *****
        valid_segments: list[VADSegment] = [seg for seg in vad_payloads if seg.end_sec > seg.start_sec]
        regions_by_speaker: dict[str, list[RegionPayload]] = {speaker_id: [] for speaker_id in anchors_by_speaker}

        # VAD セグメントがない場合は何も返さない (空の提案)
        if len(valid_segments) == 0:
            logging.info('Cluster skipped. No valid VAD segments.')
            return ClusterResponse(regions_by_speaker=regions_by_speaker)

        segment_embeddings = np.stack(
            [_ExtractEmbedding(decision_audio, seg.start_sec, seg.end_sec) for seg in valid_segments],
            axis=0,
        ).astype(np.float32)

        # ***** Step 3: AHC で「島」にまとめる *****
        ## 同じ話者の演技トーンが少しずつ違う複数セグメントを、まとめて1つの島として扱う
        ##   これにより、後段の話者割当が「セグメント単独 vs アンカー」ではなく
        ##   「島全体 vs アンカー」になり、誤割当が大幅に減る
        island_labels = _RunAHC(segment_embeddings)
        unique_islands = np.unique(island_labels)

        # ***** Step 4: 島ごとに代表ベクトルを作り、最も近い話者アンカーへ割り当てる *****
        assigned_count = 0
        rejected_count = 0
        for island_label in unique_islands:
            member_indices = np.where(island_labels == island_label)[0]

            # 島代表 = 島内 embeddings の平均 → L2 normalize
            ## 設計意図: 平均にすると外れ値の影響が薄まり、anchor との cosine 比較が安定する
            island_centroid = _L2Normalize(np.mean(segment_embeddings[member_indices], axis=0))

            best_speaker_id: str | None = None
            best_cosine = -1.0
            for speaker_id, anchors in anchors_by_speaker.items():
                # 各話者の全アンカーに対する max cosine で、演技幅を保つ
                speaker_cosine = max(float(np.dot(island_centroid, anchor)) for anchor in anchors)
                if speaker_cosine > best_cosine:
                    best_speaker_id = speaker_id
                    best_cosine = speaker_cosine

            # 閾値未満の島は「未確定」として割り当てしない (人間が後で手動で拾える)
            ## 設計意図: 半教師あり用途では「誤った一括適用 > 未提案」のコストが高い
            if best_speaker_id is None or best_cosine < CLUSTER_ASSIGN_MIN_COSINE:
                rejected_count += len(member_indices)
                continue

            for member_index in member_indices:
                seg = valid_segments[int(member_index)]
                regions_by_speaker[best_speaker_id].append(
                    RegionPayload(
                        speaker_id=best_speaker_id,
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                    )
                )
                assigned_count += 1

        logging.info(
            f'Cluster completed. speakers: {len(regions_by_speaker)}, '
            f'islands: {len(unique_islands)}, '
            f'assigned_segments: {assigned_count}, rejected_segments: {rejected_count}'
        )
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
