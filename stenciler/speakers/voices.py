from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from numpy.typing import NDArray
from transformers import Nemotron3DiarizationForAudioFrameClassification, Nemotron3DiarizationProcessor

from stenciler import logging
from stenciler.speakers.assignment import CLUSTERING_SAMPLE_RATE_HZ


type SpeakerActivityProvider = Callable[
    [NDArray[np.float32], list[float]], tuple[NDArray[np.float32], NDArray[np.int32]]
]

# 同じ声の発話を塊にまとめる話者ダイアライゼーションモデル (Hugging Face のリポジトリ ID)
# 10ms ごとに最大 8 人ぶんの話者確率を出す。話者の名前は分からないが、話者埋め込みを区間ごとに比べるより同じ声のまとまりを安定して捉える
DIARIZATION_MODEL_ID = 'nvidia/Nemotron-3-Diarization'
# モデルの出力のフレーム間隔 (秒)
DIARIZATION_FRAME_SECONDS = 0.01
# 推論を独立に行う窓の長さ (秒)
# モデルは話者を現れた順に最大 8 人までしか記憶しないので、モブが次々に入れ替わる長尺を 1 回で流すと別人が同じ塊に押し込まれる
# 窓で区切れば窓の中の話者数は上限に収まり、窓をまたいだ同定は話者埋め込みとアンカーの照合に任せられる
# 実際の区切りはこの長さごとの目標位置に最も近い発話区間の間の無音に置き、発話区間が 2 つの窓にまたがらないようにする
DIARIZATION_WINDOW_SECONDS = 600.0
# 区間内で最も強い話者の確率の平均がこれ未満なら、モデルがその区間を発話と見ていないので、どの塊にも入れない
VOICE_MIN_ACTIVITY = 0.3
# 塊の平均埋め込みと、手動アンカーの話者ごとの上位 3 件との cosine の平均の最大値がこれ未満なら、アンカーのどの話者でもない声とみなす
# 1 区間の埋め込みは雑音が大きく主要話者とモブの類似度が重なるが、塊で平均すると分かれる
# 値は話者分けで純度を優先するときの類似度下限と同じにし、区間の割当と塊の判定で「似ている」の基準を揃える
UNKNOWN_VOICE_SIMILARITY_FLOOR = 0.4
# 塊とアンカーを照合するときに、話者ごとに平均を取るアンカーの上位件数 (区間の割当で類似度下限に使う値と同じ)
UNKNOWN_VOICE_TOP_ANCHORS = 3


@dataclass(frozen=True)
class UnknownVoiceMap:
    """
    未知の声の判定結果。任意の時刻範囲 (発話区間や、谷で分割した断片) について、未知の声の塊に入るかを答える。
    """

    # フレーム数 × 話者チャンネル数の話者確率。判定を省いたとき (照合の相手がいない、または類似度の下限が 0 以下) は 0 × 0
    activity: NDArray[np.float32]
    # フレームごとの推論窓の番号。チャンネルの番号は窓ごとに別の声を指す
    window_indices: NDArray[np.int32]
    # アンカーのどの話者にも似ていないと判定した塊 (窓の番号、チャンネル番号)
    unknown_clusters: frozenset[tuple[int, int]]
    # 発話区間を 1 件以上含む塊 (窓の番号、チャンネル番号)。ここに無い塊は、区間の途中で交代した声のように発話区間を持たない
    clustered_keys: frozenset[tuple[int, int]]
    # 塊を未知の声とみなす類似度の下限。発話区間を持たない塊を、その範囲自身の類似度で判定するときにも使う
    similarity_floor: float

    def is_unknown(self, start_sec: float, end_sec: float, own_similarity: float | None = None) -> bool:
        """
        時刻範囲が、未知の声の塊に入るかを返す。

        Args:
            start_sec (float): 開始秒
            end_sec (float): 終了秒
            own_similarity (float | None): この範囲自身の、割当先アンカーとの類似度 (谷で分割した断片で使う)。
                範囲の声の塊が発話区間を 1 件も持たないときは、この範囲だけの塊とみなしてこの値で判定する

        Returns:
            bool: 範囲の中で最も強い話者チャンネルが未知の声の塊なら True。モデルが発話と見ていない範囲は False
        """

        key = UnknownVoiceDetection.voice_cluster_of(self.activity, self.window_indices, start_sec, end_sec)
        if key is None:
            return False
        if key in self.unknown_clusters:
            return True
        # 区間の途中で交代した声が、その窓で他に発話区間を持たないときは、この範囲 1 件だけの塊として照合する
        if key not in self.clustered_keys and own_similarity is not None:
            return own_similarity < self.similarity_floor
        return False


class UnknownVoiceDetection:
    """
    手動アンカーのどの話者でもない声 (後から現れるモブや未登録の話者) の発話区間を見つける。

    話者ダイアライゼーションモデルで同じ声の区間を塊にまとめ、塊ごとに平均した話者埋め込みをアンカーと照合する。
    区間ごとの照合では既知の話者へ押し込まれるモブの発話も、塊の単位ならどのアンカーにも似ていないことが分かる。
    """

    @staticmethod
    def detect_unknown_voices(
        decision_audio: NDArray[np.float32],
        ranges: list[tuple[float, float]],
        range_embeddings: NDArray[np.float32],
        manual_anchors: dict[str, list[NDArray[np.float32]]],
        similarity_floor: float = UNKNOWN_VOICE_SIMILARITY_FLOOR,
        *,
        infer_speaker_activity: SpeakerActivityProvider | None = None,
    ) -> UnknownVoiceMap:
        """
        発話区間を同じ声の塊にまとめ、アンカーのどの話者にも似ていない塊を判定する。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            ranges (list[tuple[float, float]]): 発話区間の開始秒・終了秒
            range_embeddings (NDArray[np.float32]): 発話区間ごとの L2 正規化済みの話者埋め込み (ranges と同じ順)
            manual_anchors (dict[str, list[NDArray[np.float32]]]): 話者 ID ごとの手動アンカーの埋め込み
            similarity_floor (float): 塊の平均埋め込みとアンカーとの類似度がこれ未満なら未知の声とする。0 以下なら判定を省く
            infer_speaker_activity (SpeakerActivityProvider | None): 話者活動を取得する関数 (省略時はダイアライゼーションモデルで推論)

        Returns:
            UnknownVoiceMap: 時刻範囲ごとに未知の声かを答える判定結果
        """

        # 照合の相手がいなければ、どの塊も未知の声になってしまい判定にならない
        # 下限が 0 以下なら、どの話者にも似ていない声も捨てない設定なので、モデルを読み込まずに省く
        if len(ranges) == 0 or similarity_floor <= 0.0 or all(len(vectors) == 0 for vectors in manual_anchors.values()):
            return UnknownVoiceMap(
                activity=np.zeros((0, 0), dtype=np.float32),
                window_indices=np.zeros(0, dtype=np.int32),
                unknown_clusters=frozenset(),
                clustered_keys=frozenset(),
                similarity_floor=similarity_floor,
            )
        window_start_seconds = UnknownVoiceDetection.plan_windows(
            ranges, len(decision_audio) / CLUSTERING_SAMPLE_RATE_HZ
        )
        if infer_speaker_activity is None:
            infer_speaker_activity = UnknownVoiceDetection.infer_speaker_activity
        activity, window_indices = infer_speaker_activity(decision_audio, window_start_seconds)
        cluster_keys = UnknownVoiceDetection.assign_voice_clusters(activity, window_indices, ranges)
        unknown_clusters = UnknownVoiceDetection.find_unknown_clusters(
            cluster_keys, range_embeddings, manual_anchors, similarity_floor
        )
        logging.info(
            f'Unknown voice detection completed. clusters: {len({key for key in cluster_keys if key is not None})}, '
            f'unknown_clusters: {len(unknown_clusters)}, '
            f'unknown_segments: {sum(1 for key in cluster_keys if key is not None and key in unknown_clusters)}'
        )
        return UnknownVoiceMap(
            activity=activity,
            window_indices=window_indices,
            unknown_clusters=frozenset(unknown_clusters),
            clustered_keys=frozenset(key for key in cluster_keys if key is not None),
            similarity_floor=similarity_floor,
        )

    @staticmethod
    def plan_windows(ranges: list[tuple[float, float]], audio_seconds: float) -> list[float]:
        """
        推論窓の開始秒を決める。DIARIZATION_WINDOW_SECONDS ごとの目標位置に最も近い、発話区間の間の無音の中点で区切る。

        Args:
            ranges (list[tuple[float, float]]): 発話区間の開始秒・終了秒
            audio_seconds (float): 音声の長さ (秒)

        Returns:
            list[float]: 窓の開始秒 (先頭は必ず 0)
        """

        # 区切ってよい位置は、隣り合う発話区間の間の無音の中点だけにする (発話区間の途中で窓を切ると、1 つの区間の前後半が別の声として扱われる)
        # 区間どうしが重なっていても無音の中点が発話の中に入らないよう、それまでの区間の終わりの最大値と次の区間の始まりの間を無音とみなす
        cut_candidates: list[float] = []
        covered_until = -1.0
        for start_sec, end_sec in sorted(ranges):
            if covered_until >= 0.0 and start_sec > covered_until:
                cut_candidates.append((covered_until + start_sec) / 2)
            covered_until = max(covered_until, end_sec)
        window_starts = [0.0]
        target_sec = DIARIZATION_WINDOW_SECONDS
        while target_sec < audio_seconds:
            later_candidates = [candidate for candidate in cut_candidates if candidate > window_starts[-1]]
            # この先に無音が無ければ、残りは今の窓に含める (発話の途中で窓を切ると、前後半が別の声として扱われる)
            if len(later_candidates) == 0:
                break
            cut_sec = min(later_candidates, key=lambda candidate: abs(candidate - target_sec))
            window_starts.append(cut_sec)
            target_sec = cut_sec + DIARIZATION_WINDOW_SECONDS
        return window_starts

    @staticmethod
    def infer_speaker_activity(
        decision_audio: NDArray[np.float32],
        window_start_seconds: list[float],
    ) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
        """
        音声を窓に区切り、窓ごとに独立して 10ms ごとの話者確率を推論する。

        Args:
            decision_audio (NDArray[np.float32]): 16kHz mono 音声
            window_start_seconds (list[float]): 窓の開始秒 (昇順、先頭は 0)。窓は次の窓の開始 (最後の窓は音声の末尾) まで

        Returns:
            tuple[NDArray[np.float32], NDArray[np.int32]]: フレーム数 × 話者チャンネル数の確率と、フレームごとの窓の番号。チャンネルの番号は窓ごとに別の声を指す
        """

        processor, model = UnknownVoiceDetection.create_diarization_model()
        frame_count = int(len(decision_audio) / CLUSTERING_SAMPLE_RATE_HZ / DIARIZATION_FRAME_SECONDS)
        window_frames = [round(start_sec / DIARIZATION_FRAME_SECONDS) for start_sec in window_start_seconds]
        window_outputs: list[tuple[int, int, NDArray[np.float32]]] = []
        for start_frame, end_frame in zip(window_frames, [*window_frames[1:], frame_count], strict=True):
            start_sample = round(start_frame * DIARIZATION_FRAME_SECONDS * CLUSTERING_SAMPLE_RATE_HZ)
            end_sample = round(end_frame * DIARIZATION_FRAME_SECONDS * CLUSTERING_SAMPLE_RATE_HZ)
            window_audio = decision_audio[start_sample:end_sample]
            if len(window_audio) == 0:
                continue
            inputs = processor(window_audio, sampling_rate=CLUSTERING_SAMPLE_RATE_HZ).to(
                model.device, dtype=model.dtype
            )
            with torch.inference_mode():
                probabilities = model(**inputs).logits.sigmoid()[0].float().cpu().numpy().astype(np.float32)
            window_outputs.append((start_frame, end_frame, probabilities))

        # チャンネル数はモデルの出力の形から取る (窓が 1 つも無い空の音声ではチャンネルを持たない)
        channel_count = window_outputs[0][2].shape[1] if len(window_outputs) > 0 else 0
        activity = np.zeros((frame_count, channel_count), dtype=np.float32)
        window_indices = np.zeros(frame_count, dtype=np.int32)
        for window_index, (start_frame, end_frame, probabilities) in enumerate(window_outputs):
            # 窓の出力は音声の長さに対して数フレーム前後するので、その窓の範囲に収まる分だけ書き込む
            written_frames = max(0, min(len(probabilities), end_frame - start_frame))
            activity[start_frame : start_frame + written_frames] = probabilities[:written_frames]
            window_indices[start_frame:end_frame] = window_index
        return activity, window_indices

    @staticmethod
    def assign_voice_clusters(
        activity: NDArray[np.float32],
        window_indices: NDArray[np.int32],
        ranges: list[tuple[float, float]],
    ) -> list[tuple[int, int] | None]:
        """
        発話区間ごとに、区間内で最も強い話者チャンネルを塊として決める。

        Args:
            activity (NDArray[np.float32]): フレーム数 × 話者チャンネル数の確率
            window_indices (NDArray[np.int32]): フレームごとの窓の番号
            ranges (list[tuple[float, float]]): 発話区間の開始秒・終了秒

        Returns:
            list[tuple[int, int] | None]: 区間ごとの塊 (窓の番号、チャンネル番号)。モデルが発話と見ていない区間は None
        """

        return [
            UnknownVoiceDetection.voice_cluster_of(activity, window_indices, start_sec, end_sec)
            for start_sec, end_sec in ranges
        ]

    @staticmethod
    def voice_cluster_of(
        activity: NDArray[np.float32],
        window_indices: NDArray[np.int32],
        start_sec: float,
        end_sec: float,
    ) -> tuple[int, int] | None:
        """
        時刻範囲の中で最も強い話者チャンネルを、その範囲の塊として決める。

        Args:
            activity (NDArray[np.float32]): フレーム数 × 話者チャンネル数の確率
            window_indices (NDArray[np.int32]): フレームごとの窓の番号
            start_sec (float): 開始秒
            end_sec (float): 終了秒

        Returns:
            tuple[int, int] | None: 塊 (窓の番号、チャンネル番号)。モデルが発話と見ていない範囲や、音声の外の範囲は None
        """

        frame_count = len(activity)
        # 推論していない音声や、音声の外の範囲は判定しない (最後のフレームで代わりに判定すると別の声を指してしまう)
        if frame_count == 0 or round(start_sec / DIARIZATION_FRAME_SECONDS) >= frame_count or end_sec <= 0.0:
            return None
        start_frame = max(0, round(start_sec / DIARIZATION_FRAME_SECONDS))
        end_frame = min(frame_count, max(start_frame + 1, round(end_sec / DIARIZATION_FRAME_SECONDS)))
        # 窓ごとの推論は独立で、同じチャンネル番号でも窓が違えば別の声を指すので、窓の境目をまたぐ範囲は開始側の窓のフレームだけで決める
        window_index = int(window_indices[start_frame])
        in_window = window_indices[start_frame:end_frame] == window_index
        mean_activity = activity[start_frame:end_frame][in_window].mean(axis=0)
        if float(mean_activity.max()) < VOICE_MIN_ACTIVITY:
            return None
        return (window_index, int(mean_activity.argmax()))

    @staticmethod
    def find_unknown_clusters(
        cluster_keys: list[tuple[int, int] | None],
        range_embeddings: NDArray[np.float32],
        manual_anchors: dict[str, list[NDArray[np.float32]]],
        similarity_floor: float = UNKNOWN_VOICE_SIMILARITY_FLOOR,
    ) -> set[tuple[int, int]]:
        """
        塊ごとに発話区間の埋め込みを平均し、どのアンカーの話者にも似ていない塊を返す。

        Args:
            cluster_keys (list[tuple[int, int] | None]): 区間ごとの塊 (assign_voice_clusters() の結果)
            range_embeddings (NDArray[np.float32]): 区間ごとの L2 正規化済みの話者埋め込み (cluster_keys と同じ順)
            manual_anchors (dict[str, list[NDArray[np.float32]]]): 話者 ID ごとの手動アンカーの埋め込み
            similarity_floor (float): 塊の平均埋め込みとアンカーとの類似度がこれ未満なら未知の声とする

        Returns:
            set[tuple[int, int]]: 未知の声とみなした塊 (窓の番号、チャンネル番号)
        """

        anchor_matrices = [
            np.stack(vectors, axis=0).astype(np.float32) for vectors in manual_anchors.values() if len(vectors) > 0
        ]
        members_by_cluster: dict[tuple[int, int], list[int]] = {}
        for index, key in enumerate(cluster_keys):
            if key is not None:
                members_by_cluster.setdefault(key, []).append(index)
        unknown_clusters: set[tuple[int, int]] = set()
        for key, members in members_by_cluster.items():
            pooled = range_embeddings[members].mean(axis=0)
            norm = float(np.linalg.norm(pooled))
            # 平均が打ち消し合って向きを持たない塊は、どの話者とも照合できないので未知の声として扱わない
            if norm == 0.0:
                continue
            pooled = pooled / norm
            # 区間の割当の類似度下限と同じく、話者ごとに上位のアンカーとの cosine を平均し、最も近い話者の値で判定する
            best_similarity = max(
                float(np.sort(matrix @ pooled)[::-1][:UNKNOWN_VOICE_TOP_ANCHORS].mean()) for matrix in anchor_matrices
            )
            if best_similarity < similarity_floor:
                unknown_clusters.add(key)
        return unknown_clusters

    @staticmethod
    @lru_cache(maxsize=1)
    def create_diarization_model() -> tuple[
        Nemotron3DiarizationProcessor, Nemotron3DiarizationForAudioFrameClassification
    ]:
        """
        話者ダイアライゼーションモデルと前処理器を初期化する。プロセス内で1回だけ読み込み、以後使い回す。

        Returns:
            tuple[Nemotron3DiarizationProcessor, Nemotron3DiarizationForAudioFrameClassification]: 前処理器と推論モードにしたモデル
        """

        # 重みはユーザー単位の Hugging Face のキャッシュへ落とす。GPU が無い環境でも CPU で動く大きさのモデル
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        processor = Nemotron3DiarizationProcessor.from_pretrained(DIARIZATION_MODEL_ID)
        model = Nemotron3DiarizationForAudioFrameClassification.from_pretrained(DIARIZATION_MODEL_ID)
        # transformers はモデルの to() を functools.wraps で包んでおり、型検査器には self がずれた関数に見えるので、基底クラスの to() を直接呼ぶ
        # transformers 側の上書きは量子化したモデルの型変換を止める確認を足しているだけで、量子化していないこのモデルでは動作が変わらない
        torch.nn.Module.to(model, torch.device(device))
        model.eval()
        logging.info(f'Diarization model loaded. model: {DIARIZATION_MODEL_ID}, device: {device}')
        return processor, model

    @staticmethod
    def release_diarization_model() -> None:
        """
        キャッシュしている話者ダイアライゼーションモデルへの参照を捨て、GPU と CPU のメモリを解放できる状態にする。
        """

        UnknownVoiceDetection.create_diarization_model.cache_clear()
