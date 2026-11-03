from typing import Annotated, Literal

from pydantic import BaseModel, Field


# 自動検出の提案が持つ確信度 (話者割当のスコア margin から決まる 3 段階)
## high: 通常の話者クラスタ単位の割当、または分割照合で優勢話者が明確だった断片
## mid: 分割照合で境界を引いたが、スコアがやや拮抗していた断片 (要確認)
## low: アンカーのどの話者にも似ていない声の塊に入った区間 (別の人の声かもしれないので、人が聞いて確かめる)
RegionTrust = Literal['high', 'mid', 'low']

# 話者トラックの種別
## normal: 特定の人物に帰属する通常の話者
## other: 「その他」トラック。ガヤや単独で話すモブなど、個別の話者に分けない複数の声をまとめてマスクする区分で、1人の声の手本 (アンカー) にはしない
SpeakerKind = Literal['normal', 'other']

# 発話検出器が識別する音響イベントの種別
## speech: 発話 / singing: 歌唱 / music: 音楽 (BGM や伴奏)
## 発話以外のイベントは、リージョンの結合やゲインの区切りを分ける根拠として使う
AudioEventType = Literal['speech', 'singing', 'music']


class AudioEventSegment(BaseModel):
    """
    発話検出器が検出した音響イベント区間。
    """

    event: Annotated[AudioEventType, Field(description='音響イベントの種別 (speech / singing / music)')]
    start_sec: Annotated[float, Field(ge=0.0, allow_inf_nan=False, description='開始時刻')]
    end_sec: Annotated[float, Field(ge=0.0, allow_inf_nan=False, description='終了時刻')]
    confidence: Annotated[float, Field(ge=0.0, le=1.0, description='信頼度')]


class RegionPayload(BaseModel):
    """
    話者に紐づく選択範囲。
    """

    speaker_id: Annotated[str, Field(min_length=1, description='話者 ID')]
    start_sec: Annotated[float, Field(ge=0.0, allow_inf_nan=False, description='開始時刻')]
    end_sec: Annotated[float, Field(ge=0.0, allow_inf_nan=False, description='終了時刻')]
    # 選択範囲が属する話者トラックの種別。アンカーとして送信する既存選択範囲で使い、other の範囲は話者の手本にせず、その範囲の発話を提案しない
    ## 種別を送らない以前のクライアントからの要求は、すべて通常の話者として扱う
    speaker_kind: Annotated[SpeakerKind, Field(description='話者トラックの種別 (normal / other)')] = 'normal'
    # アンカーとして送信する既存選択範囲では未使用 (値を送らなくても既定で 'high' になる)。
    # 自動検出のレスポンスでのみ意味を持ち、分割照合を経ていない通常提案は 'high' 扱いにする
    ## pyright は Annotated 内の Field(default=...) からは既定値を拾えないため、
    ## 既定値そのものは Annotated の外側に置く (Field 自体はメタデータ記述のためだけに使う)
    trust: Annotated[RegionTrust, Field(description='話者割当の確信度 (high / mid / low)')] = 'high'


class ClusterResponse(BaseModel):
    """
    話者ごとに自動提案された選択範囲。
    """

    regions_by_speaker: Annotated[
        dict[str, list[RegionPayload]],
        Field(description='話者 ID ごとの自動提案区間'),
    ]
    # 提案しなかった発話区間 (断片を含む) の理由ごとの件数
    ## low_margin: 票が拮抗した / below_floor: どの話者のアンカーにも似ていない / competitor: 未登録の話者の塊に入った / no_anchor: 投票の相手がいなかった
    ## low_margin と below_floor は、要確認として提案する設定を無効にしたときだけ数える (票が拮抗して最も票を集めたのが競合種の区間は competitor として数える)
    unassigned_counts: Annotated[
        dict[str, int],
        Field(description='提案しなかった区間の理由ごとの件数 (low_margin / below_floor / competitor / no_anchor)'),
    ] = {}
    # 提案したが確信度を low に下げて要確認にした発話区間 (断片を含む) の理由ごとの件数
    ## unknown_voice: アンカーのどの話者にも似ていない声の塊に入った (後から現れたモブや未登録の話者の可能性がある)
    ## uncertain_speaker: 票が拮抗したか類似度が下限に届かず、前後の文脈でも話者を決めきれなかった (最も票を集めた話者へ確信度 low で提案した)
    ## continuity: 票では決めきれなかったが、両隣が同じ話者の発話に挟まれていたので、その話者の文の一部として確信度 mid で提案した
    review_counts: Annotated[
        dict[str, int],
        Field(
            description='提案したが要確認にした区間の理由ごとの件数 (unknown_voice / uncertain_speaker / continuity)'
        ),
    ] = {}
