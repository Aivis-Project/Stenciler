from typing import Annotated, Literal

from pydantic import BaseModel, Field


# 自動検出の提案が持つ確信度 (話者割当のスコア margin から決まる 3 段階)
## high: 通常の島単位割当、または分割照合で優勢話者が明確だった断片
## mid: 分割照合で境界を引いたが、スコアがやや拮抗していた断片 (要確認)
## low: 分割照合でも優勢話者が拮抗したまま (同時発話の可能性がある断片)
RegionTrust = Literal['high', 'mid', 'low']


class VADSegment(BaseModel):
    """
    FireRedVAD で検出した発話区間。
    """

    start_sec: Annotated[float, Field(ge=0.0, description='開始時刻')]
    end_sec: Annotated[float, Field(ge=0.0, description='終了時刻')]
    confidence: Annotated[float, Field(ge=0.0, le=1.0, description='信頼度')]


class RegionPayload(BaseModel):
    """
    話者に紐づく選択範囲。
    """

    speaker_id: Annotated[str, Field(min_length=1, description='話者 ID')]
    start_sec: Annotated[float, Field(ge=0.0, description='開始時刻')]
    end_sec: Annotated[float, Field(ge=0.0, description='終了時刻')]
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
