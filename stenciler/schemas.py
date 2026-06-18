from typing import Annotated

from pydantic import BaseModel, Field


class VADSegment(BaseModel):
    """
    FireRedVAD で検出した発話区間。
    """

    startSec: Annotated[float, Field(ge=0.0, description='開始時刻')]
    endSec: Annotated[float, Field(ge=0.0, description='終了時刻')]
    confidence: Annotated[float, Field(ge=0.0, le=1.0, description='信頼度')]


class RegionPayload(BaseModel):
    """
    話者に紐づく選択範囲。
    """

    speakerId: Annotated[str, Field(min_length=1, description='話者 ID')]
    startSec: Annotated[float, Field(ge=0.0, description='開始時刻')]
    endSec: Annotated[float, Field(ge=0.0, description='終了時刻')]


class ClusterResponse(BaseModel):
    """
    話者ごとに自動提案された選択範囲。
    """

    regionsBySpeaker: Annotated[
        dict[str, list[RegionPayload]],
        Field(description='話者 ID ごとの自動提案区間'),
    ]
