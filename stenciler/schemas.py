from typing import Annotated

from pydantic import BaseModel, Field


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


class ClusterResponse(BaseModel):
    """
    話者ごとに自動提案された選択範囲。
    """

    regions_by_speaker: Annotated[
        dict[str, list[RegionPayload]],
        Field(description='話者 ID ごとの自動提案区間'),
    ]
