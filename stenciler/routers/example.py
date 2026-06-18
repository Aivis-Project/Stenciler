# ルーター
from fastapi import APIRouter


router = APIRouter(
    tags=['Example'],
    prefix='/api/example',
)
