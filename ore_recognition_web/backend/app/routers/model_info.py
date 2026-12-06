"""可选模型列表（前端选择栏 + 一句话说明）。"""
from fastapi import APIRouter

from ..services.model_service import model_service

router = APIRouter(prefix="/api", tags=["模型"])


@router.get("/models")
def list_models():
    return model_service.list_models()
