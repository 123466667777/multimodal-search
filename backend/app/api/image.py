"""图像搜索 API —— 以图搜图、图文互搜"""
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import tempfile
import os
from PIL import Image
from loguru import logger
from app.services.embedding import get_embedder
from app.services.indexer import indexer

router = APIRouter(prefix="/api/v1/search", tags=["图像搜索"])


class ImageSearchResponse(BaseModel):
    results: list[dict]
    total: int
    took_ms: float
    query_type: str  # image / multimodal


@router.post("/image", response_model=ImageSearchResponse)
async def image_search(
    image: UploadFile = File(..., description="查询图片"),
    top_k: int = Form(default=10, ge=1, le=50),
    modality: str = Form(default="image", description="image / text / all"),
):
    """以图搜图

    上传一张图片，搜索视觉上相似的图片和相关文本描述。

    - **image**: 查询图片文件
    - **top_k**: 返回结果数
    - **modality**: 搜索模态 (image=只搜图片, text=搜文本描述, all=全部)
    """
    import time
    start = time.time()

    # 保存上传的图片
    try:
        content = await image.read()
        img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"无法解析图片: {str(e)}")

    # 生成图像向量
    embedder = get_embedder()
    query_vec = embedder.encode_image(img)[0].tolist()

    # 搜索（使用向量搜索）
    from app.core.es import get_es_client
    from app.core.config import settings

    es = await get_es_client()

    search_field = {
        "image": "image_embedding",
        "text": "text_embedding",
        "all": "fusion_embedding",
    }.get(modality, "image_embedding")

    body = {
        "knn": {
            "field": search_field,
            "query_vector": query_vec,
            "k": top_k,
            "num_candidates": top_k * 5,
        },
        "size": top_k,
    }

    resp = await es.search(index=settings.ES_INDEX_NAME, body=body)

    results = []
    for hit in resp["hits"]["hits"]:
        src = hit["_source"]
        results.append({
            "id": hit["_id"],
            "score": hit["_score"],
            "title": src.get("title", ""),
            "content": src.get("content", "")[:300],
            "image_url": src.get("image_url"),
            "has_image": src.get("has_image", False),
            "category": src.get("category", ""),
        })

    took_ms = (time.time() - start) * 1000

    return ImageSearchResponse(
        results=results,
        total=len(results),
        took_ms=round(took_ms, 1),
        query_type=modality,
    )


class MultimodalSearchRequest(BaseModel):
    text_query: str | None = Field(default=None, description="文本查询")
    image_url: str | None = Field(default=None, description="图片 URL 或 base64")
    text_weight: float = Field(default=0.6, ge=0, le=1)
    image_weight: float = Field(default=0.4, ge=0, le=1)
    top_k: int = Field(default=10, ge=1, le=50)


@router.post("/multimodal", response_model=ImageSearchResponse)
async def multimodal_search(request: MultimodalSearchRequest):
    """多模态混合搜索

    同时使用文本和图像进行查询，按权重融合搜索。
    """
    import time
    start = time.time()

    query_vec = None
    embedder = get_embedder()

    # 处理图片
    if request.image_url:
        try:
            if request.image_url.startswith("http"):
                import requests
                resp = requests.get(request.image_url, timeout=10)
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            else:
                img = embedder._decode_base64(request.image_url)
            query_vec = embedder.encode_image(img)[0]
        except Exception as e:
            logger.warning(f"图片处理失败: {e}")

    # 处理文本
    text_vec = None
    if request.text_query:
        text_vec = embedder.encode_text(request.text_query)[0]

    # 融合
    import numpy as np
    if query_vec is not None and text_vec is not None:
        fusion_vec = text_vec * request.text_weight + query_vec * request.image_weight
        fusion_vec = fusion_vec / np.linalg.norm(fusion_vec)
    elif text_vec is not None:
        fusion_vec = text_vec
    elif query_vec is not None:
        fusion_vec = query_vec
    else:
        raise HTTPException(status_code=400, detail="请提供文本查询或图片查询")

    # 搜索
    from app.core.es import get_es_client
    from app.core.config import settings

    es = await get_es_client()
    body = {
        "knn": {
            "field": "fusion_embedding",
            "query_vector": fusion_vec.tolist(),
            "k": request.top_k,
            "num_candidates": request.top_k * 5,
        },
        "size": request.top_k,
    }

    resp = await es.search(index=settings.ES_INDEX_NAME, body=body)

    results = []
    for hit in resp["hits"]["hits"]:
        src = hit["_source"]
        results.append({
            "id": hit["_id"],
            "score": hit["_score"],
            "title": src.get("title", ""),
            "content": src.get("content", "")[:300],
            "image_url": src.get("image_url"),
            "has_image": src.get("has_image", False),
            "category": src.get("category", ""),
        })

    took_ms = (time.time() - start) * 1000

    return ImageSearchResponse(
        results=results,
        total=len(results),
        took_ms=round(took_ms, 1),
        query_type="multimodal",
    )


# 需要import io（在函数内部已使用，添加顶部import）
import io
