"""搜索 API"""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from app.services.search import search_service

router = APIRouter(prefix="/api/v1/search", tags=["搜索"])


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="搜索查询")
    top_k: int = Field(default=10, ge=1, le=100, description="返回结果数")
    search_type: str = Field(default="hybrid", description="hybrid / semantic / keyword")
    filters: dict | None = Field(default=None, description="过滤条件")
    rerank: bool = Field(default=True, description="是否重排序")


class SearchResponse(BaseModel):
    results: list[dict]
    total: int
    took_ms: float
    search_type: str


@router.post("/text", response_model=SearchResponse)
async def text_search(request: SearchRequest):
    """文本搜索

    支持三种模式：
    - **hybrid**: BM25 + 语义向量 + RRF融合（推荐）
    - **semantic**: 纯语义向量搜索
    - **keyword**: 纯BM25关键词搜索
    """
    try:
        return await search_service.search(
            query=request.query,
            top_k=request.top_k,
            search_type=request.search_type,
            filters=request.filters,
            rerank=request.rerank,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"搜索失败: {str(e)}")


@router.get("/quick")
async def quick_search(
    q: str = Query(..., min_length=1, description="搜索关键词"),
    top_k: int = Query(default=10, ge=1, le=50),
    search_type: str = Query(default="hybrid"),
):
    """快速搜索（GET 请求，便于浏览器调用）"""
    return await search_service.search(
        query=q,
        top_k=top_k,
        search_type=search_type,
        rerank=True,
    )
