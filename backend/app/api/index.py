"""索引管理 API"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from app.services.indexer import indexer

router = APIRouter(prefix="/api/v1/index", tags=["索引管理"])


class IndexDocumentRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)
    image_url: str | None = None
    category: str = Field(default="general")
    tags: list[str] = Field(default_factory=list)
    summary: str = Field(default="")
    source: str = Field(default="api")
    metadata: dict | None = None


class BulkIndexRequest(BaseModel):
    documents: list[IndexDocumentRequest]
    batch_size: int = Field(default=50, ge=1, le=200)


@router.post("/document")
async def index_document(request: IndexDocumentRequest):
    """索引单个文档"""
    try:
        doc_id = await indexer.index_document(
            title=request.title,
            content=request.content,
            image_url=request.image_url,
            category=request.category,
            tags=request.tags,
            summary=request.summary,
            source=request.source,
            metadata=request.metadata,
        )
        return {"success": True, "doc_id": doc_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"索引失败: {str(e)}")


@router.post("/bulk")
async def bulk_index(request: BulkIndexRequest):
    """批量索引文档"""
    try:
        docs = [doc.model_dump() for doc in request.documents]
        count = await indexer.bulk_index(docs, batch_size=request.batch_size)
        return {"success": True, "indexed_count": count, "total": len(docs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"批量索引失败: {str(e)}")


@router.delete("/document/{doc_id}")
async def delete_document(doc_id: str):
    """删除文档"""
    success = await indexer.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="文档不存在或删除失败")
    return {"success": True, "doc_id": doc_id}


@router.get("/document/{doc_id}")
async def get_document(doc_id: str):
    """获取文档详情"""
    doc = await indexer.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    return doc


@router.post("/create")
async def create_index():
    """创建 ES 索引"""
    created = await indexer.create_index()
    return {"success": True, "created": created, "message": "索引已创建" if created else "索引已存在"}


@router.delete("/drop")
async def drop_index():
    """删除 ES 索引（危险操作）"""
    deleted = await indexer.delete_index()
    return {"success": True, "deleted": deleted}
