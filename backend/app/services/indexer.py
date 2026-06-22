"""索引管理服务 —— 文档索引的创建、更新、删除"""
from __future__ import annotations
from datetime import datetime
from typing import Optional
import uuid
from elasticsearch import AsyncElasticsearch
from loguru import logger
from app.core.config import settings
from app.core.es import get_es_client, MULTIMODAL_INDEX_MAPPING
from app.services.embedding import get_embedder


class DocumentIndexer:
    """文档索引管理器"""

    def __init__(self) -> None:
        self.embedder = get_embedder()

    async def create_index(self) -> bool:
        """创建 ES 索引（如果不存在）"""
        es = await get_es_client()

        exists = await es.indices.exists(index=settings.ES_INDEX_NAME)
        if exists:
            logger.info(f"索引 '{settings.ES_INDEX_NAME}' 已存在")
            return False

        await es.indices.create(
            index=settings.ES_INDEX_NAME,
            body=MULTIMODAL_INDEX_MAPPING,
        )
        logger.info(f"索引 '{settings.ES_INDEX_NAME}' 创建成功")
        return True

    async def delete_index(self) -> bool:
        """删除 ES 索引"""
        es = await get_es_client()
        exists = await es.indices.exists(index=settings.ES_INDEX_NAME)
        if not exists:
            return False

        await es.indices.delete(index=settings.ES_INDEX_NAME)
        logger.info(f"索引 '{settings.ES_INDEX_NAME}' 已删除")
        return True

    async def index_document(
        self,
        title: str,
        content: str,
        image_path: Optional[str] = None,
        image_url: Optional[str] = None,
        category: str = "general",
        tags: list[str] | None = None,
        summary: str = "",
        source: str = "api",
        metadata: dict | None = None,
        doc_id: Optional[str] = None,
    ) -> str:
        """索引单个文档

        Args:
            title: 标题
            content: 内容
            image_path: 图片路径（用于生成图像向量）
            image_url: 图片 URL
            category: 分类
            tags: 标签
            summary: 摘要
            source: 来源
            metadata: 额外元数据
            doc_id: 文档 ID（自动生成）

        Returns:
            文档 ID
        """
        es = await get_es_client()
        doc_id = doc_id or str(uuid.uuid4())

        # 生成向量
        text_embedding = self.embedder.encode_text(content)[0].tolist()

        image_embedding = None
        if image_path:
            try:
                image_embedding = self.embedder.encode_image(image_path)[0].tolist()
            except Exception as e:
                logger.warning(f"图像向量生成失败: {e}")

        # 融合向量
        if image_embedding:
            import numpy as np
            fusion = np.array(text_embedding) * 0.6 + np.array(image_embedding) * 0.4
            norm = np.linalg.norm(fusion)
            fusion_vec = (fusion / norm).tolist() if norm > 0 else text_embedding
        else:
            fusion_vec = text_embedding

        # 构建文档
        doc = {
            "id": doc_id,
            "title": title,
            "content": content,
            "summary": summary or content[:200],
            "category": category,
            "tags": tags or [],
            "url": image_url or "",
            "text_embedding": text_embedding,
            "image_embedding": image_embedding,
            "fusion_embedding": fusion_vec,
            "has_image": image_embedding is not None,
            "image_url": image_url or "",
            "image_path": image_path or "",
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "source": source,
            "metadata": metadata or {},
        }

        await es.index(
            index=settings.ES_INDEX_NAME,
            id=doc_id,
            document=doc,
            refresh=True,
        )

        logger.info(f"文档索引成功: {doc_id} - '{title[:50]}'")
        return doc_id

    async def bulk_index(
        self,
        documents: list[dict],
        batch_size: int = 50,
    ) -> int:
        """批量索引文档

        Args:
            documents: 文档列表 [{"title": ..., "content": ...}, ...]
            batch_size: 批处理大小

        Returns:
            成功索引的文档数
        """
        es = await get_es_client()
        indexed_count = 0

        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            operations = []

            for doc in batch:
                doc_id = doc.get("id", str(uuid.uuid4()))
                title = doc.get("title", "")
                content = doc.get("content", "")

                # 生成向量
                text_emb = self.embedder.encode_text(content)[0].tolist()

                es_doc = {
                    "id": doc_id,
                    "title": title,
                    "content": content,
                    "summary": doc.get("summary", content[:200]),
                    "category": doc.get("category", "general"),
                    "tags": doc.get("tags", []),
                    "text_embedding": text_emb,
                    "fusion_embedding": text_emb,
                    "has_image": False,
                    "created_at": datetime.utcnow().isoformat(),
                    "updated_at": datetime.utcnow().isoformat(),
                    "source": doc.get("source", "bulk"),
                    "metadata": doc.get("metadata", {}),
                }

                operations.extend([
                    {"index": {"_index": settings.ES_INDEX_NAME, "_id": doc_id}},
                    es_doc,
                ])

            if operations:
                resp = await es.bulk(operations=operations, refresh=True)
                indexed_count += sum(1 for item in resp.get("items", []) if item.get("index", {}).get("result") == "created")

        logger.info(f"批量索引完成: {indexed_count}/{len(documents)}")
        return indexed_count

    async def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        es = await get_es_client()
        try:
            await es.delete(index=settings.ES_INDEX_NAME, id=doc_id, refresh=True)
            logger.info(f"文档已删除: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"删除文档失败: {doc_id} - {e}")
            return False

    async def get_document(self, doc_id: str) -> dict | None:
        """获取文档"""
        es = await get_es_client()
        try:
            resp = await es.get(index=settings.ES_INDEX_NAME, id=doc_id)
            return resp["_source"]
        except Exception:
            return None


# ── 全局单例 ──
indexer = DocumentIndexer()
