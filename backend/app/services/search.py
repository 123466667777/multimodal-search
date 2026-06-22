"""混合搜索服务 —— BM25 + 语义向量 + RRF 融合

核心搜索策略：
1. BM25 关键词搜索（精确匹配）
2. Dense Vector kNN 语义搜索（语义理解）
3. (可选) ELSER 稀疏向量搜索
4. RRF (Reciprocal Rank Fusion) 融合排序
"""
from __future__ import annotations
import time
from typing import Optional
import numpy as np
from elasticsearch import AsyncElasticsearch
from loguru import logger
from app.core.config import settings
from app.core.es import get_es_client
from app.services.embedding import get_embedder


class HybridSearchService:
    """混合搜索引擎"""

    def __init__(self) -> None:
        self.embedder = get_embedder()

    async def search(
        self,
        query: str,
        top_k: int = 10,
        search_type: str = "hybrid",  # hybrid / semantic / keyword
        filters: Optional[dict] = None,
        rerank: bool = True,
    ) -> dict:
        """执行混合搜索

        Args:
            query: 搜索查询
            top_k: 返回结果数
            search_type: 搜索类型
            filters: 过滤条件 (如 {"category": "tech", "tags": ["python"]})
            rerank: 是否执行重排序

        Returns:
            {"results": [...], "total": int, "took_ms": float, "search_type": str}
        """
        es = await get_es_client()
        start = time.time()

        if search_type == "keyword":
            results = await self._bm25_search(es, query, top_k * 2, filters)
        elif search_type == "semantic":
            results = await self._vector_search(es, query, top_k * 2, filters)
        else:  # hybrid
            results = await self._hybrid_search(es, query, top_k * 2, filters)

        # 重排序
        if rerank and len(results) > top_k:
            results = await self._rerank_results(query, results, top_k)

        # 截断到 top_k
        results = results[:top_k]

        took_ms = (time.time() - start) * 1000

        logger.info(f"搜索 '{query[:50]}...' → {len(results)} 结果, 耗时: {took_ms:.0f}ms")

        return {
            "results": results,
            "total": len(results),
            "took_ms": round(took_ms, 1),
            "search_type": search_type,
        }

    async def _bm25_search(
        self,
        es: AsyncElasticsearch,
        query: str,
        size: int,
        filters: Optional[dict],
    ) -> list[dict]:
        """BM25 关键词搜索"""
        must_clauses = [{"multi_match": {"query": query, "fields": ["title^3", "content^2", "summary"], "type": "best_fields"}}]
        must_clauses += self._build_filters(filters)

        body = {"query": {"bool": {"must": must_clauses}}, "size": size}

        resp = await es.search(index=settings.ES_INDEX_NAME, body=body)
        return [self._format_hit(hit) for hit in resp["hits"]["hits"]]

    async def _vector_search(
        self,
        es: AsyncElasticsearch,
        query: str,
        size: int,
        filters: Optional[dict],
    ) -> list[dict]:
        """语义向量搜索 (kNN)"""
        query_vec = self.embedder.encode_text(query)[0].tolist()

        body = {
            "knn": {
                "field": "text_embedding",
                "query_vector": query_vec,
                "k": size,
                "num_candidates": size * 5,
                "filter": self._build_filter_clause(filters) if filters else None,
            },
            "size": size,
        }

        resp = await es.search(index=settings.ES_INDEX_NAME, body=body)
        return [self._format_hit(hit) for hit in resp["hits"]["hits"]]

    async def _hybrid_search(
        self,
        es: AsyncElasticsearch,
        query: str,
        size: int,
        filters: Optional[dict],
    ) -> list[dict]:
        """混合搜索 (BM25 + Vector + RRF)

        使用 RRF 算法融合 BM25 和向量搜索的排序结果。
        """
        query_vec = self.embedder.encode_text(query)[0].tolist()

        # 构建混合查询
        body = {
            "size": size,
            "query": {
                "bool": {
                    "should": [
                        # BM25 部分
                        {"multi_match": {"query": query, "fields": ["title^3", "content^2", "summary"], "type": "best_fields", "boost": settings.SEARCH_BM25_WEIGHT}},
                    ],
                    "filter": self._build_filters(filters) if filters else [],
                }
            },
            "knn": {
                "field": "text_embedding",
                "query_vector": query_vec,
                "k": size,
                "num_candidates": size * 5,
                "boost": settings.SEARCH_VECTOR_WEIGHT,
            },
            # RRF 融合（Elasticsearch 8.9+ 原生支持）
            "rank": {
                "rrf": {
                    "window_size": size * 3,
                    "rank_constant": settings.RRF_RANK_CONSTANT,
                }
            },
        }

        # 如果 filter 为空，移除 filter 字段
        if not filters:
            body["query"]["bool"].pop("filter", None)
            if not body["query"]["bool"]["should"]:
                body["query"] = {"match_all": {}}

        try:
            resp = await es.search(index=settings.ES_INDEX_NAME, body=body)
        except Exception as e:
            logger.warning(f"RRF 搜索失败，降级为单路搜索: {e}")
            # 降级：直接使用向量搜索
            return await self._vector_search(es, query, size, filters)

        return [self._format_hit(hit) for hit in resp["hits"]["hits"]]

    async def _rerank_results(
        self,
        query: str,
        results: list[dict],
        top_k: int,
    ) -> list[dict]:
        """Cross-encoder 重排序

        对召回的候选结果进行精确语义重排，提升 Top-K 准确率。
        使用 BGE-Reranker 或 SentenceTransformer Cross-encoder。
        """
        if not results:
            return results

        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder("BAAI/bge-reranker-base", device=self.embedder.device)
            pairs = [[query, r.get("content", "")[:500]] for r in results]

            scores = model.predict(pairs, show_progress_bar=False)

            # 按分数重新排序
            for i, r in enumerate(results):
                r["_rerank_score"] = float(scores[i])

            results.sort(key=lambda x: x.get("_rerank_score", 0), reverse=True)

            logger.debug(f"Rerank: {len(results)} → top_{top_k}")
        except Exception as e:
            logger.warning(f"重排序失败，使用原始排序: {e}")

        return results

    @staticmethod
    def _format_hit(hit: dict) -> dict:
        """格式化 ES 搜索结果"""
        source = hit["_source"]
        return {
            "id": hit["_id"],
            "score": hit["_score"],
            "title": source.get("title", ""),
            "content": source.get("content", "")[:300],
            "summary": source.get("summary", ""),
            "category": source.get("category", ""),
            "tags": source.get("tags", []),
            "url": source.get("url", ""),
            "image_url": source.get("image_url"),
            "has_image": source.get("has_image", False),
            "created_at": source.get("created_at"),
            "source": source.get("source", ""),
        }

    @staticmethod
    def _build_filters(filters: Optional[dict]) -> list[dict]:
        """构建 ES 过滤条件"""
        if not filters:
            return []
        clauses = []
        for field, value in filters.items():
            if isinstance(value, list):
                clauses.append({"terms": {field: value}})
            else:
                clauses.append({"term": {field: value}})
        return clauses

    @staticmethod
    def _build_filter_clause(filters: Optional[dict]) -> dict | None:
        """构建 kNN 过滤条件"""
        if not filters:
            return None
        clauses = HybridSearchService._build_filters(filters)
        if len(clauses) == 1:
            return clauses[0]
        return {"bool": {"must": clauses}}


# ── 全局单例 ──
search_service = HybridSearchService()
