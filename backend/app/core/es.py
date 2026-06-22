"""Elasticsearch 客户端管理"""
from elasticsearch import AsyncElasticsearch
from app.core.config import settings
from loguru import logger

_es_client: AsyncElasticsearch | None = None


async def get_es_client() -> AsyncElasticsearch:
    """获取 ES 异步客户端（单例）"""
    global _es_client
    if _es_client is None:
        kwargs = {"hosts": [settings.ES_HOST]}
        if settings.ES_USERNAME and settings.ES_PASSWORD:
            kwargs["basic_auth"] = (settings.ES_USERNAME, settings.ES_PASSWORD)

        _es_client = AsyncElasticsearch(**kwargs, request_timeout=30)

        # 健康检查
        if not await _es_client.ping():
            logger.error("Elasticsearch 连接失败！")
        else:
            info = await _es_client.info()
            logger.info(f"Elasticsearch 连接成功: v{info['version']['number']}")

    return _es_client


async def close_es_client() -> None:
    """关闭 ES 连接"""
    global _es_client
    if _es_client:
        await _es_client.close()
        _es_client = None
        logger.info("Elasticsearch 连接已关闭")


# ── 索引 Mapping ──
MULTIMODAL_INDEX_MAPPING = {
    "settings": {
        "number_of_shards": 2,
        "number_of_replicas": 1,
        "analysis": {
            "analyzer": {
                "zh_analyzer": {
                    "type": "standard",
                }
            }
        }
    },
    "mappings": {
        "properties": {
            "id": {"type": "keyword"},
            "title": {
                "type": "text",
                "analyzer": "standard",
                "fields": {"keyword": {"type": "keyword"}}
            },
            "content": {
                "type": "text",
                "analyzer": "standard",
            },
            "summary": {"type": "text"},
            "category": {"type": "keyword"},
            "tags": {"type": "keyword"},
            "url": {"type": "keyword", "index": False},

            # 文本向量 (CLIP Text Encoder)
            "text_embedding": {
                "type": "dense_vector",
                "dims": settings.EMBEDDING_DIM,
                "index": True,
                "similarity": "cosine",
                "index_options": {
                    "type": "hnsw",
                    "m": 16,
                    "ef_construction": 200,
                }
            },

            # 图片向量 (CLIP Image Encoder)
            "image_embedding": {
                "type": "dense_vector",
                "dims": settings.EMBEDDING_DIM,
                "index": True,
                "similarity": "cosine",
                "index_options": {
                    "type": "hnsw",
                    "m": 16,
                    "ef_construction": 200,
                }
            },

            # 稀疏向量 (ELSER - 可选)
            "sparse_embedding": {
                "type": "sparse_vector",
            },

            # 多模态融合向量
            "fusion_embedding": {
                "type": "dense_vector",
                "dims": settings.EMBEDDING_DIM,
                "index": True,
                "similarity": "cosine",
            },

            # 元数据
            "has_image": {"type": "boolean"},
            "image_url": {"type": "keyword", "index": False},
            "image_path": {"type": "keyword", "index": False},
            "created_at": {"type": "date"},
            "updated_at": {"type": "date"},
            "source": {"type": "keyword"},
            "metadata": {"type": "object", "enabled": False},
        }
    }
}
