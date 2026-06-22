"""核心配置"""
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    APP_NAME: str = "MultiModal Search"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Elasticsearch
    ES_HOST: str = "http://localhost:9200"
    ES_INDEX_NAME: str = "multimodal_docs"
    ES_USERNAME: str | None = None
    ES_PASSWORD: str | None = None

    # CLIP 模型
    CLIP_MODEL_NAME: str = "ViT-B-32"
    CLIP_PRETRAINED: str = "openai"  # openai / laion2b_s34b_b79k
    EMBEDDING_DIM: int = 512  # CLIP ViT-B-32 输出维度

    # 搜索配置
    SEARCH_BM25_WEIGHT: float = 0.3
    SEARCH_VECTOR_WEIGHT: float = 0.5
    SEARCH_SPARSE_WEIGHT: float = 0.2
    RRF_RANK_CONSTANT: int = 60
    RERANK_TOP_K: int = 20
    DEFAULT_TOP_K: int = 10

    # 图片
    MAX_IMAGE_SIZE_MB: int = 10
    IMAGE_CACHE_DIR: str = "./image_cache"

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
