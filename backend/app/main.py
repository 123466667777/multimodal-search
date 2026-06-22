"""MultiModal Search —— 应用主入口"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from app.core.config import settings
from app.core.es import close_es_client
from app.api import search, image, index


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info(f"🚀 {settings.APP_NAME} v{settings.APP_VERSION} 启动")
    logger.info(f"   ES: {settings.ES_HOST}")
    logger.info(f"   CLIP: {settings.CLIP_MODEL_NAME} ({settings.CLIP_PRETRAINED})")
    logger.info(f"   索引: {settings.ES_INDEX_NAME}")

    # 确保索引存在
    try:
        from app.services.indexer import indexer
        await indexer.create_index()
    except Exception as e:
        logger.warning(f"索引初始化失败（可能在 Docker Compose 中稍后重试）: {e}")

    yield

    await close_es_client()
    logger.info(f"👋 {settings.APP_NAME} 关闭")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="多模态智能搜索系统 — 支持文本、图像混合检索",
    docs_url="/docs",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search.router)
app.include_router(image.router)
app.include_router(index.router)


@app.get("/health")
async def health():
    return {"status": "healthy", "app": settings.APP_NAME, "version": settings.APP_VERSION}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=True)
