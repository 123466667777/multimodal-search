# 🔍 MultiModal-Search — 多模态智能搜索系统

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com/)
[![CLIP](https://img.shields.io/badge/CLIP-OpenAI-orange.svg)](https://github.com/openai/CLIP)
[![Elasticsearch](https://img.shields.io/badge/Elasticsearch-8.x-005571.svg)](https://www.elastic.co/)
[![Docker](https://img.shields.io/badge/Docker-✓-2496ed.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **对标岗位：BOSS直聘 AI搜索算法工程师 / 多模态AI工程师**
>
> 覆盖技能标签：`多模态` `CLIP` `语义搜索` `Elasticsearch` `向量检索` `混合搜索` `重排序` `FastAPI`

## 📋 项目简介

MultiModal-Search 是一个支持文本、图像混合检索的智能搜索系统。基于 CLIP 多模态模型实现图文跨模态检索，结合 Elasticsearch 的 BM25 关键词搜索与向量语义搜索，通过混合排序策略提供高质量的搜索结果。

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (React + Ant Design)              │
│   🔍 搜索框  │  🖼️ 以图搜图  │  📊 搜索结果  │  ⚙️ 管理  │
└──────────────────────────┬──────────────────────────────────┘
                           │ REST API
┌──────────────────────────▼──────────────────────────────────┐
│                  Backend (FastAPI)                            │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  多模态编码器  │  │  混合搜索     │  │   重排序引擎      │  │
│  │  (CLIP)      │  │  (Hybrid)    │  │  (Cross-encoder) │  │
│  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘  │
│         │                 │                    │            │
│  ┌──────▼─────────────────▼────────────────────▼──────────┐  │
│  │              Elasticsearch 8.x                           │  │
│  │   ┌──────────┐  ┌───────────┐  ┌───────────────────┐   │  │
│  │   │ BM25     │  │  Dense    │  │  Sparse Vector     │   │  │
│  │   │ Keyword  │  │  Vector   │  │  (ELSER)           │   │  │
│  │   └──────────┘  └───────────┘  └───────────────────┘   │  │
│  └─────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

## ✨ 核心功能

| 功能模块 | 描述 | 涉及技术 |
|----------|------|----------|
| **多模态 Embedding** | 文本和图像统一向量化，支持跨模态检索 | CLIP, OpenAI CLIP, Chinese-CLIP |
| **语义搜索** | 基于向量相似度的深度语义匹配 | Elasticsearch kNN, FAISS |
| **关键词搜索** | BM25 全文检索，精确关键词匹配 | Elasticsearch BM25 |
| **混合搜索** | 语义+关键词融合排序（RRF算法） | Reciprocal Rank Fusion |
| **以图搜图** | 上传图片搜索相似图片和描述文本 | CLIP Image Encoder |
| **图文互搜** | 用文本搜索图片，或用图片搜索文本 | CLIP Cross-Modal |
| **重排序** | 对召回结果进行精准语义重排 | Cross-encoder, BGE-Reranker |
| **搜索分析** | 搜索日志、热门查询、效果分析 | Elasticsearch Aggregations |

## 🚀 快速开始

### 环境要求

- Python 3.10+
- Docker & Docker Compose
- Elasticsearch 8.x
- GPU (可选，加速 CLIP 推理)

### Docker 一键部署

```bash
git clone https://github.com/YOUR_USERNAME/multimodal-search.git
cd multimodal-search

# 启动服务（Elasticsearch + Backend + Frontend）
docker-compose up -d

# 索引示例数据
python scripts/index_demo_data.py

# 访问
# 前端: http://localhost:3000
# API文档: http://localhost:8000/docs
# Kibana: http://localhost:5601
```

### 本地开发

```bash
# 后端
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# 前端 (新终端)
cd frontend
npm install && npm run dev

# Elasticsearch
docker run -d --name es8 -p 9200:9200 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  elasticsearch:8.15.0
```

## 📁 项目结构

```
multimodal-search/
├── backend/
│   ├── app/
│   │   ├── api/            # API 路由
│   │   │   ├── search.py   # 搜索接口
│   │   │   ├── index.py    # 索引管理接口
│   │   │   └── image.py    # 图片搜索接口
│   │   ├── core/           # 核心配置
│   │   │   ├── config.py   # 配置管理
│   │   │   └── es.py       # ES 客户端
│   │   ├── models/         # 数据模型
│   │   │   ├── document.py # 文档模型
│   │   │   └── search.py   # 搜索模型
│   │   ├── services/       # 业务逻辑
│   │   │   ├── embedding.py # 多模态Embedding
│   │   │   ├── search.py   # 混合搜索
│   │   │   ├── reranker.py # 重排序
│   │   │   └── indexer.py  # 索引管理
│   │   └── main.py         # 应用入口
│   └── tests/
├── frontend/               # React 前端
│   └── src/
│       ├── components/
│       └── pages/
├── scripts/
├── docker/
├── docker-compose.yml
└── README.md
```

## 🔧 混合搜索算法

### RRF (Reciprocal Rank Fusion)

```
RRF_score(d) = Σ 1 / (k + rank_i(d))

其中:
- d: 文档
- rank_i(d): 文档在第i个排序列表中的排名
- k: 常数（默认60），防止低排名文档获得过高分数

混合策略:
1. BM25 关键词搜索 → rank_bm25
2. Dense Vector 语义搜索 → rank_vector
3. (可选) ELSER 稀疏向量搜索 → rank_sparse
4. RRF 融合排序
5. Cross-encoder 精排 Top-N
```

### 权重配置

```python
SEARCH_WEIGHTS = {
    "bm25": 0.3,       # 关键词匹配权重
    "vector": 0.5,     # 语义向量权重
    "sparse": 0.2,     # 稀疏向量权重
    "rerank_top_k": 20,# 重排序候选数
}
```

## 📊 API 示例

### 文本搜索

```bash
curl -X POST http://localhost:8000/api/v1/search/text \
  -H "Content-Type: application/json" \
  -d '{
    "query": "如何使用Python构建RAG系统",
    "top_k": 10,
    "search_type": "hybrid",
    "filters": {"category": "technical"}
  }'
```

### 以图搜图

```bash
curl -X POST http://localhost:8000/api/v1/search/image \
  -F "image=@query_image.jpg" \
  -F "top_k=10" \
  -F "modality=image"  # image / text / all
```

### 图文混合搜索

```bash
curl -X POST http://localhost:8000/api/v1/search/multimodal \
  -H "Content-Type: application/json" \
  -d '{
    "text_query": "蓝色风格的UI设计",
    "image_url": "https://example.com/design_ref.png",
    "text_weight": 0.6,
    "image_weight": 0.4,
    "top_k": 10
  }'
```

## 🧪 测试

```bash
cd backend
pytest tests/ -v --cov=app

# 搜索质量评估
python scripts/evaluate_search.py --test_data data/test_queries.jsonl
```

## 📈 项目亮点（面试展示）

1. **完整的多模态搜索 Pipeline**：从 Embedding → 索引 → 混合检索 → 重排序 → 返回结果
2. **CLIP 跨模态检索**：图文互搜，统一向量空间
3. **混合搜索策略**：BM25 + Dense Vector + RRF Fusion，兼顾精确匹配和语义理解
4. **生产级搜索引擎**：基于 Elasticsearch 8.x，支持分布式、高可用
5. **重排序优化**：Cross-encoder 精排，提升 Top-K 结果准确率
6. **工程化实践**：Docker 部署、索引管理 API、搜索日志分析

## 🤝 贡献指南

欢迎提交 Issue 和 PR！

## 📄 许可证

MIT License

---

<p align="center">
  <b>🔗 匹配 BOSS直聘 AI 岗位核心技能：多模态 · CLIP · 语义搜索 · Elasticsearch · 混合检索 · 向量检索</b>
</p>
