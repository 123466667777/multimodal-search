"""索引示例数据 —— 向搜索引擎添加演示文档"""
import asyncio
import sys
sys.path.insert(0, "backend")

from app.services.indexer import indexer

DEMO_DOCUMENTS = [
    {
        "title": "LangChain RAG 系统开发指南",
        "content": """
LangChain 是一个用于构建 LLM 应用的开源框架。RAG（Retrieval-Augmented Generation）
是 LangChain 最核心的应用模式之一。通过将文档向量化存储到 ChromaDB 或 FAISS，
结合大语言模型，可以实现高精度的知识库问答系统。

RAG 的核心流程包括：
1. 文档加载与解析（支持 PDF、Word、网页等）
2. 文本分割（RecursiveCharacterTextSplitter）
3. 向量化与存储（OpenAI Embeddings + ChromaDB）
4. 检索增强生成（RetrievalQA Chain）
5. 多轮对话记忆管理

在实际项目中，LangChain + RAG 被广泛应用于智能客服、知识库问答、文档检索等场景。
        """.strip(),
        "category": "technical",
        "tags": ["LangChain", "RAG", "LLM", "Python", "向量数据库"],
    },
    {
        "title": "CLIP 多模态模型原理与应用",
        "content": """
CLIP (Contrastive Language-Image Pre-training) 是 OpenAI 提出的多模态模型，
通过对比学习将文本和图像编码到统一的向量空间。

CLIP 的核心创新：
- 双塔架构：Text Encoder (Transformer) + Image Encoder (ViT/ResNet)
- 对比损失：最大化配对图文对的相似度，最小化非配对对的相似度
- 零样本分类：无需微调即可进行图像分类

应用场景：
- 以图搜图：上传图片搜索视觉相似图片
- 图文互搜：用文本描述搜索图片，或用图片搜索相关文本
- 内容审核：识别不当图片内容
- 电商搜索：拍照搜同款

Chinese-CLIP 是专门为中文场景优化的版本，支持中文文本-图像检索。
        """.strip(),
        "category": "technical",
        "tags": ["CLIP", "多模态", "深度学习", "图像检索", "OpenAI"],
    },
    {
        "title": "Elasticsearch 混合搜索最佳实践",
        "content": """
Elasticsearch 8.x 引入了强大的向量搜索和混合搜索能力。

核心技术：
1. BM25 关键词搜索：传统的全文检索，精确匹配
2. Dense Vector kNN：基于深度学习的语义向量搜索
3. Sparse Vector (ELSER)：稀疏向量搜索，兼顾语义和精确
4. RRF 融合排序：将多路搜索结果的排名进行融合
5. Cross-encoder 重排序：对 Top-K 结果进行精排

混合搜索 Pipeline：
Query → BM25 Search → Vector kNN Search → RRF Fusion → Rerank → Results

在生产环境中，合理配置各路搜索的权重至关重要。通常文本语义搜索占50%，
关键词匹配占30%，稀疏向量占20%。
        """.strip(),
        "category": "technical",
        "tags": ["Elasticsearch", "搜索", "BM25", "向量搜索", "RRF"],
    },
    {
        "title": "PyTorch LoRA 大模型微调实战",
        "content": """
LoRA (Low-Rank Adaptation) 是目前最流行的大模型高效微调方法。

核心原理：
- 冻结预训练模型权重，注入可训练的低秩分解矩阵
- 通过低秩分解（r << d），大幅减少可训练参数
- 例如 Llama-3-8B 全参数约8B，LoRA (r=16) 仅约40M参数

QLoRA 在 LoRA 基础上加入 4-bit 量化：
- NormalFloat 4-bit (NF4) 量化
- 双重量化 (Double Quantization)
- 分页优化器 (Paged Optimizers)

使得在消费级显卡（RTX 3090 24GB）上微调 7B 模型成为可能。

关键框架：HuggingFace PEFT + bitsandbytes + TRL
        """.strip(),
        "category": "technical",
        "tags": ["PyTorch", "LoRA", "QLoRA", "大模型", "微调"],
    },
    {
        "title": "AI Agent 多智能体协作系统设计",
        "content": """
AI Agent 是当前大模型应用的最前沿方向。

Agent 核心组件：
1. LLM 大脑：推理、规划、决策
2. 工具调用：API、搜索、代码执行
3. 记忆系统：短期记忆（上下文窗口）+ 长期记忆（向量数据库）
4. 规划模块：任务分解、多步推理

Multi-Agent 协作模式：
- Supervisor 模式：中央协调者分配任务
- 辩论模式：多个 Agent 相互辩论达成共识
- 流水线模式：Agent 按顺序处理，输出传递

LangGraph 是实现 Multi-Agent 系统的主流框架，
支持状态机定义、条件路由、人机协作等功能。
        """.strip(),
        "category": "technical",
        "tags": ["Agent", "Multi-Agent", "LangGraph", "LLM", "AI应用"],
    },
]


async def main():
    print("创建索引...")
    await indexer.create_index()

    print(f"索引 {len(DEMO_DOCUMENTS)} 条示例数据...")
    count = await indexer.bulk_index(DEMO_DOCUMENTS)
    print(f"完成！成功索引 {count} 条文档")

    print("\n现在可以尝试搜索:")
    print('  curl -X POST http://localhost:8000/api/v1/search/text \\')
    print('    -H "Content-Type: application/json" \\')
    print("    -d '{\"query\": \"如何构建RAG系统\", \"top_k\": 3}'")


if __name__ == "__main__":
    asyncio.run(main())
