"""多模态 Embedding 服务 —— CLIP 文本/图像向量化

基于 OpenAI CLIP 模型，将文本和图像映射到统一的向量空间，
实现跨模态语义检索。
"""
from __future__ import annotations
import base64
import io
from functools import lru_cache
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image
import torch
import open_clip
from loguru import logger
from app.core.config import settings


class MultiModalEmbedder:
    """多模态嵌入器

    使用 CLIP 模型将文本和图像编码到同一向量空间。
    支持：
    - 文本 → 向量 (encode_text)
    - 图像 → 向量 (encode_image)
    - 融合向量 (encode_fusion)：文本+图像的联合嵌入
    """

    def __init__(
        self,
        model_name: str | None = None,
        pretrained: str | None = None,
        device: str | None = None,
    ) -> None:
        """
        Args:
            model_name: CLIP 模型名称
            pretrained: 预训练权重
            device: 推理设备
        """
        self.model_name = model_name or settings.CLIP_MODEL_NAME
        self.pretrained = pretrained or settings.CLIP_PRETRAINED
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"加载 CLIP 模型: {self.model_name} ({self.pretrained}) on {self.device}")

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
        )
        self.model.to(self.device)
        self.model.eval()

        self.tokenizer = open_clip.get_tokenizer(self.model_name)
        self.embedding_dim = settings.EMBEDDING_DIM

        logger.info(f"CLIP 模型加载完成，向量维度: {self.embedding_dim}")

    @torch.no_grad()
    def encode_text(self, texts: str | list[str], normalize: bool = True) -> np.ndarray:
        """将文本编码为向量

        Args:
            texts: 单个文本或文本列表
            normalize: 是否 L2 归一化

        Returns:
            numpy 数组，shape=(n, embedding_dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        # Tokenize
        tokens = self.tokenizer(texts).to(self.device)

        # 编码
        text_features = self.model.encode_text(tokens)

        if normalize:
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features.cpu().numpy()

    @torch.no_grad()
    def encode_image(
        self,
        images: Image.Image | list[Image.Image] | str | list[str],
        normalize: bool = True,
    ) -> np.ndarray:
        """将图像编码为向量

        Args:
            images: PIL Image、图片路径或 base64 字符串
            normalize: 是否 L2 归一化

        Returns:
            numpy 数组，shape=(n, embedding_dim)
        """
        if isinstance(images, (Image.Image, str)):
            images = [images]

        pil_images = []
        for img in images:
            if isinstance(img, str):
                if img.startswith("data:") or len(img) > 500:
                    # Base64 图片
                    pil_images.append(self._decode_base64(img))
                else:
                    # 文件路径
                    pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img.convert("RGB"))

        # 预处理
        processed = torch.stack([self.preprocess(img) for img in pil_images]).to(self.device)

        # 编码
        image_features = self.model.encode_image(processed)

        if normalize:
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        return image_features.cpu().numpy()

    def encode_fusion(
        self,
        texts: list[str],
        images: list[Image.Image | str] | None = None,
        text_weight: float = 0.6,
        image_weight: float = 0.4,
        normalize: bool = True,
    ) -> np.ndarray:
        """多模态融合编码

        将文本和图像向量加权融合为统一的向量表示。

        Args:
            texts: 文本列表
            images: 图像列表（与texts一一对应，无image的可用None）
            text_weight: 文本权重
            image_weight: 图像权重
            normalize: 是否归一化

        Returns:
            融合向量
        """
        n = len(texts)
        text_vecs = self.encode_text(texts, normalize=True)

        if images is None:
            return text_vecs

        # 对每个样本进行融合
        fusion_vecs = np.zeros((n, self.embedding_dim), dtype=np.float32)

        for i in range(n):
            vec = text_vecs[i] * text_weight
            if images[i] is not None:
                img_vec = self.encode_image(images[i], normalize=True)[0]
                vec += img_vec * image_weight
            fusion_vecs[i] = vec

        if normalize:
            norms = np.linalg.norm(fusion_vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            fusion_vecs = fusion_vecs / norms

        return fusion_vecs

    def compute_similarity(
        self,
        query_vec: np.ndarray,
        doc_vecs: np.ndarray,
    ) -> np.ndarray:
        """计算余弦相似度

        Args:
            query_vec: 查询向量 (dim,) 或 (1, dim)
            doc_vecs: 文档向量 (n, dim)

        Returns:
            相似度分数 (n,)
        """
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        # 点积（因为向量已归一化）
        scores = np.dot(query_vec, doc_vecs.T).flatten()
        return scores

    def cross_modal_search(
        self,
        text_query: str | None = None,
        image_query: Image.Image | str | None = None,
        doc_text_vecs: np.ndarray | None = None,
        doc_image_vecs: np.ndarray | None = None,
        text_weight: float = 0.5,
        image_weight: float = 0.5,
        top_k: int = 10,
    ) -> tuple[list[int], np.ndarray]:
        """跨模态搜索

        文本搜图片 + 图片搜文本 + 图文混合搜

        Args:
            text_query: 文本查询
            image_query: 图像查询
            doc_text_vecs: 文档文本向量
            doc_image_vecs: 文档图像向量
            text_weight: 文本权重
            image_weight: 图像权重
            top_k: 返回结果数

        Returns:
            (top_k_indices, scores)
        """
        query_vec = np.zeros((1, self.embedding_dim), dtype=np.float32)

        if text_query:
            query_vec += self.encode_text(text_query)[0] * text_weight
        if image_query:
            query_vec += self.encode_image(image_query)[0] * image_weight

        # 归一化
        query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-8)

        # 与文档向量计算相似度
        if doc_text_vecs is not None and doc_image_vecs is not None:
            # 文本和图像文档向量融合
            doc_fusion = doc_text_vecs * text_weight + doc_image_vecs * image_weight
            norms = np.linalg.norm(doc_fusion, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            doc_fusion = doc_fusion / norms
            scores = self.compute_similarity(query_vec, doc_fusion)
        elif doc_text_vecs is not None:
            scores = self.compute_similarity(query_vec, doc_text_vecs)
        elif doc_image_vecs is not None:
            scores = self.compute_similarity(query_vec, doc_image_vecs)
        else:
            raise ValueError("至少提供一种文档向量")

        # Top-K
        top_k = min(top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:top_k]

        return top_indices.tolist(), scores[top_indices]

    @staticmethod
    def _decode_base64(b64_str: str) -> Image.Image:
        """从 base64 字符串解码图片"""
        # 移除 data:image/xxx;base64 前缀
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_str)
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")


# ── 全局单例 ──
@lru_cache()
def get_embedder() -> MultiModalEmbedder:
    """获取多模态嵌入器（延迟加载，全局单例）"""
    return MultiModalEmbedder()
