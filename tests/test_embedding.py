"""多模态 Embedding 测试"""
import pytest
from unittest.mock import Mock, patch
import numpy as np
from app.services.embedding import MultiModalEmbedder


class TestMultiModalEmbedder:
    """CLIP Embedder 测试"""

    @patch("app.services.embedding.open_clip.create_model_and_transforms")
    @patch("app.services.embedding.open_clip.get_tokenizer")
    def test_encode_text_returns_correct_shape(self, mock_tokenizer, mock_create):
        """测试文本编码输出形状"""
        mock_model = Mock()
        mock_model.encode_text.return_value = Mock()
        mock_model.encode_text.return_value.cpu.return_value.numpy.return_value = np.random.randn(2, 512).astype(np.float32)
        mock_create.return_value = (mock_model, None, None)

        embedder = MultiModalEmbedder(device="cpu")
        embedder.model = mock_model

        result = embedder.encode_text(["hello", "world"])
        assert result.shape == (2, 512)

    def test_compute_similarity(self):
        """测试相似度计算"""
        embedder = object.__new__(MultiModalEmbedder)  # 绕过 __init__
        query = np.array([1.0, 0.0, 0.0])
        docs = np.array([
            [1.0, 0.0, 0.0],  # 相同 → 相似度=1
            [0.0, 1.0, 0.0],  # 正交 → 相似度=0
            [-1.0, 0.0, 0.0],  # 相反 → 相似度=-1
        ])
        scores = embedder.compute_similarity(query, docs)
        assert scores[0] > 0.99
        assert abs(scores[1]) < 0.01
        assert scores[2] < -0.99
