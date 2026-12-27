"""离线向量化模块。

环境无法访问外网、也不能下载云端 Embedding 模型，因此基于语料自建「TF-IDF 稠密向量」：
把中文单字、二元、三元词组与英文/数字词作为特征，用训练语料统计的 IDF 加权后
做 L2 归一化，得到可直接做余弦相似度检索的定长向量（维度 = 词表大小）。

相比哈希映射，词表向量不会发生特征碰撞，检索精度稳定可复现。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
WORD_RE = re.compile(r"[a-zA-Z0-9]+")
STOP_CHARS = set("的了是在和与及或吗呢吧啊请问请您这那有就都也还把被给对从向以为个")

MODEL_NAME = "tfidf-char-ngram"


def tokenize(text: str) -> list[str]:
    """把文本转成特征列表：中文单字/二元/三元 + 英文数字词。"""
    text = (text or "").lower()
    feats: list[str] = [f"w:{w}" for w in WORD_RE.findall(text)]

    cjk = "".join(CJK_RE.findall(text))
    feats.extend(f"c1:{ch}" for ch in cjk if ch not in STOP_CHARS)
    for i in range(len(cjk) - 1):
        bigram = cjk[i : i + 2]
        if bigram[0] in STOP_CHARS and bigram[1] in STOP_CHARS:
            continue
        feats.append(f"c2:{bigram}")
    for i in range(len(cjk) - 2):
        feats.append(f"c3:{cjk[i : i + 3]}")
    return feats


class TfidfEmbedder:
    """基于词表的 TF-IDF 向量器，支持保存/加载。"""

    def __init__(self, features: list[str] | None = None, idf: list[float] | None = None):
        self.features = features or []
        self.idf = idf or []
        self.vocab = {feat: idx for idx, feat in enumerate(self.features)}
        self.model_name = MODEL_NAME

    # ---------- 训练 ----------
    @classmethod
    def fit(cls, corpus: list[str]) -> "TfidfEmbedder":
        df: Counter[str] = Counter()
        for doc in corpus:
            df.update(set(tokenize(doc)))
        n = max(len(corpus), 1)
        features = sorted(df)
        idf = [math.log((1 + n) / (1 + df[f])) + 1.0 for f in features]
        return cls(features=features, idf=idf)

    @property
    def dim(self) -> int:
        return len(self.features)

    def _default_idf(self) -> float:
        return math.log(1 + len(self.features)) + 1.0

    # ---------- 向量化 ----------
    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        default_idf = self._default_idf()
        for feat, cnt in Counter(tokenize(text)).items():
            idx = self.vocab.get(feat)
            if idx is None:
                continue
            vec[idx] = (1.0 + math.log(cnt)) * self.idf[idx]
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t).tolist() for t in texts]

    # ---------- 持久化 ----------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model": self.model_name, "dim": self.dim, "features": self.features, "idf": self.idf}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TfidfEmbedder":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(features=payload["features"], idf=payload["idf"])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """两个已归一化向量的余弦相似度。"""
    return float(np.dot(a, b))
