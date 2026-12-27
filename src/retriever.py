"""检索模块：把用户问题向量化后在 Chroma 向量库中做余弦相似度检索。"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import chromadb

from config import COLLECTION_NAME, STORE_DIR, TOP_K
from src.embeddings import TfidfEmbedder, cosine

IDF_PATH = STORE_DIR / "embedding_idf.json"
MANIFEST_PATH = STORE_DIR / "manifest.json"


@functools.lru_cache(maxsize=1)
def get_embedder() -> TfidfEmbedder:
    return TfidfEmbedder.load(IDF_PATH)


@functools.lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(STORE_DIR))
    return client.get_collection(name=COLLECTION_NAME, embedding_function=None)


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(Path(MANIFEST_PATH).read_text(encoding="utf-8"))


def store_ready() -> bool:
    return IDF_PATH.exists() and MANIFEST_PATH.exists()


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """返回若干条相关片段，score 为「正文相似度 + 章节标题相似度」加权后的得分，越大越相关。"""
    collection = get_collection()
    embedder = get_embedder()
    query_vec = embedder.embed(question)
    fetch_n = min(max(top_k * 2, top_k), max(collection.count(), 1))
    result = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=fetch_n,
        include=["documents", "metadatas", "distances"],
    )
    hits: list[dict] = []
    documents = result.get("documents") or [[]]
    metadatas = result.get("metadatas") or [[]]
    distances = result.get("distances") or [[]]
    for doc, meta, dist in zip(documents[0], metadatas[0], distances[0]):
        body_score = 1.0 - float(dist)
        title_vec = embedder.embed(f"{meta['doc_title']} {meta['section']}")
        title_score = cosine(query_vec, title_vec)
        hits.append(
            {
                "text": doc,
                "metadata": meta,
                "body_score": round(body_score, 4),
                "title_score": round(title_score, 4),
                "score": round(0.8 * body_score + 0.2 * title_score, 4),
            }
        )
    hits.sort(key=lambda h: -h["score"])
    return hits[:top_k]


def all_embeddings() -> list[dict]:
    """读取全量片段的向量，用于在界面上展示向量与 embedding_metadata。"""
    collection = get_collection()
    result = collection.get(include=["documents", "metadatas", "embeddings"])
    rows: list[dict] = []
    for chunk_id, doc, meta, vec in zip(
        result["ids"], result["documents"], result["metadatas"], result["embeddings"]
    ):
        rows.append(
            {
                "chunk_id": chunk_id,
                "text": doc,
                "metadata": meta,
                "embedding": list(vec),
            }
        )
    return rows
