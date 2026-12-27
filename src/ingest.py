"""知识库构建：文档解析 -> 语义切分 -> 向量化 -> 写入 Chroma 向量库。

每个知识片段都会生成完整的 embedding_metadata（文档来源、章节、位置、长度、
关键词、MD5、向量维度与模长等），便于在向量库中追溯与排查检索效果。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import chromadb

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    KB_DIR,
    STORE_DIR,
)
from src.embeddings import TfidfEmbedder, tokenize

IDF_PATH = STORE_DIR / "embedding_idf.json"
MANIFEST_PATH = STORE_DIR / "manifest.json"
SENTENCE_END = "。！？!?；;"
LIST_PREFIX = re.compile(r"^\s*(?:[-*+]|\d+[.、)])\s+")


# ----------------------------- 文档加载 -----------------------------
def load_documents(kb_dir: Path = KB_DIR) -> list[dict]:
    """读取 knowledge_base 下的 Markdown 文档，按二级标题切分为章节。"""
    docs: list[dict] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title_match = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
        title = title_match.group(1).strip() if title_match else path.stem
        sections = _split_sections(raw)
        docs.append(
            {
                "doc_id": path.name,
                "doc_title": title,
                "source": str(path.relative_to(kb_dir.parent)).replace("\\", "/"),
                "sections": sections,
            }
        )
    return docs


def _split_sections(raw: str) -> list[dict]:
    """按 '## ' 二级标题切分章节，保留章节名。"""
    lines = raw.splitlines()
    sections: list[dict] = []
    current_title = "概述"
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append({"section": current_title, "text": text})

    for line in lines:
        if line.startswith("## "):
            flush()
            current_title = line[3:].strip()
            buffer = []
        elif line.startswith("# "):
            continue
        else:
            buffer.append(line)
    flush()
    return sections


# ----------------------------- 文本切分 -----------------------------
def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """按句子边界做定长切分，相邻片段保留 overlap 个字符的重叠。"""
    sentences = _split_sentences(text)
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) <= size:
            current += sent
            continue
        if current:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap > 0 else ""
            current = tail + sent
        else:
            chunks.append(sent.strip())
            current = ""
        while len(current) > size:
            chunks.append(current[:size].strip())
            current = current[size - overlap :]
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if len(c) >= 20]


def _split_sentences(text: str) -> list[str]:
    """粗粒度分句：中文标点断句，列表项按行保留。"""
    parts: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if LIST_PREFIX.match(line):
            parts.append(LIST_PREFIX.sub("", line) + "\n")
            continue
        buf = ""
        for ch in line:
            buf += ch
            if ch in SENTENCE_END:
                parts.append(buf)
                buf = ""
        if buf.strip():
            parts.append(buf)
    return parts


# ----------------------------- 构建向量库 -----------------------------
def build_chunks(docs: list[dict]) -> list[dict]:
    chunks: list[dict] = []
    for doc in docs:
        index = 0
        for section in doc["sections"]:
            for piece in split_text(section["text"]):
                chunks.append(
                    {
                        "doc_id": doc["doc_id"],
                        "doc_title": doc["doc_title"],
                        "source": doc["source"],
                        "section": section["section"],
                        "chunk_index": index,
                        "text": piece,
                    }
                )
                index += 1
    return chunks


def _embed_input(chunk: dict) -> str:
    """向量化输入 = 文档标题 + 章节标题（加权重复）+ 正文，让主题词也参与相似度计算。"""
    title = f"{chunk['doc_title']} {chunk['section']}"
    return f"{title}。{title}。{chunk['text']}"


def build_vector_store(reset: bool = True) -> dict:
    """完整重建向量库：清空持久化目录 -> 切分 -> 向量化 -> 写入 Chroma。"""
    started = datetime.now()
    docs = load_documents()
    chunks = build_chunks(docs)
    if not chunks:
        raise RuntimeError("知识库为空，请检查 knowledge_base 目录")

    if reset and STORE_DIR.exists():
        shutil.rmtree(STORE_DIR, ignore_errors=True)
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    embedder = TfidfEmbedder.fit([_embed_input(c) for c in chunks])
    embedder.save(IDF_PATH)

    vectors = [embedder.embed(_embed_input(c)) for c in chunks]
    created_at = started.strftime("%Y-%m-%d %H:%M:%S")

    ids, documents, metadatas = [], [], []
    for chunk, vec in zip(chunks, vectors):
        chunk_id = f"{Path(chunk['doc_id']).stem}-{chunk['chunk_index']:02d}"
        feats = tokenize(chunk["text"])
        keyword_scores: dict[str, float] = {}
        for feat in feats:
            if feat.startswith("c1:"):
                continue
            idx = embedder.vocab.get(feat)
            if idx is None:
                continue
            keyword_scores[feat] = keyword_scores.get(feat, 0.0) + embedder.idf[idx]
        keywords = "、".join(
            k.split(":", 1)[1] for k, _ in sorted(keyword_scores.items(), key=lambda x: -x[1])[:6]
        )
        ids.append(chunk_id)
        documents.append(chunk["text"])
        metadatas.append(
            {
                "chunk_id": chunk_id,
                "doc_id": chunk["doc_id"],
                "doc_title": chunk["doc_title"],
                "section": chunk["section"],
                "chunk_index": chunk["chunk_index"],
                "char_count": len(chunk["text"]),
                "token_count": len(feats),
                "keywords": keywords,
                "md5": hashlib.md5(chunk["text"].encode("utf-8")).hexdigest(),
                "embedding_model": embedder.model_name,
                "embedding_dim": embedder.dim,
                "embedding_norm": round(float(vec @ vec) ** 0.5, 6),
                "source": chunk["source"],
                "created_at": created_at,
            }
        )

    client = chromadb.PersistentClient(path=str(STORE_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "description": "云启智能客服知识库片段向量"},
        embedding_function=None,
    )
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=[v.tolist() for v in vectors],
    )

    manifest = {
        "built_at": created_at,
        "doc_count": len(docs),
        "chunk_count": len(chunks),
        "embedding_model": embedder.model_name,
        "embedding_dim": embedder.dim,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "collection": COLLECTION_NAME,
        "store_path": str(STORE_DIR),
        "docs": [
            {
                "doc_id": d["doc_id"],
                "doc_title": d["doc_title"],
                "section_count": len(d["sections"]),
                "chunk_count": sum(1 for c in chunks if c["doc_id"] == d["doc_id"]),
            }
            for d in docs
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_vector_store()
    print(json.dumps(info, ensure_ascii=False, indent=2))
