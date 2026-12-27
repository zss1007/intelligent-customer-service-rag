"""一键重建知识库向量索引：python -m scripts.build_kb"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest import build_vector_store  # noqa: E402


def main() -> None:
    info = build_vector_store()
    print("向量库构建完成")
    print(f"  文档数：{info['doc_count']}")
    print(f"  片段数：{info['chunk_count']}")
    print(f"  向量模型：{info['embedding_model']}（维度 {info['embedding_dim']}）")
    print(f"  构建时间：{info['built_at']}")
    print(f"  存储路径：{info['store_path']}")


if __name__ == "__main__":
    main()
