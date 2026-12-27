"""本地自检脚本：验证向量检索与 RAG 问答输出（不写会话记录）。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import answer_question  # noqa: E402

QUESTIONS = [
    "你们的退货政策是怎样的？",
    "笔记本电池保修多久？",
    "订单多久发货，能改收货地址吗？",
    "怎么开增值税专用发票？",
]


def main() -> None:
    for q in QUESTIONS:
        result = answer_question(q)
        print("=" * 78)
        print("问题：", q)
        print(f"模式：{result['mode']}  置信度：{result['confidence']:.3f}  耗时：{result['latency_ms']}ms")
        print("-" * 78)
        print(result["answer"])
        print("-" * 78)
        for i, hit in enumerate(result["hits"], start=1):
            meta = hit["metadata"]
            print(f"[{i}] {meta['doc_title']} · {meta['section']} | {meta['chunk_id']} | {hit['score']:.3f}")
        print()


if __name__ == "__main__":
    main()
