"""会话记录：把每轮问答（含检索来源、耗时）持久化到 JSON，供“对话记录”页面查看与导出。"""

from __future__ import annotations

import json
import uuid
from datetime import datetime

from config import CHAT_LOG_PATH


def _load() -> list[dict]:
    if not CHAT_LOG_PATH.exists():
        return []
    try:
        return json.loads(CHAT_LOG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _save(records: list[dict]) -> None:
    CHAT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHAT_LOG_PATH.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def append(result: dict, session_id: str | None = None) -> dict:
    """写入一轮问答记录并返回该记录。"""
    records = _load()
    record = {
        "dialog_id": f"dlg-{len(records) + 1:04d}",
        "session_id": session_id or f"sess-{uuid.uuid4().hex[:8]}",
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": result["question"],
        "answer": result["answer"],
        "mode": result.get("mode", ""),
        "confidence": result.get("confidence", 0.0),
        "latency_ms": result.get("latency_ms", 0.0),
        "sources": [
            {
                "chunk_id": hit["metadata"]["chunk_id"],
                "doc_title": hit["metadata"]["doc_title"],
                "section": hit["metadata"]["section"],
                "score": hit["score"],
            }
            for hit in result.get("hits", [])
        ],
    }
    records.append(record)
    _save(records)
    return record


def all_records() -> list[dict]:
    return _load()


def clear() -> None:
    _save([])


def export_markdown() -> str:
    lines = ["# 云启智能客服 · RAG 对话记录", ""]
    for rec in all_records():
        lines.append(f"## {rec['dialog_id']} · {rec['time']}")
        lines.append(f"**用户**：{rec['question']}")
        lines.append("")
        lines.append("**客服**：")
        lines.append("")
        lines.append(rec["answer"])
        lines.append("")
        lines.append(
            "**检索来源**："
            + "；".join(
                f"[{i}] {s['doc_title']} · {s['section']}（相似度 {s['score']:.3f}）"
                for i, s in enumerate(rec["sources"], start=1)
            )
        )
        lines.append("")
    return "\n".join(lines)
