"""RAG 问答链路：问题 -> 向量检索 -> 上下文组装 -> 答案生成（含来源引用）。

生成策略：
1. 若配置了在线大模型（LLM_API_KEY / OPENAI_API_KEY），调用 OpenAI 兼容接口生成答案；
2. 否则使用内置的「抽取式生成器」，从检索片段中挑出与问题最相关的句子组织答案，
   保证在完全离线的环境下也能给出可追溯、有出处的回答。
"""

from __future__ import annotations

import os
import re
import time

from config import COMPANY_HOTLINE, TOP_K
from src.embeddings import cosine
from src.retriever import get_embedder, retrieve

SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;])\s*|\n+")
LIST_PREFIX = re.compile(r"^\s*(?:[-*+]|\d+[.、)])\s+")
MIN_SCORE = 0.05


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENTENCE_SPLIT.split(text) if p and p.strip()]
    cleaned: list[str] = []
    for part in parts:
        part = LIST_PREFIX.sub("", part).strip()
        if len(part) >= 6:
            cleaned.append(part)
    return cleaned


def _extractive_answer(question: str, hits: list[dict], max_sentences: int = 5) -> str:
    """抽取式生成：按片段相关度逐段挑选最贴题的句子，拼成带引用的答案。"""
    embedder = get_embedder()
    query_vec = embedder.embed(question)
    wants_number = bool(re.search(r"多久|多少|几天|几小时|费用|价格|时间|期限|几次", question))

    picked: list[tuple[int, str]] = []
    best_chunk_score = hits[0]["score"]
    for idx, hit in enumerate(hits, start=1):
        if hit["score"] < best_chunk_score * 0.45:
            continue
        sent_scores: list[tuple[float, str]] = []
        for sent in _split_sentences(hit["text"]):
            sim = cosine(query_vec, embedder.embed(sent))
            if wants_number and re.search(r"[0-9０-９一二三四五六七八九十百]+", sent):
                sim += 0.03
            sent_scores.append((sim, sent))
        sent_scores.sort(key=lambda x: -x[0])
        if not sent_scores:
            continue
        best_sim = sent_scores[0][0]
        take = 3 if idx == 1 else 2 if idx == 2 else 1
        for sim, sent in sent_scores:
            if len(picked) >= max_sentences:
                break
            if sim < max(best_sim * 0.7, 0.02):
                continue
            if sent in [s for _, s in picked]:
                continue
            picked.append((idx, sent))
            take -= 1
            if take <= 0:
                break
        if len(picked) >= max_sentences:
            break

    lines = [f"- {sent} [{idx}]" for idx, sent in picked]
    best = hits[0]["score"]
    head = f"根据知识库检索到的 {len(hits)} 个相关片段（最高相似度 {best:.3f}），为您整理如下："
    tail = f"\n\n如需人工协助，可拨打客服热线 {COMPANY_HOTLINE}（每日 09:00—21:00）。"
    return head + "\n\n" + "\n".join(lines) + tail


def _online_available() -> bool:
    return bool(os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"))


def _llm_answer(question: str, hits: list[dict]) -> str:
    """调用 OpenAI 兼容接口生成答案（需自行配置环境变量）。"""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL") or None,
    )
    context = "\n\n".join(
        f"[{i}] 《{h['metadata']['doc_title']} · {h['metadata']['section']}》\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    prompt = (
        "你是云启智能科技的客服助手。请只依据下面提供的知识库片段回答问题，"
        "答案要简洁分点，并在关键结论后标注片段编号，如 [1]。若片段中没有答案，"
        "请直接说明“知识库中暂无相关内容”，不要编造。\n\n"
        f"知识库片段：\n{context}\n\n用户问题：{question}"
    )
    resp = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": "你是严谨、简洁的中文客服助手。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def answer_question(question: str, top_k: int = TOP_K) -> dict:
    """执行一次完整的 RAG 问答，返回答案、来源与耗时。"""
    start = time.perf_counter()
    hits = retrieve(question, top_k=top_k)

    if not hits or hits[0]["score"] < MIN_SCORE:
        return {
            "question": question,
            "answer": (
                "抱歉，知识库中没有检索到与该问题相关的内容。您可以换个说法再问一次，"
                f"或拨打客服热线 {COMPANY_HOTLINE} 获得人工协助。"
            ),
            "hits": hits,
            "mode": "无匹配结果",
            "confidence": 0.0,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        }

    mode = "抽取式生成（离线）"
    answer = ""
    if _online_available():
        try:
            answer = _llm_answer(question, hits)
            mode = "大模型生成（在线）"
        except Exception as exc:  # 在线接口异常时自动降级
            answer = f"> 在线模型调用失败（{exc}），已自动切换为离线抽取式生成。\n\n"
            mode = "抽取式生成（离线降级）"
    if not answer:
        answer = _extractive_answer(question, hits)

    return {
        "question": question,
        "answer": answer,
        "hits": hits,
        "mode": mode,
        "confidence": hits[0]["score"],
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }
