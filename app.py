"""云启智能 · 智能客服系统（Streamlit 前端）。

页面：智能问答 / 对话记录 / 向量知识库 / 知识库文档。
运行：streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    APP_ICON,
    APP_TITLE,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COMPANY_HOTLINE,
    EMBEDDING_DIM,
    KB_DIR,
    TOP_K,
)
from src import chatlog
from src.ingest import build_vector_store
from src.rag import answer_question
from src.retriever import all_embeddings, get_embedder, load_manifest, retrieve, store_ready

DEMO_QUESTIONS = [
    "订单多久发货，能改收货地址吗？",
    "笔记本电池保修多久？",
    "怎么开增值税专用发票？",
]

QUICK_QUESTIONS = [
    "七天无理由退货怎么操作？",
    "笔记本电池保修多久？",
    "订单多久发货，能改收货地址吗？",
    "怎么开增值税专用发票？",
    "手写笔无法书写怎么办？",
]

st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")

STYLE = """
<style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1280px;}
    .app-header {
        background: linear-gradient(120deg, #1d4ed8 0%, #2563eb 45%, #0ea5e9 100%);
        padding: 22px 28px; border-radius: 16px; color: #ffffff; margin-bottom: 18px;
        box-shadow: 0 10px 26px rgba(37, 99, 235, 0.24);
    }
    .app-header h1 {color: #ffffff; font-size: 26px; margin: 0 0 6px 0; font-weight: 700;}
    .app-header p {margin: 0; opacity: 0.93; font-size: 14px;}
    .app-header .tag {
        display: inline-block; margin-top: 10px; margin-right: 8px; padding: 3px 10px;
        background: rgba(255,255,255,0.18); border-radius: 999px; font-size: 12px;
    }
    .card-title {font-size: 15px; font-weight: 700; color: #0f172a; margin-bottom: 6px;}
    .hint {color: #64748b; font-size: 13px;}
    .answer-meta {color: #475569; font-size: 12.5px;}
    section[data-testid="stSidebar"] {background: #f7f9fc;}
    div[data-testid="stMetricValue"] {font-size: 22px;}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


# ----------------------------- 初始化 -----------------------------
def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "demo_done" not in st.session_state:
        st.session_state.demo_done = False


def run_question(question: str) -> dict:
    """执行一次 RAG 问答并同步写入会话记录。"""
    result = answer_question(question, top_k=TOP_K)
    record = chatlog.append(result)
    st.session_state.messages.append(
        {"role": "user", "content": question, "record": None}
    )
    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "record": record, "result": result}
    )
    return result


def render_sources(hits: list[dict], key: str) -> None:
    if not hits:
        return
    with st.expander(f"检索到的知识片段（Top {len(hits)}）", expanded=False):
        rows = [
            {
                "序号": i,
                "文档": h["metadata"]["doc_title"],
                "章节": h["metadata"]["section"],
                "片段ID": h["metadata"]["chunk_id"],
                "相似度": h["score"],
            }
            for i, h in enumerate(hits, start=1)
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        for i, h in enumerate(hits, start=1):
            st.markdown(f"**片段 {i} · {h['metadata']['doc_title']} · {h['metadata']['section']}**")
            st.caption(h["text"])


# ----------------------------- 侧边栏 -----------------------------
init_state()

if not store_ready():
    st.error("向量库尚未构建，请先执行：`python -m scripts.build_kb`")
    st.stop()

manifest = load_manifest()
embedder = get_embedder()
total_dialogs = len(chatlog.all_records())

with st.sidebar:
    st.markdown(f"### 云启智能客服")
    st.caption("RAG 检索增强问答 · 本地知识库")

    pages = ["智能问答", "对话记录", "向量知识库", "知识库文档"]
    page_param = st.query_params.get("page", "chat")
    default_index = {"chat": 0, "records": 1, "vectors": 2, "kb": 3}.get(page_param, 0)
    page = st.radio("功能导航", pages, index=default_index, label_visibility="collapsed")

    st.divider()
    st.markdown("**运行状态**")
    st.markdown(
        f"""
        <div class="hint">
        向量库：已就绪<br/>
        知识文档：{manifest.get('doc_count', 0)} 篇<br/>
        知识片段：{manifest.get('chunk_count', 0)} 条<br/>
        向量维度：{embedder.dim}<br/>
        检索 TopK：{TOP_K}<br/>
        累计对话：{total_dialogs} 轮
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption(f"客服热线：{COMPANY_HOTLINE}")
    st.caption("在线时间：每日 09:00—21:00")

# 通过 URL 参数一键演示（?demo=3），便于截图与验收；数字表示自动提问的条数
demo_n = 0
if st.query_params.get("demo"):
    try:
        demo_n = int(st.query_params["demo"])
    except ValueError:
        demo_n = 0
if demo_n > 0 and not st.session_state.demo_done:
    st.session_state.demo_done = True
    existing = len(chatlog.all_records())
    if existing < demo_n:
        for q in DEMO_QUESTIONS[existing:demo_n]:
            run_question(q)
        st.rerun()

if page == "智能问答":
    st.markdown(
        f"""
        <div class="app-header">
            <h1>云启智能 · 智能客服系统</h1>
            <p>基于 RAG 检索增强生成的企业知识库客服，答案均可追溯到知识库原文片段。</p>
            <span class="tag">离线向量检索</span>
            <span class="tag">TF-IDF Embedding · {embedder.dim} 维</span>
            <span class="tag">Chroma 向量库</span>
            <span class="tag">来源可追溯</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("知识文档", f"{manifest.get('doc_count', 0)} 篇")
    c2.metric("知识片段", f"{manifest.get('chunk_count', 0)} 条")
    c3.metric("向量维度", f"{embedder.dim}")
    c4.metric("累计对话", f"{total_dialogs} 轮")

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="card-title">您好，我是云启智能客服助手</div>
            <div class="hint">我可以解答退换货、保修维修、物流配送、支付发票、会员权益等问题。
            输入问题后，系统会先在知识库中检索相关片段，再基于片段生成答案并标注来源。</div>
            """,
            unsafe_allow_html=True,
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar=":material/person:" if msg["role"] == "user" else ":material/smart_toy:"):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("result"):
                res = msg["result"]
                st.markdown(
                    f"<div class='answer-meta'>生成方式：{res['mode']} ｜ 最高相似度："
                    f"{res['confidence']:.3f} ｜ 检索耗时：{res['latency_ms']} ms</div>",
                    unsafe_allow_html=True,
                )
                render_sources(res["hits"], key="chat")

    st.markdown("**常见问题**")
    quick_cols = st.columns(3)
    for i, q in enumerate(QUICK_QUESTIONS):
        if quick_cols[i % 3].button(q, key=f"quick-{i}", width="stretch"):
            run_question(q)
            st.rerun()

    with st.form("chat-form", clear_on_submit=True):
        cols = st.columns([8, 1.4])
        question = cols[0].text_input(
            "输入您的问题", placeholder="例如：七天无理由退货的运费谁承担？", label_visibility="collapsed"
        )
        submitted = cols[1].form_submit_button("发送", type="primary", width="stretch")
    if submitted and question.strip():
        run_question(question.strip())
        st.rerun()

elif page == "对话记录":
    st.markdown(
        """
        <div class="app-header">
            <h1>RAG 对话记录</h1>
            <p>每一轮问答都会记录问题、答案、生成方式、相似度与命中的知识片段，可用于效果复盘。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    records = chatlog.all_records()
    if not records:
        st.info("暂无对话记录，请先到「智能问答」页面提问。")
    else:
        avg_conf = sum(r["confidence"] for r in records) / len(records)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("对话轮次", len(records))
        m2.metric("平均最高相似度", f"{avg_conf:.3f}")
        m3.metric("平均响应耗时", f"{sum(r['latency_ms'] for r in records) / len(records):.0f} ms")
        m4.metric("平均引用来源", f"{sum(len(r['sources']) for r in records) / len(records):.1f} 条")

        table = pd.DataFrame(
            [
                {
                    "对话ID": r["dialog_id"],
                    "时间": r["time"],
                    "问题": r["question"][:22],
                    "最高相似度": round(r["confidence"], 3),
                    "来源数": len(r["sources"]),
                    "耗时(ms)": r["latency_ms"],
                }
                for r in records
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch", height=240)

        st.divider()
        options = [f"{r['dialog_id']} · {r['time']} · {r['question']}" for r in records]
        selected = st.selectbox("查看某一轮完整对话", options, index=len(options) - 1)
        record = records[options.index(selected)]

        left, right = st.columns([2, 1])
        with left:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(record["question"])
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.markdown(record["answer"])
                st.markdown(
                    f"<div class='answer-meta'>生成方式：{record['mode']} ｜ 最高相似度："
                    f"{record['confidence']:.3f} ｜ 耗时：{record['latency_ms']} ms ｜ "
                    f"会话：{record['session_id']}</div>",
                    unsafe_allow_html=True,
                )
        with right:
            st.markdown("**命中的知识片段**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "序号": i,
                            "文档": s["doc_title"].replace("云启智能科技 · ", ""),
                            "章节": s["section"][:8],
                            "相似度": s["score"],
                        }
                        for i, s in enumerate(record["sources"], start=1)
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            st.download_button(
                "导出全部对话（Markdown）",
                data=chatlog.export_markdown(),
                file_name="rag_chat_records.md",
                mime="text/markdown",
                width="stretch",
            )
            if st.button("清空对话记录", width="stretch"):
                chatlog.clear()
                st.session_state.messages = []
                st.rerun()

elif page == "向量知识库":
    st.markdown(
        f"""
        <div class="app-header">
            <h1>向量知识库 · embedding_metadata</h1>
            <p>向量库存储路径 data/vector_store，集合 {manifest.get('collection', 'kb_chunks')}，
            每条记录包含 {CHUNK_SIZE} 字切分（重叠 {CHUNK_OVERLAP} 字）后的片段向量与完整元数据。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    rows = all_embeddings()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("集合名称", manifest.get("collection", "kb_chunks"))
    k2.metric("向量条数", len(rows))
    k3.metric("向量维度", f"{manifest.get('embedding_dim', EMBEDDING_DIM)}")
    k4.metric("构建时间", manifest.get("built_at", "-").split(" ")[-1])

    st.markdown("**embedding_metadata（全部片段）**")
    meta_rows = []
    for row in rows:
        meta = row["metadata"]
        meta_rows.append(
            {
                "chunk_id": meta["chunk_id"],
                "doc_title": meta["doc_title"].replace("云启智能科技 · ", ""),
                "section": meta["section"],
                "chunk_index": meta["chunk_index"],
                "char_count": meta["char_count"],
                "token_count": meta["token_count"],
                "embedding_dim": meta["embedding_dim"],
                "embedding_norm": meta["embedding_norm"],
                "md5": meta["md5"][:16],
            }
        )
    meta_df = pd.DataFrame(meta_rows)
    st.table(meta_df)
    st.caption("完整字段（keywords / embedding_model / created_at / source 等）可在下方“单条向量详情”中查看。")

    st.markdown("**单条向量详情**")
    selected_chunk = st.selectbox(
        "选择知识片段", [r["metadata"]["chunk_id"] for r in rows], index=0
    )
    selected = next(r for r in rows if r["metadata"]["chunk_id"] == selected_chunk)
    left, right = st.columns([1, 1.2])
    with left:
        st.json(selected["metadata"], expanded=True)
    with right:
        st.caption("向量前 80 维数值分布（其余维度略）")
        st.bar_chart(
            pd.DataFrame(
                {"向量数值": selected["embedding"][:80]},
                index=[f"d{i}" for i in range(1, 81)],
            ),
            height=260,
        )

    st.divider()
    st.markdown("**相似度检索调试**")
    query = st.text_input("输入检索语句", value="七天无理由退货的运费谁承担？")
    if query:
        hits = retrieve(query, top_k=TOP_K)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "序号": i,
                        "片段ID": h["metadata"]["chunk_id"],
                        "文档": h["metadata"]["doc_title"],
                        "章节": h["metadata"]["section"],
                        "正文相似度": h["body_score"],
                        "标题相似度": h["title_score"],
                        "综合得分": h["score"],
                    }
                    for i, h in enumerate(hits, start=1)
                ]
            ),
            hide_index=True,
            width="stretch",
        )

elif page == "知识库文档":
    st.markdown(
        """
        <div class="app-header">
            <h1>知识库文档管理</h1>
            <p>knowledge_base 目录下的 Markdown 文档是 RAG 的知识来源，修改后可一键重建向量索引。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([2, 1])
    with col_right:
        st.markdown("**索引构建参数**")
        st.markdown(
            f"""
            <div class="hint">
            切分长度：{CHUNK_SIZE} 字<br/>
            片段重叠：{CHUNK_OVERLAP} 字<br/>
            向量模型：{manifest.get('embedding_model', '-')}<br/>
            向量维度：{manifest.get('embedding_dim', '-')}<br/>
            集合：{manifest.get('collection', '-')}<br/>
            构建时间：{manifest.get('built_at', '-')}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("重建向量索引", type="primary", width="stretch"):
            with st.spinner("正在重新切分文档并写入向量库…"):
                build_vector_store()
            st.success("向量库已重建，请刷新页面查看。")

    with col_left:
        for item in manifest.get("docs", []):
            with st.expander(f"{item['doc_title']}（{item['chunk_count']} 个片段）"):
                path = KB_DIR / item["doc_id"]
                st.caption(str(path.name))
                st.markdown(path.read_text(encoding="utf-8"))

st.caption("云启智能科技 · 智能客服系统 ｜ 数据来源：本地知识库 knowledge_base ｜ 仅供教学演示")
