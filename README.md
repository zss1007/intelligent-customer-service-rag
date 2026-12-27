# 智能客服系统（RAG + Streamlit）

基于检索增强生成（RAG）的企业智能客服系统：本地知识库文档经切分、向量化后写入 Chroma 向量库，
用户提问时先在知识库中检索相关片段，再基于片段生成带来源引用的答案。

## 功能

- **智能问答**：Streamlit 前端对话界面，答案标注生成方式、最高相似度、耗时与命中片段
- **对话记录**：逐轮保存问题、答案、来源片段与相似度，支持查看详情与导出 Markdown
- **向量知识库**：展示全部片段的 `embedding_metadata`（片段 ID、文档、章节、长度、维度、模长、MD5 等）、
  单条向量数值分布与相似度检索调试
- **知识库文档**：查看 `knowledge_base` 下全部文档，一键重建向量索引

## 目录结构

```
.
├── app.py                       # Streamlit 前端主程序
├── config.py                    # 路径、切分、检索等配置
├── knowledge_base/              # 知识库原始文档（7 篇 Markdown）
├── src/
│   ├── embeddings.py            # 离线 TF-IDF 向量化（中文 1~3 元 + 英文词，IDF 加权 + L2 归一化）
│   ├── ingest.py                # 文档解析、语义切分、向量化、写入 Chroma
│   ├── retriever.py             # 向量检索 + 标题重排
│   ├── rag.py                   # 上下文组装与答案生成（在线大模型 / 离线抽取式兜底）
│   └── chatlog.py               # 对话记录持久化与导出
├── scripts/
│   ├── build_kb.py              # 重建向量知识库
│   ├── self_check.py            # 检索与问答自检
│   └── capture_screenshots.py   # 无头浏览器截取三个验收页面
├── screenshots/                 # 作业提交截图
└── data/                        # 向量库与对话记录（运行期生成）
```

## 运行

```bash
pip install -r requirements.txt
python -m scripts.build_kb          # 构建向量知识库
streamlit run app.py                # 启动前端，默认 http://127.0.0.1:8501
```

页面切换支持 URL 参数：`?page=chat|records|vectors|kb`，`?demo=3` 可自动跑 3 轮演示问答。

## 技术方案

1. **切分**：按二级标题切章节，章节内按句子边界定长切分（320 字，重叠 60 字），共 7 篇文档 → 35 个片段。
2. **向量化**：离线自建 TF-IDF 词表向量（中文单字/二元/三元 + 英文数字词，IDF 加权后 L2 归一化，6242 维），
   无需联网下载模型，结果可复现。
3. **向量库**：Chroma 持久化集合 `kb_chunks`，余弦距离，每条记录带完整 `embedding_metadata`。
4. **检索**：向量相似度 + 章节标题相似度加权（0.8 / 0.2）重排，默认 Top 5。
5. **生成**：配置 `LLM_API_KEY`（OpenAI 兼容接口）时调用大模型生成；未配置时使用离线抽取式生成，
   按片段相关度挑句并标注 `[n]` 引用，保证答案可追溯到知识库原文。

## 提交截图

| 要求 | 文件 |
| --- | --- |
| Streamlit 前端主页面 | `screenshots/01_streamlit_主页面.png` |
| RAG 知识库对话记录 | `screenshots/02_RAG知识库对话记录.png` |
| 向量知识库 embedding_metadata 数据 | `screenshots/03_向量知识库_embedding_metadata.png` |

截图由 `python -m scripts.capture_screenshots` 自动生成（需本地已启动应用）。
