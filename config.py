"""全局配置：路径、向量维度、切分参数与检索参数。"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "knowledge_base"
DATA_DIR = BASE_DIR / "data"
STORE_DIR = DATA_DIR / "vector_store"
CHAT_LOG_PATH = DATA_DIR / "chat_history.json"

# 向量库配置
COLLECTION_NAME = "kb_chunks"
EMBEDDING_DIM = 512

# 文档切分配置
CHUNK_SIZE = 320
CHUNK_OVERLAP = 60

# 检索配置
TOP_K = 5

# 应用信息
APP_TITLE = "云启智能 · 智能客服系统"
APP_ICON = "🤖"
COMPANY_HOTLINE = "400-860-6688"
