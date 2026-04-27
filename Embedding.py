import os
import sys
import logging
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG) # 開啟 Debug 模式

from tkinter import Tk, filedialog  # 檔案總管
from dotenv import load_dotenv      # 用來讀取 .env 檔

from redisvl.schema import IndexSchema
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter       # 確保切片在句子結尾，不會切斷語義
from llama_index.vector_stores.redis import RedisVectorStore
# 替換為 HuggingFace 本地 Embedding 工具
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


REDIS_OVERWRITE = False         # 如果索引已存在則覆蓋 (開發測試時建議開啟)

# =========================
# 1. 初始化本地 Embedding Model
# =========================
# BGE-small-zh 是對中文支援非常好的輕量化模型
# 第一次執行會從 HuggingFace 下載模型檔 (約 100~200MB)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")
EMBED_DIMS = 512  # BGE-small 的維度是 512


# =========================
# 2. 配置 Redis 向量存儲 (確保使用 redis-stack 鏡像)
# =========================

# 使用 from_params 靜態方法來建立 vector_store
# 這種寫法會自動處理內部 IndexSchema 的轉換，避免版本 Import 錯誤
schema = IndexSchema.from_dict({
    "index": {"name": "resume_index", "prefix": "doc"},     # 資料存儲的前綴
    "fields": [
        {"name": "id", "type": "tag"},       # 文件的唯一識別碼
        {"name": "doc_id", "type": "tag"},   # 文件組別 ID
        {"name": "text", "type": "text"},    # 原始文本內容
        {
            "name": "vector",                # 向量欄位定義
            "type": "vector", 
            "attrs": {
                "dims": EMBED_DIMS,          # 必須對齊本地模型的維度
                "algorithm": "flat",         # 搜尋演算法 (flat 適合小量數據，精準度最高)
                "distance_metric": "cosine"  # 距離計算方式 (餘弦相似度)
            }
        }
    ]
})

vector_store = RedisVectorStore(
    schema=schema,
    redis_url="redis://localhost:6379",
    overwrite=REDIS_OVERWRITE
)


# =========================
# 3. 建立儲存上下文 (Storage Context)
# =========================
storage_context = StorageContext.from_defaults(vector_store=vector_store)

def start_embedding(documents):
    print(f"正在使用本地模型 ({embed_model.model_name}) 進行 Embedding...")

    # 建議將 chunk_size 設小一點 (例如 256 或 512)，保留一點 overlap (重疊)
    node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    
    # 使用本地模型進行計算，不需經過網路 API
    index = VectorStoreIndex.from_documents(
        documents, 
        transformations=[node_parser],      # 這裡加入 transformations 切片器
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True
    )
    
    print("Embedding 完成！資料已持久化於 Redis。")
    return index


def main():
    # 使用 tkinter 開檔案選擇器
    Tk().withdraw()  # 隱藏主視窗
    file_path = filedialog.askopenfilename(
        title="選擇要嵌入的 Markdown 檔案",
        filetypes=[("Markdown files", "*.md")]
    )

    if not file_path:
        print("未選擇檔案，程式結束。")
        return

    # 讀取 .md 檔案內容
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 將內容包裝成 Document
    docs = [Document(text=content)]

    # 執行 Embedding
    start_embedding(docs)


if __name__ == "__main__":
    main()