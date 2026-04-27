import os
import sys
import logging
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG) # 開啟 Debug 模式

from tkinter import Tk, filedialog  # 檔案總管
from dotenv import load_dotenv      # 用來讀取 .env 檔

from redisvl.schema import IndexSchema
from llama_index.core import (
    Settings,
    Document,
    StorageContext,
    VectorStoreIndex,
    SimpleDirectoryReader, 
)
from llama_index.core.node_parser import (
    SentenceSplitter,               # 確保切片在句子結尾，不會切斷語義
    HierarchicalNodeParser,
    get_leaf_nodes,
)
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.vector_stores.redis import RedisVectorStore
# 替換為 HuggingFace 本地 Embedding 工具
from llama_index.embeddings.huggingface import HuggingFaceEmbedding



# =========================
# 0. 使用者輸入決定是否覆蓋 Redis 索引
# =========================
user_input = input("是否覆蓋已存在的 Redis 索引? (Y/N): ").strip().upper()

if user_input == "Y":
    REDIS_OVERWRITE = True
else:
    REDIS_OVERWRITE = False
print(f"REDIS_OVERWRITE = {REDIS_OVERWRITE}")


# =========================
# 1. 初始化本地 Embedding Model
# =========================
# BGE-small-zh 是對中文支援非常好的輕量化模型
# 第一次執行會從 HuggingFace 下載模型檔 (約 100~200MB)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")
EMBED_DIMS = 512  # BGE-small 的維度是 512

# 全域設定，避免 llama-index 預設去抓 OpenAI
Settings.embed_model = embed_model

# =========================
# 2. 配置 Redis 向量存儲 (確保使用 redis-stack 鏡像)
# =========================

# 使用 from_params 靜態方法來建立 vector_store
# 這種寫法會自動處理內部 IndexSchema 的轉換，避免版本 Import 錯誤
schema = IndexSchema.from_dict({
    "index": {"name": "resume_index", "prefix": "doc"},     # 資料存儲的前綴
    "fields": [
        {"name": "id", "type": "tag"},       # 文件的唯一識別碼
        {"name": "category", "type": "tag"}, # 資料分類
        {"name": "doc_id", "type": "tag"},   # 文件組別 ID
        {"name": "ref_doc_id", "type": "tag"}, # 用於 Parent-Child 關聯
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


# =========================
# 3. 建立儲存上下文 (Storage Context)
# =========================
def build_index(documents, category):
    """建立索引並寫入 Redis"""
    print(f"建立索引並寫入 Redis...")

    # 設定 Parent-Child 解析器
    # chunk_sizes 分為三層：大(2048) -> 中(512) -> 小(128)，當檢索到 128 的葉節點時，可以回溯抓取 512 的父節點
    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[2048, 512, 128]
    )
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)      # 向量資料庫只存最細的葉節點

    # 配置 Redis
    vector_store = RedisVectorStore(
        schema=schema,
        redis_url="redis://localhost:6379",
        overwrite=REDIS_OVERWRITE           # 是否 overwrite 向量資料庫
    )

    # Docstore 用來存 Parent 節點內容，Vectorstore 存 Leaf 節點向量
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)           # 存入所有層級的節點

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=docstore
    )

    # 建立索引
    index = VectorStoreIndex(
        leaf_nodes,                         # 僅對葉節點做向量化提升效率
        storage_context=storage_context,
        embed_model=embed_model,            # 強制指定 HuggingFaceEmbedding
        show_progress=True
    )

    # 持久化 docstore (重要：Parent 節點資訊存在這)
    storage_context.persist(persist_dir="./storage")
    print("Embedding 完成！資料已持久化於 Redis (帶有分類標籤的 Parent-Child 結構)")

    return index

# 兩種模式
def manual_mode():
    """手動選檔案，並讓使用者輸入分類"""
    Tk().withdraw()
    file_path = filedialog.askopenfilename(
        title="選擇要嵌入的 Markdown 檔案",
        filetypes=[("Markdown files", "*.md")]
    )
    if not file_path:
        print("未選擇檔案，程式結束。")
        return

    category = input("請輸入此檔案的分類標籤: ").strip()
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    docs = [Document(text=content, metadata={"category": category})]
    build_index(docs, category)

def auto_mode():
    """自動讀取 ./datasets 資料夾，並用資料夾名稱當分類"""
    if not os.path.exists("./datasets"):
        print("⚠️ 找不到 ./datasets 資料夾，請建立並放入檔案。")
        return

    all_docs = []
    for root, _, files in os.walk("./datasets"):
        for file in files:
            if file.endswith(".md"):
                category = os.path.basename(root)
                file_path = os.path.join(root, file)
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                all_docs.append(Document(text=content, metadata={"category": category}))
                print(f"已讀取檔案: {file_path} (分類: {category})")

    if not all_docs:
        print("⚠️ ./datasets 資料夾中沒有 Markdown 檔案。")
        return

    build_index(all_docs, "資料夾分類")


# =========================
# 4. 主程式入口
# =========================
def main():
    mode = input("選擇模式: 1=手動選檔案並輸入分類, 2=讀取 ./datasets 資料夾自動分類: ").strip()
    if mode == "1":
        manual_mode()
    elif mode == "2":
        auto_mode()
    else:
        print("無效選項，程式結束。")


if __name__ == "__main__":
    main()