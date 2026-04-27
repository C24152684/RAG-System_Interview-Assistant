import os
import sys
import logging
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG) # 開啟 Debug 模式

print("開始載入模組...")
try:
    from dotenv import load_dotenv
    print("✓ dotenv 載入成功")
    from redisvl.schema import IndexSchema
    print("✓ redisvl.schema 載入成功")
    from llama_index.core import VectorStoreIndex, Settings, StorageContext, PromptTemplate
    print("✓ llama_index.core 載入成功")
    from llama_index.vector_stores.redis import RedisVectorStore
    print("✓ llama_index.vector_stores.redis 載入成功")
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    print("✓ HuggingFaceEmbedding 載入成功")
    from llama_index.llms.groq import Groq
    print("✓ llama_index.llms.groq 載入成功")
    from llama_index.core.postprocessor import SentenceTransformerRerank
    print("✓ Reranker 載入成功")
    from llama_index.core.retrievers import RecursiveRetriever
    print("✓ Retriever 載入成功")
    from llama_index.core.query_engine import RetrieverQueryEngine
    print("✓ RetrieverQueryEngine 載入成功")
except ImportError as e:
    print(f"❌ 載入失敗！錯誤訊息：{e}")
except Exception as e:
    print(f"❌ 發生未知錯誤：{e}")


# 讀取外部 Prompt
def load_system_prompt(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def run_app():
    # =========================
    # 1. 載入 API Key 與配置模型
    # =========================
    print("1. 載入 API Key 與配置模型")
    load_dotenv("APIs.env")
    groq_api_key = os.getenv("GROQ_API_KEY")

    # BGE-small-zh 是對中文支援非常好的輕量化模型
    # 第一次執行會從 HuggingFace 下載模型檔 (約 100~200MB)
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")
    EMBED_DIMS = 512  # BGE-small 的維度是 512

    # 加入 reranker
    # BAAI/bge-reranker-base 是一個效果極佳的輕量化選擇
    # 使用 SentenceTransformerRerank 替代 FlagEmbeddingReranker
    # 這會直接呼叫 cross-encoder 進行重排序，不需要 FlagEmbedding 套件
    rerank_postprocessor = SentenceTransformerRerank(
        model="BAAI/bge-reranker-base", 
        top_n=3  # 最終篩選出 3 個最相關片段
    )


    # 初始化免費 LLM (使用 Groq)
    # llama-3.3-70b-versatile 是目前免費額度中最強的模型之一
    llm = Groq(model="llama-3.3-70b-versatile", api_key=groq_api_key)

    # 全域設定：這會告訴 LlamaIndex 不要去抓 OpenAI
    Settings.llm = llm
    Settings.embed_model = embed_model

    print("Done")

    # =========================
    # 2. 配置 Redis 向量存儲 (確保使用 redis-stack 鏡像)
    # =========================
    print("2. 配置 Redis 向量存儲 (確保使用 redis-stack 鏡像)")
    # 定義 IndexSchema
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

    # 用 schema 初始化 RedisVectorStore
    vector_store = RedisVectorStore(
        schema=schema,
        redis_url="redis://localhost:6379",
        overwrite=False                          # overwrite 務必設為 False，否則會清空你辛苦存進去的資料
    )

    storage_context = StorageContext.from_defaults(
        persist_dir="./storage",
        vector_store=vector_store
    )

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context
    )

    print("Done")


    # =========================
    # 3. 執行測試查詢
    # =========================
    print("3. 執行測試查詢")
    # 建立基礎 Retriever
    # 增加 similarity_top_k 到 15，給 Reranker 更多選擇空間
    base_retriever = index.as_retriever(similarity_top_k=15)

    # 【進化 A】：建立 RecursiveRetriever，負責從小節點連結回父節點
    recursive_retriever = RecursiveRetriever(
        root_id="vector",                             # 第一個參數：起始 ID
        retriever_dict={"vector": base_retriever},  # 第二個參數：Retriever 字典
        verbose=True                                  # 其他選用參數
    )

    # 【進化 B】：加入 Reranker 並設定門檻
    # 如果 Reranker 之後分數還是太低，就觸發「不知道」邏輯
    reranker = SentenceTransformerRerank(
        model="BAAI/bge-reranker-base", 
        top_n=5 # 增加給 LLM 的片段數量，Parent-Child 模式下上下文更重要
    )

    # 建立 Query Engine
    query_engine = RetrieverQueryEngine.from_args(
        retriever=recursive_retriever,
        node_postprocessors=[reranker],
        # 修改 response_mode 為 'compact'，這在保持人設口吻上通常比 'refine' 穩定
        response_mode="compact" 
    )

    # 讀取外部 Prompt
    system_prompt_content = load_system_prompt("system_prompt.txt")
    # 定義 QA 模板
    qa_prompt_str = (
        system_prompt_content + "\n\n"
        "以下是參考的文件片段：\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "請根據上述資訊回答問題：{query_str}\n"
    )
    qa_prompt_tmpl = PromptTemplate(qa_prompt_str)

    # 更新 Query Engine
    query_engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt_tmpl})


    # =========================
    # 4. 互動式查詢迴圈
    # =========================
    print("開始互動查詢，輸入問題即可得到回答。輸入 'exit' 或 'quit' 結束程式。\n")

    while True:
        user_input = input("\n請輸入問題 (exit 結束)：").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("結束查詢，再見！")
            break

        response = query_engine.query(user_input)
        print(f"\n回答：\n{response}\n")
        print(" ---------------------- 參考來源 ---------------------- ")
        for i, node in enumerate(response.source_nodes):
            print(f"No.{i,}")
            print(f"得分: {node.score:.4f}")
            print(f"片段: \n{node.node.get_content()[:80]}\n...\n{node.node.get_content()[-80:]}")
        print(" ----------------------------------------------------- ")

    print("Done")

if __name__ == "__main__":
    run_app()