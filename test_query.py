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
    # 這裡注意：測試時 overwrite 務必設為 False，否則會清空你辛苦存進去的資料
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
        overwrite=False                          # 如果索引已存在則覆蓋 (開發測試時建議開啟)
    )

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("Done")


    # =========================
    # 3. 執行測試查詢
    # =========================
    print("3. 執行測試查詢")
    # 從向量資料庫載入索引
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context
    )
    # 建立 Query Engine
    # query_engine = index.as_query_engine(
    #     similarity_top_k=5, response_mode="compact"
    # )
    query_engine = index.as_query_engine(
        similarity_top_k=10,                        # 先抓多一點 (10個)，交給 Reranker 篩選
        node_postprocessors=[rerank_postprocessor], # 加入 Reranker
        response_mode="refine",                     # 建議搭配 refine 模式處理長文論文
        vector_store_query_mode="hybrid",           # 開啟混合模式
        alpha=0.65                                   # 0.5 代表向量與關鍵字權重各半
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

    # 3. 更新 Query Engine
    query_engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt_tmpl})



    # test_questions = [
    #     "劉宸羽在工廠瑕疵檢測系統中改善了什麼指標？",
    #     "他使用了哪些技術來開發 RAG 系統？"
    # ]
    # for q in test_questions:
    #     print(f"\n提問：{q}")
    #     response = query_engine.query(q)
    #     print(f"回答：{response}")
    #     print("--- 參考來源 ---")
    #     for node in response.source_nodes:
    #         print(f"得分: {node.score:.4f} | 片段: {node.node.get_content()[:50]}...")


    # =========================
    # 4. 互動式查詢迴圈
    # =========================
    print("開始互動查詢，輸入問題即可得到回答。輸入 'exit' 或 'quit' 結束程式。\n")

    while True:
        user_input = input("請輸入問題：").strip()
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