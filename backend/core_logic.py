import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parents[1]))

from llama_index.core import VectorStoreIndex, StorageContext, Settings, PromptTemplate
from llama_index.vector_stores.redis import RedisVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.retrievers import RecursiveRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from ingestion.schema import build_schema

class InterviewAgent:
    def __init__(self):
        # =========================
        # 1. 載入環境變數
        # =========================
        # 從 APIs.env 讀取設定，避免硬編在程式裡
        load_dotenv("APIs.env")

        # 讀取環境變數（若沒設定則使用預設值）
        groq_api_key = os.getenv("GROQ_API_KEY")
        storage_dir = os.getenv("STORAGE_DIR", "./storage")  # 可改成 ../storage
        system_prompt_path = os.getenv("SYSTEM_PROMPT_PATH", "./system_prompt.md")
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        embed_model_name = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
        embed_dims = int(os.getenv("EMBED_DIMS", "512"))
        reranker_model = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
        reranker_topn = int(os.getenv("RERANKER_TOPN", "5"))
        similarity_topk = int(os.getenv("SIMILARITY_TOPK", "15"))
        vector_query_mode = os.getenv("VECTOR_QUERY_MODE", "hybrid")
        index_name = os.getenv("REDIS_INDEX_NAME", "resume_index")
        doc_prefix = os.getenv("REDIS_DOC_PREFIX", "doc")
        docstore_path = os.path.join(storage_dir, "docstore.json")

        if not os.path.exists(docstore_path):
            raise FileNotFoundError(
                f"Missing {docstore_path}. Run Embedding.py before starting chat queries."
            )

        # =========================
        # 2. 初始化 Embedding 與 LLM
        # =========================
        # HuggingFace Embedding 模型（中文向量化）
        self.embed_model = HuggingFaceEmbedding(model_name=embed_model_name)
        # Groq LLM（大語言模型）
        self.llm = Groq(model="llama-3.3-70b-versatile", api_key=groq_api_key)
        # 設定全域模型
        Settings.llm = self.llm
        Settings.embed_model = self.embed_model

        # =========================
        # 3. 配置 Redis 向量存儲
        # =========================
        # 定義索引 Schema，確保 Redis 結構一致
        schema = build_schema(index_name, doc_prefix, embed_dims)
        
        # 建立 Redis 向量存儲物件
        self.vector_store = RedisVectorStore(
            schema=schema,
            redis_url=redis_url,
            overwrite=False  # False 表示不覆蓋現有索引
        )

        # =========================
        # 4. 載入 StorageContext
        # =========================
        # persist_dir 由 .env 控制，避免硬編路徑
        self.storage_context = StorageContext.from_defaults(
            persist_dir=storage_dir,
            vector_store=self.vector_store
        )
        
        # 建立索引物件（連結 Redis 與 StorageContext）
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store,
            storage_context=self.storage_context
        )
        
        # =========================
        # 5. 初始化 Reranker
        # =========================
        # 用 SentenceTransformer 做 rerank，提升檢索結果精度
        self.reranker = SentenceTransformerRerank(model=reranker_model, top_n=reranker_topn)

        # =========================
        # 6. 載入 System Prompt
        # =========================
        # 改用 system_prompt.md，路徑由 .env 控制
        with open(system_prompt_path, "r", encoding="utf-8") as f:
            self.system_prompt = f.read()

        # 建立 PromptTemplate，將檢索片段與問題插入
        self.qa_tmpl = PromptTemplate(
            self.system_prompt + "\n\n參考片段：\n{context_str}\n\n問題：{query_str}"
        )

        # 保存查詢參數，方便 query() 使用
        self.similarity_topk = similarity_topk
        self.vector_query_mode = vector_query_mode

    def query(self, user_text: str):
        # =========================
        # 7. 建立檢索器
        # =========================
        # 基礎檢索器（支援 hybrid 搜尋）
        base_retriever = self.index.as_retriever(
            similarity_top_k=self.similarity_topk,
            vector_store_query_mode=self.vector_query_mode
        )
        
        # RecursiveRetriever：支援 Parent-Child 跳轉
        recursive_retriever = RecursiveRetriever(
            "vector",
            retriever_dict={"vector": base_retriever},
            verbose=False
        )

        # =========================
        # 8. 建立 QueryEngine
        # =========================
        query_engine = RetrieverQueryEngine.from_args(
            retriever=recursive_retriever,
            node_postprocessors=[self.reranker],
            response_mode="compact"  # 保持簡潔回答
        )
        # 更新系統 Prompt
        query_engine.update_prompts({"response_synthesizer:text_qa_template": self.qa_tmpl})
        
        # =========================
        # 9. 執行查詢
        # =========================
        return query_engine.query(user_text)
