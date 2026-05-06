import asyncio
import os
import threading
from pathlib import Path

import uvicorn
from core_logic import InterviewAgent
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel

import logging
# 設定日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("uvicorn.error")


load_dotenv("APIs.env")

api_host = os.getenv("API_HOST", "0.0.0.0")
api_port = int(os.getenv("API_PORT", "8000"))
cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:8501,http://localhost:5173,http://localhost:3000",
    ).split(",")
    if origin.strip()
]

# 定義生命週期管理
# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     # 伺服器啟動時：預先初始化 Agent 並載入模型到記憶體/GPU
#     print("正在初始化 AI 模型與向量數據庫...")
#     try:
#         global agent
#         agent = InterviewAgent()
#         print("Agent 準備就緒！")
#     except Exception as e:
#         print(f"啟動失敗: {e}")
    
#     yield
#     # 伺服器關閉時：可以釋放資源（如關閉 Redis 連線）
#     print("正在關閉伺服器...")

@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    logger.info("--- 開始初始化程序 ---")
    try:
        # 預先初始化
        agent = InterviewAgent()
        logger.info("--- AI Agent 初始化成功 ---")
    except Exception as e:
        logger.error(f"!!! 初始化崩潰 !!!: {str(e)}")
        # 這裡不拋出例外，讓伺服器能回傳錯誤訊息而非直接斷線
    yield
    logger.info("--- 伺服器關閉 ---")

# 應用 lifespan
app = FastAPI(title="Interview RAG Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = None
agent_init_error = None
agent_lock = threading.Lock()
storage_dir = os.getenv("STORAGE_DIR", "./storage")


class QueryRequest(BaseModel):
    message: str


def get_agent():
    global agent, agent_init_error

    if agent is not None:
        return agent

    with agent_lock:
        if agent is not None:
            return agent

        try:
            agent = InterviewAgent()
            agent_init_error = None
            return agent
        except FileNotFoundError as exc:
            agent_init_error = str(exc)
            raise HTTPException(
                status_code=503,
                detail=(
                    "RAG index is not ready. Please run ingestion first so Redis "
                    "and storage/docstore.json are created, then retry this request."
                ),
            ) from exc
        except Exception as exc:
            agent_init_error = str(exc)
            raise HTTPException(status_code=500, detail=f"Failed to initialize RAG agent: {exc}") from exc


def index_files_exist() -> bool:
    return Path(storage_dir, "docstore.json").exists()


@app.get("/health")
async def health():
    return {"status": "ok"}


# @app.get("/ready")
# async def ready():
#     if agent is not None:
#         return {"status": "ready", "agent_initialized": True}

#     if index_files_exist():
#         return {"status": "ready", "agent_initialized": False}

#     return {
#         "status": "not_ready",
#         "agent_initialized": False,
#         "detail": "Missing storage/docstore.json. Run ingestion first.",
#         "last_error": agent_init_error,
#     }
# 修改後的 ready 路由會更即時
@app.get("/ready")
async def ready():
    if agent is not None:
        return {"status": "ready", "agent_initialized": True}
    return {"status": "initializing", "detail": "模型載入中..."}


@app.post("/chat")
async def chat(request: QueryRequest):
    rag_agent = await asyncio.to_thread(get_agent)
    response = await asyncio.to_thread(rag_agent.query, request.message)

    sources = []
    for node in response.source_nodes[:3]:
        sources.append(
            {
                "text": node.node.get_content()[:150],
                "score": float(node.score) if node.score else 0.0,
            }
        )

    return {"reply": str(response), "sources": sources}


if __name__ == "__main__":
    uvicorn.run(app, host=api_host, port=api_port)
