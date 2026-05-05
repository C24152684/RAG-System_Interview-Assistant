# Interview RAG Agent

這是一個個人背景導向的 RAG 面試助理。資料來源包含履歷、面試口述紀錄、碩士論文等，先透過 ingestion 流程 embedding 到 Redis Stack，查詢時再由 FastAPI + LlamaIndex + reranker + Groq LLM 回答。

## Services

| Service | Purpose | URL |
| --- | --- | --- |
| `redis` | Redis Stack vector DB | `localhost:6379` |
| `backend` | FastAPI chat API | `http://localhost:8000` |
| `frontend` | Streamlit UI | `http://localhost:8501` |
| `ingest` | 一次性 ingestion 工具服務 | 手動執行 |

## Start

CPU 模式：

```powershell
docker compose up --build
```

GPU 模式：

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

GPU 模式需要 Docker Desktop + WSL2 GPU support，並且主機 `nvidia-smi` 能看到 GPU。

## First-Time Ingestion

後端可以先啟動，但在還沒有 embedding 前，`/ready` 會回 `not_ready`，`/chat` 不會可用。

執行 ingestion：

```powershell
docker compose --profile tools run --rm ingest
```

GPU 模式：

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile tools run --rm ingest
```

這個 service 會執行：

```powershell
python -m ingestion.cli --input /app/datasets --overwrite
```

它會讀取：

```text
./datasets/**/*.md
```

並寫入：

```text
Redis Stack
./storage/docstore.json
```

完成後重啟 backend：

```powershell
docker compose restart backend
```

GPU 模式：

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml restart backend
```

## Test

健康檢查：

```powershell
curl http://localhost:8000/health
```

預期：

```json
{"status":"ok"}
```

RAG readiness：

```powershell
curl http://localhost:8000/ready
```

還沒 embedding 時會是 `not_ready`。完成 ingestion 並重啟 backend 後應該是 `ready`。

測試 chat API：

```powershell
curl -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"message\":\"請介紹你的 RAG 專案\"}"
```

前端：

```text
http://localhost:8501
```

## Modify And Retest

只改前端：

```powershell
docker compose restart frontend
```

只改 backend Python：

```powershell
docker compose restart backend
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

改 `ingestion/` 或 `Embedding.py`：

```powershell
docker compose --profile tools build ingest
docker compose --profile tools run --rm ingest
docker compose restart backend
```

改 `datasets/` 文件內容：

```powershell
docker compose --profile tools run --rm ingest
docker compose restart backend
```

改 `requirements*.txt`、`Dockerfile`、`docker-compose*.yml`：

```powershell
docker compose up --build
```

GPU 模式 build：

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

平常關機後重開，沒有改 dependencies 或 Docker 設定：

```powershell
docker compose up
```

停止服務但保留 Redis vector data / HuggingFace cache：

```powershell
docker compose down
```

清掉 Redis volume 和 cache，等於要重新 ingestion：

```powershell
docker compose down -v
```

## Ingestion CLI

目前 `Embedding.py` 只是相容入口，真正邏輯在：

```text
ingestion/
  config.py
  documents.py
  schema.py
  indexer.py
  cli.py
```

預設：

```powershell
docker compose --profile tools run --rm ingest
```

自訂 chunk sizes：

```powershell
docker compose --profile tools run --rm ingest `
  python -m ingestion.cli --input /app/datasets --overwrite --chunk-sizes 2048,1024,512
```

只 ingest 某個資料夾或檔案：

```powershell
docker compose --profile tools run --rm ingest `
  python -m ingestion.cli --input /app/datasets/resume --overwrite
```

```powershell
docker compose --profile tools run --rm ingest `
  python -m ingestion.cli --input /app/datasets/resume/example.md --overwrite
```

可調設定放在 `backend/APIs.env`：

```env
REDIS_URL=redis://localhost:6379
STORAGE_DIR=../storage
EMBED_MODEL=BAAI/bge-small-zh-v1.5
EMBED_DIMS=512
REDIS_INDEX_NAME=resume_index
REDIS_DOC_PREFIX=doc
CHUNK_SIZES=2048,1048,512
```

在 Docker compose 內，`REDIS_URL` 和 `STORAGE_DIR` 會被覆蓋為容器內路徑。

## Future Design

現在已經把舊的 `Embedding.py` 拆成 `ingestion/` package。後續如果要支援網站點選檔案上傳，建議演進成：

```text
frontend upload UI
  -> backend /ingest/files
  -> job queue
  -> ingest-worker
  -> Redis vector DB + storage/docstore.json
```

建議新增 API：

```text
POST /ingest/files
GET  /ingest/jobs/{job_id}
GET  /ingest/status
POST /ingest/rebuild
```

小型專案可以先用 FastAPI `BackgroundTasks`。如果檔案很多、embedding 很慢、或多人使用，再換 Celery / RQ / Arq 這類 worker queue。

建議保留可調參數：

```text
chunk_sizes
embedding model
reranker model
overwrite / append
category
source file metadata
file hash manifest
```

之後可以加入：

```text
storage/ingestion_manifest.json
```

記錄每個檔案的 hash、category、上次 ingestion 時間、狀態。這樣未來只會重建有變動的檔案，不用每次全量重跑。

## Troubleshooting

`/ready` 顯示 missing `docstore.json`：

```powershell
docker compose --profile tools run --rm ingest
docker compose restart backend
```

Docker build 很慢：

- 第一次會下載 PyTorch、Transformers、HuggingFace model dependencies。
- GPU 模式會下載更大的 CUDA wheels。
- Dockerfile 已設定較長 pip timeout、retries、pip cache。
- 失敗後重跑同一個 build 指令即可。

前端連不到後端：

```env
API_URL=http://backend:8000/chat
```

看 logs：

```powershell
docker compose logs -f backend
docker compose logs -f frontend
docker compose logs -f redis
```

安全提醒：`docker compose config` 會展開 env 裡的 API key，不要公開貼出完整輸出。
