import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _normalize_storage_dir(value: str) -> str:
    if value.startswith("../"):
        return value[3:]
    return value


def _parse_chunk_sizes(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class IngestionConfig:
    redis_url: str
    storage_dir: str
    embed_model: str
    embed_dims: int
    index_name: str
    doc_prefix: str
    chunk_sizes: list[int]

    @classmethod
    def from_env(cls, env_path: str = "backend/APIs.env") -> "IngestionConfig":
        if Path(env_path).exists():
            load_dotenv(env_path)
        else:
            load_dotenv()

        return cls(
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
            storage_dir=_normalize_storage_dir(os.getenv("STORAGE_DIR", "./storage")),
            embed_model=os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5"),
            embed_dims=int(os.getenv("EMBED_DIMS", "512")),
            index_name=os.getenv("REDIS_INDEX_NAME", "resume_index"),
            doc_prefix=os.getenv("REDIS_DOC_PREFIX", "doc"),
            chunk_sizes=_parse_chunk_sizes(os.getenv("CHUNK_SIZES", "2048,1048,512")),
        )
