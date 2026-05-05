import argparse

from ingestion.config import IngestionConfig
from ingestion.documents import load_markdown_documents
from ingestion.indexer import build_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest markdown documents into Redis vector DB.")
    parser.add_argument("--input", default="./datasets", help="Markdown file or directory to ingest.")
    parser.add_argument("--env-file", default="backend/APIs.env", help="Environment file path.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the Redis index.")
    parser.add_argument(
        "--chunk-sizes",
        help="Comma-separated parent-child chunk sizes, e.g. 2048,1048,512.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = IngestionConfig.from_env(args.env_file)
    if args.chunk_sizes:
        config = IngestionConfig(
            redis_url=config.redis_url,
            storage_dir=config.storage_dir,
            embed_model=config.embed_model,
            embed_dims=config.embed_dims,
            index_name=config.index_name,
            doc_prefix=config.doc_prefix,
            chunk_sizes=[int(item.strip()) for item in args.chunk_sizes.split(",") if item.strip()],
        )

    documents = load_markdown_documents(args.input)
    print(f"Loaded {len(documents)} markdown documents from {args.input}")
    print(f"Redis URL: {config.redis_url}")
    print(f"Storage dir: {config.storage_dir}")
    print(f"Embedding model: {config.embed_model}")
    print(f"Chunk sizes: {config.chunk_sizes}")
    print(f"Overwrite Redis index: {args.overwrite}")

    build_index(documents, config, overwrite=args.overwrite)
    print("Ingestion completed.")


if __name__ == "__main__":
    main()
