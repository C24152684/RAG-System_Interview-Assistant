from pathlib import Path

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.redis import RedisVectorStore

from ingestion.config import IngestionConfig
from ingestion.schema import build_schema


def build_index(documents, config: IngestionConfig, overwrite: bool = False) -> VectorStoreIndex:
    if not documents:
        raise ValueError("No markdown documents found to ingest.")

    Path(config.storage_dir).mkdir(parents=True, exist_ok=True)

    embed_model = HuggingFaceEmbedding(model_name=config.embed_model)
    Settings.embed_model = embed_model

    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=config.chunk_sizes)
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)

    schema = build_schema(config.index_name, config.doc_prefix, config.embed_dims)
    vector_store = RedisVectorStore(
        schema=schema,
        redis_url=config.redis_url,
        overwrite=overwrite,
    )

    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=docstore,
    )

    index = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    storage_context.persist(persist_dir=config.storage_dir)
    return index
