from redisvl.schema import IndexSchema


def build_schema(index_name: str, doc_prefix: str, embed_dims: int) -> IndexSchema:
    return IndexSchema.from_dict(
        {
            "index": {"name": index_name, "prefix": doc_prefix},
            "fields": [
                {"name": "id", "type": "tag"},
                {"name": "category", "type": "tag"},
                {"name": "doc_id", "type": "tag"},
                {"name": "ref_doc_id", "type": "tag"},
                {"name": "source_file", "type": "tag"},
                {"name": "text", "type": "text"},
                {
                    "name": "vector",
                    "type": "vector",
                    "attrs": {
                        "dims": embed_dims,
                        "algorithm": "flat",
                        "distance_metric": "cosine",
                    },
                },
            ],
        }
    )
