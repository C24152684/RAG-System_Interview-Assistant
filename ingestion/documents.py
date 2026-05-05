import os
from pathlib import Path

from llama_index.core import Document


def load_markdown_documents(input_path: str) -> list[Document]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}")

    files = [path] if path.is_file() else sorted(path.rglob("*.md"))
    documents: list[Document] = []

    for file_path in files:
        if file_path.suffix.lower() != ".md":
            continue

        category = file_path.parent.name
        content = file_path.read_text(encoding="utf-8")
        documents.append(
            Document(
                text=content,
                metadata={
                    "category": category,
                    "source_file": file_path.name,
                    "source_path": os.fspath(file_path),
                },
            )
        )

    return documents
