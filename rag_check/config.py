from dataclasses import dataclass
import os
from pathlib import Path


@dataclass
class Config:
    chroma_path: str = str(Path.home() / ".rag-check" / "chroma")
    default_collection: str = "default"
    embedding_model: str = "all-MiniLM-L6-v2"
    default_chunk_size: int = 512
    default_overlap: int = 50
    default_top_k: int = 5
    default_threshold: float = 0.5

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            chroma_path=os.getenv(
                "RAG_CHECK_PATH",
                str(Path.home() / ".rag-check" / "chroma"),
            ),
            embedding_model=os.getenv(
                "RAG_CHECK_MODEL",
                "all-MiniLM-L6-v2",
            ),
            default_collection=os.getenv(
                "RAG_CHECK_COLLECTION",
                "default",
            ),
        )


config = Config.from_env()
