import re
from rag_check.config import config as default_config
from rag_check.embedder import Embedder
from rag_check.ingester import Chunk

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    chromadb = None
    Settings = None


def _safe_id(source: str, chunk_index: int) -> str:
    """Create unique ChromaDB ID. Replace problematic chars in source."""
    safe_source = re.sub(r'[^\w\-.]', '_', source.replace("\\", "/"))
    return f"{safe_source}_{chunk_index}"


class VectorStore:
    def __init__(
        self,
        collection_name: str | None = None,
        chroma_path: str | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.collection_name = collection_name or default_config.default_collection
        self.chroma_path = chroma_path or default_config.chroma_path
        self.embedder = embedder or Embedder(
            model_name=default_config.embedding_model
        )

        self.client = chromadb.PersistentClient(path=self.chroma_path)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "l2"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_batch(texts, show_progress=True)

        ids = [_safe_id(c.source, c.chunk_index) for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.to_chroma_metadata() for c in chunks]

        # ChromaDB upsert handles duplicates (replaces existing)
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(self, query_text: str, top_k: int = 5) -> dict:
        query_embedding = self.embedder.embed(query_text)
        result = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count()) if self.collection.count() > 0 else top_k,
            include=["documents", "metadatas", "distances"],
        )

        return {
            "ids": result["ids"][0] if result["ids"] else [],
            "documents": result["documents"][0] if result["documents"] else [],
            "metadatas": result["metadatas"][0] if result["metadatas"] else [],
            "distances": result["distances"][0] if result["distances"] else [],
        }

    def count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> list[str]:
        result = self.collection.get(include=["metadatas"])
        sources: set[str] = set()
        for meta in result.get("metadatas", []) or []:
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)

    def clear(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "l2"},
        )

    def list_collections(self) -> list[str]:
        return [c.name for c in self.client.list_collections()]
