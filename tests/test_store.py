import uuid
from pathlib import Path

import pytest

from rag_check.ingester import Chunk
from rag_check.store import VectorStore

# Use project-local path to avoid Windows file lock issues with temp dirs
TEST_CHROMA_ROOT = Path(__file__).parent / ".chroma_test"


@pytest.fixture
def temp_chroma_path() -> str:
    path = TEST_CHROMA_ROOT / str(uuid.uuid4())
    path.mkdir(parents=True, exist_ok=True)
    yield str(path)


@pytest.fixture
def store(temp_chroma_path: str) -> VectorStore:
    return VectorStore(
        collection_name="test_collection",
        chroma_path=temp_chroma_path,
    )


def test_add_chunks_and_count(store: VectorStore) -> None:
    chunks = [
        Chunk("First chunk content.", "doc.txt", 0, 0, 20),
        Chunk("Second chunk content.", "doc.txt", 1, 20, 42),
    ]
    added = store.add_chunks(chunks)
    assert added == 2
    assert store.count() == 2


def test_query_returns_results(store: VectorStore) -> None:
    chunks = [
        Chunk("Python programming language.", "doc.txt", 0, 0, 28),
        Chunk("Machine learning with scikit-learn.", "doc.txt", 1, 28, 60),
    ]
    store.add_chunks(chunks)
    result = store.query("python programming", top_k=2)
    assert "documents" in result
    assert "distances" in result
    assert len(result["documents"]) >= 1


def test_list_sources(store: VectorStore) -> None:
    chunks = [
        Chunk("Content A.", "file1.txt", 0, 0, 10),
        Chunk("Content B.", "file1.txt", 1, 10, 20),
        Chunk("Content C.", "file2.txt", 0, 0, 10),
    ]
    store.add_chunks(chunks)
    sources = store.list_sources()
    assert "file1.txt" in sources
    assert "file2.txt" in sources
    assert len(sources) == 2


def test_clear(store: VectorStore) -> None:
    chunks = [Chunk("Content.", "doc.txt", 0, 0, 8)]
    store.add_chunks(chunks)
    assert store.count() == 1
    store.clear()
    assert store.count() == 0


def test_list_collections(store: VectorStore) -> None:
    colls = store.list_collections()
    assert "test_collection" in colls
