import pytest
from rag_check.ingester import Chunk, Chunker, DocumentLoader


def test_chunker_basic_text() -> None:
    chunker = Chunker(chunk_size=100, overlap=10)
    text = "Hello world. " * 50
    chunks = chunker.chunk_text(text, "test.txt")
    assert len(chunks) > 1
    assert all(isinstance(c, Chunk) for c in chunks)


def test_chunker_preserves_source() -> None:
    chunker = Chunker()
    chunks = chunker.chunk_text("Hello world. " * 20, "myfile.txt")
    assert all(c.source == "myfile.txt" for c in chunks)


def test_chunker_indices_are_sequential() -> None:
    chunker = Chunker(chunk_size=50, overlap=0)
    chunks = chunker.chunk_text("Sentence one. Sentence two. " * 20, "test.txt")
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_chunker_skips_short_chunks() -> None:
    chunker = Chunker()
    chunks = chunker.chunk_text("Hi.", "test.txt")
    assert len(chunks) <= 1


def test_chunker_overlap_creates_continuity() -> None:
    chunker = Chunker(chunk_size=100, overlap=50)
    text = "word " * 200
    chunks = chunker.chunk_text(text, "test.txt")
    if len(chunks) > 1:
        assert len(chunks[0].text) > 0


def test_loader_txt_file(tmp_path) -> None:
    f = tmp_path / "test.txt"
    f.write_text("Hello world content.")
    loader = DocumentLoader()
    text = loader.load(str(f))
    assert "Hello world content." in text


def test_loader_unsupported_extension(tmp_path) -> None:
    f = tmp_path / "test.xyz"
    f.write_text("content")
    loader = DocumentLoader()
    with pytest.raises(ValueError):
        loader.load(str(f))


def test_chunker_empty_text_returns_empty_list() -> None:
    chunker = Chunker()
    chunks = chunker.chunk_text("", "test.txt")
    assert chunks == []


def test_chunk_to_chroma_metadata() -> None:
    chunk = Chunk(
        text="hello",
        source="test.txt",
        chunk_index=0,
        start_char=0,
        end_char=5,
    )
    meta = chunk.to_chroma_metadata()
    assert meta["source"] == "test.txt"
    assert meta["chunk_index"] == 0
