from dataclasses import dataclass, field
import re
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)

    def to_chroma_metadata(self) -> dict:
        return {
            "source": self.source,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            **self.metadata,
        }


class Chunker:
    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str, source: str) -> list[Chunk]:
        text = text.strip()
        if not text:
            return []

        # Split text into sentences using ". " "! " "? " as boundaries
        sentence_pattern = re.compile(r"(?<=[.!?])\s+")
        sentences = sentence_pattern.split(text)

        # Handle text with no sentence boundaries: split by whitespace into chunks
        if len(sentences) == 1 and len(sentences[0]) > self.chunk_size:
            # No sentence boundaries, split by approximate chunk_size
            chunks_raw: list[str] = []
            remaining = text
            while len(remaining) > self.chunk_size:
                # Try to break at word boundary
                break_point = remaining.rfind(" ", self.chunk_size - 50, self.chunk_size + 50)
                if break_point == -1:
                    break_point = self.chunk_size
                chunks_raw.append(remaining[:break_point].strip())
                # Overlap: include overlap chars from end at start of next
                overlap_start = max(0, break_point - self.overlap)
                remaining = remaining[overlap_start:]
            if remaining.strip():
                chunks_raw.append(remaining.strip())

            result: list[Chunk] = []
            pos = 0
            for i, chunk_text in enumerate(chunks_raw):
                if len(chunk_text.strip()) < 20:
                    continue
                start = text.find(chunk_text[:50], pos)
                if start == -1:
                    start = pos
                end = start + len(chunk_text)
                result.append(
                    Chunk(
                        text=chunk_text.strip(),
                        source=source,
                        chunk_index=len(result),
                        start_char=start,
                        end_char=end,
                    )
                )
                pos = end
            return result

        # Group sentences into chunks
        chunks_raw: list[str] = []
        current_chunk: list[str] = []
        current_length = 0
        overlap_suffix = ""

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            sent_len = len(sent) + 2  # +2 for " " between sentences

            if current_length + sent_len > self.chunk_size and current_chunk:
                chunk_text = " ".join(current_chunk).strip()
                if len(chunk_text) >= 20:
                    chunks_raw.append(chunk_text)
                overlap_suffix = chunk_text[-self.overlap :] if len(chunk_text) >= self.overlap else chunk_text
                current_chunk = [overlap_suffix, sent] if overlap_suffix else [sent]
                current_length = len(overlap_suffix) + 2 + len(sent)
            else:
                current_chunk.append(sent)
                current_length += sent_len

        if current_chunk:
            chunk_text = " ".join(current_chunk).strip()
            if len(chunk_text) >= 20:
                chunks_raw.append(chunk_text)

        result: list[Chunk] = []
        pos = 0
        for i, chunk_text in enumerate(chunks_raw):
            start = text.find(chunk_text[:50], pos)
            if start == -1:
                start = pos
            end = min(start + len(chunk_text), len(text))
            result.append(
                Chunk(
                    text=chunk_text.strip(),
                    source=source,
                    chunk_index=i,
                    start_char=start,
                    end_char=end,
                )
            )
            pos = end

        return result


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {
        ".txt",
        ".md",
        ".py",
        ".go",
        ".rs",
        ".js",
        ".ts",
        ".pdf",
    }

    def load(self, path: str) -> str:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = p.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension: {ext}. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )

        if ext == ".pdf":
            return self._load_pdf(path)
        return self._load_text(path)

    def _load_pdf(self, path: str) -> str:
        import fitz

        doc = fitz.open(path)
        try:
            pages = []
            for page in doc:
                pages.append(page.get_text())
            return "\n".join(pages)
        finally:
            doc.close()

    def _load_text(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()


def ingest(
    path: str,
    chunk_size: int = 512,
    overlap: int = 50,
    source_name: str | None = None,
) -> list[Chunk]:
    loader = DocumentLoader()
    text = loader.load(path)
    source = source_name or Path(path).name
    chunker = Chunker(chunk_size=chunk_size, overlap=overlap)
    return chunker.chunk_text(text, source)
