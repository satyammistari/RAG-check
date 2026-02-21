import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from rag_check.config import config
from rag_check.ingester import Chunk, ingest as run_ingest
from rag_check.reporter import Reporter
from rag_check.scorer import ScoredChunk, distance_to_score, score_chunks
from rag_check.store import VectorStore

app = typer.Typer(
    name="rag-check",
    help="Debug and evaluate RAG pipeline retrieval quality from your terminal.",
    add_completion=False,
)

console = Console()

# Supported file extensions for ingestion
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".py", ".go", ".rs", ".js", ".ts"}


def _collect_files(path: str, recursive: bool) -> list[Path]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {path}")
    if p.is_file():
        return [p] if p.suffix.lower() in SUPPORTED_EXTENSIONS else []
    files = []
    pattern = "**/*" if recursive else "*"
    for f in p.glob(pattern):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(f)
    return sorted(files)


def _chroma_result_to_chunks(result: dict) -> list[Chunk]:
    chunks = []
    docs = result.get("documents", []) or []
    metas = result.get("metadatas", []) or []
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        meta = meta or {}
        chunk = Chunk(
            text=doc,
            source=meta.get("source", "unknown"),
            chunk_index=meta.get("chunk_index", i),
            start_char=meta.get("start_char", 0),
            end_char=meta.get("end_char", len(doc)),
        )
        chunks.append(chunk)
    return chunks


@app.command("ingest")
def ingest_cmd(
    path: str = typer.Argument(..., help="Path to file or directory to ingest"),
    collection: str = typer.Option("default", "--collection", "-c", help="ChromaDB collection name"),
    chunk_size: int = typer.Option(512, "--chunk-size", help="Approximate chunk size in characters"),
    overlap: int = typer.Option(50, "--overlap", help="Character overlap between chunks"),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Recursively ingest directory"),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colored output"),
) -> None:
    """Ingest a document or directory into the vector store."""
    try:
        files = _collect_files(path, recursive)
    except FileNotFoundError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

    if not files:
        console.print(
            f"[red]Error: No supported files found at {path}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}[/red]"
        )
        raise typer.Exit(1)

    store = VectorStore(collection_name=collection)
    reporter = Reporter(no_color=no_color)
    total_chunks = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        for f in files:
            task = progress.add_task(f"Ingesting {f.name}...", total=None)
            try:
                chunks = run_ingest(
                    str(f),
                    chunk_size=chunk_size,
                    overlap=overlap,
                    source_name=f.name,
                )
                store.add_chunks(chunks)
                total_chunks += len(chunks)
                reporter.print_ingest_summary(
                    source=f.name,
                    num_chunks=len(chunks),
                    collection=collection,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    chroma_path=store.chroma_path,
                )
            except Exception as e:
                console.print(f"[red]Error ingesting {f}: {e}[/red]")
                raise typer.Exit(1)
            progress.remove_task(task)


@app.command()
def query(
    query_text: str = typer.Argument(..., help="Query string to search for"),
    collection: str = typer.Option("default", "--collection", "-c"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results to return"),
    threshold: float = typer.Option(0.5, "--threshold", "-t", help="Relevance threshold (0.0-1.0)"),
    output_format: str = typer.Option("pretty", "--format", "-f", help="Output format: pretty, json, table"),
    no_color: bool = typer.Option(False, "--no-color"),
) -> None:
    """Query the vector store and show scored results."""
    store = VectorStore(collection_name=collection)
    if store.count() == 0:
        console.print(
            "[red]Error: Collection is empty. Ingest documents first with "
            "rag-check ingest <path>[/red]"
        )
        raise typer.Exit(1)

    result = store.query(query_text=query_text, top_k=top_k)
    chunks = _chroma_result_to_chunks(result)
    distances = result.get("distances", []) or []

    scored = score_chunks(
        query_embedding=store.embedder.embed(query_text),
        chunk_embeddings=[],
        chunks=chunks,
        distances=distances,
    )

    if output_format == "json":
        out = []
        for sc in scored:
            out.append({
                "rank": sc.rank,
                "score": sc.relevance_score,
                "source": sc.chunk.source,
                "chunk_index": sc.chunk.chunk_index,
                "text": sc.chunk.text[:500],
            })
        print(json.dumps(out, indent=2))
    elif output_format == "table":
        table = Table()
        table.add_column("Rank")
        table.add_column("Score")
        table.add_column("Source")
        table.add_column("Preview")
        for sc in scored:
            table.add_row(
                str(sc.rank),
                f"{sc.relevance_score:.3f}",
                sc.chunk.source,
                sc.chunk.text[:100] + "..." if len(sc.chunk.text) > 100 else sc.chunk.text,
            )
        console.print(table)
    else:
        reporter = Reporter(no_color=no_color)
        reporter.print_query_results(
            query=query_text,
            results=scored,
            collection=collection,
            model=config.embedding_model,
            top_k=top_k,
            threshold=threshold,
        )


@app.command("eval")
def eval_cmd(
    queries_file: str = typer.Option(..., "--queries", "-q", help="Path to file with one query per line"),
    collection: str = typer.Option("default", "--collection", "-c"),
    threshold: float = typer.Option(0.70, "--threshold", "-t"),
    ci: bool = typer.Option(False, "--ci", help="Exit 1 if average score below threshold"),
    no_color: bool = typer.Option(False, "--no-color"),
) -> None:
    """Batch evaluate retrieval quality across multiple queries."""
    qpath = Path(queries_file)
    if not qpath.exists():
        console.print(f"[red]Error: Queries file not found: {queries_file}[/red]")
        raise typer.Exit(1)

    lines = qpath.read_text(encoding="utf-8").strip().splitlines()
    queries = []
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#"):
            queries.append(line)

    if not queries:
        console.print("[red]Error: No queries found in file.[/red]")
        raise typer.Exit(1)

    store = VectorStore(collection_name=collection)
    if store.count() == 0:
        console.print("[red]Error: Collection is empty. Ingest documents first.[/red]")
        raise typer.Exit(1)

    results = []
    for q in queries:
        r = store.query(query_text=q, top_k=1)
        chunks = _chroma_result_to_chunks(r)
        distances = r.get("distances", []) or []
        score = 0.0
        if chunks and distances:
            score = distance_to_score(float(distances[0]))
        results.append({"query": q, "score": score})

    reporter = Reporter(no_color=no_color, ci_mode=ci)
    reporter.print_eval_results(results, threshold=threshold, ci_mode=ci)

    if ci:
        avg = sum(r["score"] for r in results) / len(results)
        if avg < threshold:
            raise typer.Exit(1)


@app.command(name="list")
def list_cmd(
    collection: str = typer.Option("default", "--collection", "-c"),
    show_chunks: bool = typer.Option(False, "--show-chunks"),
    no_color: bool = typer.Option(False, "--no-color"),
) -> None:
    """List collections and ingested sources."""
    store = VectorStore(collection_name=collection)
    collections = store.list_collections()
    sources = store.list_sources()
    total = store.count()

    reporter = Reporter(no_color=no_color)
    reporter.print_list(
        collections=collections,
        current_collection=collection,
        sources=sources,
        total_chunks=total,
    )


@app.command()
def clear(
    collection: str = typer.Option("default", "--collection", "-c"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
    no_color: bool = typer.Option(False, "--no-color"),
) -> None:
    """Clear all documents from a collection."""
    if not yes:
        typer.confirm(
            f"Clear all documents from collection '{collection}'?",
            abort=True,
        )
    store = VectorStore(collection_name=collection)
    store.clear()
    console.print(f"[green]Collection '{collection}' cleared.[/green]")


if __name__ == "__main__":
    app()
