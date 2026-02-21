from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_check.scorer import ScoredChunk


class Reporter:
    def __init__(self, no_color: bool = False, ci_mode: bool = False) -> None:
        self.console = Console(no_color=no_color or ci_mode)
        self.ci_mode = ci_mode
        self._ascii_only = no_color or ci_mode  # Avoid Unicode on Windows/CI

    def print_ingest_summary(
        self,
        source: str,
        num_chunks: int,
        collection: str,
        chunk_size: int,
        overlap: int,
        chroma_path: str,
    ) -> None:
        content = (
            f"[bold]Source:[/bold] {source}\n"
            f"[bold]Chunks created:[/bold] {num_chunks}\n"
            f"[bold]Collection:[/bold] {collection}\n"
            f"[bold]Chunk size:[/bold] {chunk_size} | [bold]Overlap:[/bold] {overlap}\n"
            f"[bold]Storage path:[/bold] {chroma_path}"
        )
        title = "[green][OK] Ingest complete[/green]" if self._ascii_only else "[green]✓ Ingest complete[/green]"
        self.console.print(Panel(content, title=title, border_style="green"))

    def print_query_results(
        self,
        query: str,
        results: list[ScoredChunk],
        collection: str,
        model: str,
        top_k: int,
        threshold: float,
    ) -> None:
        self.console.print(f"\n[bold]Query:[/bold] {query}")
        self.console.print(
            f"[dim]Collection: {collection} | Model: {model} | Top-K: {top_k}[/dim]\n"
        )

        for sc in results:
            bar = self.make_score_bar(sc.relevance_score)
            preview = sc.chunk.text[:200] + ("..." if len(sc.chunk.text) > 200 else "")
            self.console.print(f"[bold]Rank {sc.rank}[/bold]  {bar} {sc.relevance_score:.2f}")
            self.console.print(f"  {preview}")
            self.console.print(
                f"  [dim]Source: {sc.chunk.source} | Chunk #{sc.chunk.chunk_index}[/dim]"
            )
            if sc.relevance_score < threshold:
                msg = "  [red][!] Below threshold - likely irrelevant[/red]" if self._ascii_only else "  [red]⚠ Below threshold — likely irrelevant[/red]"
                self.console.print(msg)
            self.console.print()

    def print_eval_results(
        self,
        results: list[dict],
        threshold: float,
        ci_mode: bool = False,
    ) -> None:
        table = Table(title="Evaluation Results")
        table.add_column("Query", style="cyan")
        table.add_column("Top-1 Score", justify="right")
        table.add_column("Status", justify="center")

        for r in results:
            query = r.get("query", "")
            score = r.get("score", 0.0)
            pass_str = "[green][PASS][/green]" if self._ascii_only else "[green]✓ PASS[/green]"
            fail_str = "[red][FAIL][/red]" if self._ascii_only else "[red]✗ FAIL[/red]"
            status = pass_str if score >= threshold else fail_str
            table.add_row(query[:50] + ("..." if len(query) > 50 else ""), f"{score:.3f}", status)

        self.console.print(table)

        scores = [r["score"] for r in results]
        avg = sum(scores) / len(scores) if scores else 0.0
        passed = sum(1 for s in scores if s >= threshold)
        total = len(scores)

        self.console.print(f"\n[bold]Average score:[/bold] {avg:.3f}")
        self.console.print(f"[bold]Pass rate:[/bold] {passed}/{total}")

        if avg >= threshold:
            self.console.print("\n[bold green]PASS[/bold green]")
        else:
            self.console.print("\n[bold red]FAIL[/bold red]")

    def print_list(
        self,
        collections: list[str],
        current_collection: str,
        sources: list[str],
        total_chunks: int,
    ) -> None:
        lines = []
        lines.append("[bold]Collections:[/bold]")
        for c in collections:
            marker = "   " if c != current_collection else (" > " if self._ascii_only else " → ")
            lines.append(f"  {marker}{c}")
        lines.append("")
        lines.append(f"[bold]Current: {current_collection}[/bold]")
        lines.append(f"  Sources: {', '.join(sources) if sources else '(none)'}")
        lines.append(f"  Total chunks: {total_chunks}")

        self.console.print(Panel("\n".join(lines), title="Vector Store"))

    def make_score_bar(self, score: float) -> str:
        filled = round(score * 4)
        filled = max(0, min(4, filled))
        empty = 4 - filled
        block_f, block_e = ("#", "-") if self._ascii_only else ("█", "░")
        bar = block_f * filled + block_e * empty
        if score >= 0.8:
            return f"[green]{bar}[/green]"
        elif score >= 0.6:
            return f"[yellow]{bar}[/yellow]"
        elif score >= 0.4:
            return f"[orange3]{bar}[/orange3]"
        else:
            return f"[red]{bar}[/red]"
