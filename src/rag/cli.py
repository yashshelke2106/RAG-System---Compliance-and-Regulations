"""Command-line interface: ingest/build the index and query it.

    python -m src.rag.cli build
    python -m src.rag.cli ask "What triggers enhanced due diligence?"
"""
from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel

from .config import settings

app = typer.Typer(add_completion=False, help="Compliance RAG assistant CLI.")
console = Console()


@app.command()
def build(data_dir: str = typer.Option(None, help="Folder of PDFs to ingest.")) -> None:
    """Ingest PDFs and build the FAISS + BM25 indexes."""
    from pathlib import Path
    from .ingest import ingest_dir
    from .vector_store import FaissStore
    from .bm25_store import BM25Store

    dd = Path(data_dir) if data_dir else settings.data_dir
    console.print(f"[bold]Ingesting[/bold] PDFs from {dd} ...")
    chunks = ingest_dir(dd)
    console.print(f"  -> {len(chunks)} chunks")

    console.print("Building FAISS dense index ...")
    fs = FaissStore()
    fs.build(chunks)
    fs.save()

    console.print("Building BM25 lexical index ...")
    bs = BM25Store()
    bs.build(chunks)
    bs.save()

    console.print(f"[green]Done.[/green] Indexes saved to {settings.index_dir}")


@app.command()
def ask(
    question: str,
    top_k: int = typer.Option(None, help="Passages to rerank."),
    role: list[str] = typer.Option(None, help="Ask as these roles (default: admin, sees all)."),
) -> None:
    """Ask a question against the built corpus."""
    from .access import SYSTEM, Principal
    from .pipeline import RAGPipeline

    principal = Principal("cli", frozenset(role)) if role else SYSTEM
    pipeline = RAGPipeline()
    ans = pipeline.answer(question, top_k=top_k, principal=principal)

    style = "yellow" if ans.refused else "green"
    title = f"Answer (top_score={ans.top_score:.3f}"
    title += f", refused: {ans.refusal_reason})" if ans.refused else f", citations: {ans.citation_report.status})"
    console.print(Panel(ans.answer, title=title, border_style=style))
    if ans.citations:
        console.print("[bold]Sources:[/bold]")
        for c in ans.citations:
            console.print(f"  {c.marker} {c.source}")
            console.print(f"      [dim]{c.snippet}[/dim]")
    lat = ans.latency_ms
    console.print(
        f"[dim]{ans.request_id} | total {lat.get('total', 0):.0f} ms "
        f"(rerank {lat.get('rerank', 0):.0f}, generate {lat.get('generate', 0):.0f}) | "
        f"tokens {ans.usage.input_tokens}/{ans.usage.output_tokens} | cost {ans.usage.cost_usd}[/dim]"
    )


@app.command()
def stats() -> None:
    """Summarize the query log: p50/p95 latency per stage, refusals, tokens, cost."""
    import json
    from .observability import QueryLogger, summarize

    console.print_json(json.dumps(summarize(QueryLogger().read())))


@app.command("add-user")
def add_user(user_id: str, roles: list[str] = typer.Option(..., "--role")) -> None:
    """Create an API key for a user (stored hashed in config/users.json); prints the key once."""
    import json
    import secrets
    from .access import hash_key

    path = settings.users_file
    data = json.loads(path.read_text()) if path.exists() else {"users": {}}
    key = "crag_" + secrets.token_urlsafe(24)
    data["users"][hash_key(key)] = {"user_id": user_id, "roles": list(roles)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    console.print(f"API key for {user_id} (shown once): [bold]{key}[/bold]")


if __name__ == "__main__":
    app()
