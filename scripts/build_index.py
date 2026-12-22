"""Convenience wrapper: build indexes from the default data dir.

    python -m scripts.build_index
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.index import build_local_index  # noqa: E402
from src.rag.ingest import ingest_dir  # noqa: E402


def main() -> None:
    chunks = ingest_dir()
    print(f"Ingested {len(chunks)} chunks")
    build_local_index(chunks)
    print("Indexes built.")


if __name__ == "__main__":
    main()
