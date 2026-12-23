"""One real call to the configured generator: proves the key, model and params work,
and shows tokens, cost and latency.

    OPENAI_API_KEY=sk-...  python -m scripts.check_llm
    LLM_BACKEND=anthropic  python -m scripts.check_llm
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.llm import (  # noqa: E402
    INSUFFICIENT,
    GenerationError,
    generate,
    model_name,
    resolve_backend,
    what_to_do,
)
from src.rag.schemas import Chunk, ScoredChunk  # noqa: E402

PASSAGE = ScoredChunk(Chunk("c1", "Employees must report suspicious activity to the Compliance Officer "
                            "within 24 hours of detection.", "AML-Policy.pdf", "AML Policy", "§5", 2), 0.95)


def main() -> int:
    print(f"backend={resolve_backend()} model={model_name()}")
    for q, expect in (("How quickly must suspicious activity be reported?", "24"),
                      ("What is the corporate tax rate in Ireland?", INSUFFICIENT)):
        t = time.perf_counter()
        try:
            out = generate(q, [PASSAGE])
        except GenerationError as e:
            print(f"\nFAILED ({e.reason}): {what_to_do(e.reason)}\n\nThe provider said: {e}")
            return 1
        ms = (time.perf_counter() - t) * 1000
        ok = expect in out.text
        print(f"\nQ: {q}\nA: {out.text}\n   {'OK' if ok else 'UNEXPECTED'} | {ms:.0f} ms | "
              f"tokens {out.usage.input_tokens}/{out.usage.output_tokens} | cost ${out.usage.cost_usd}")
        if not ok:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
