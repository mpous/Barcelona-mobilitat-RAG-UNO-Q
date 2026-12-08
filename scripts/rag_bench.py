#!/usr/bin/env python3
"""
End-to-end latency of RAG on the UNO Q for different top-k values.

  python3 rag_bench.py --db mobilitat.db --k 1 2 3 --cold

For each k, asks the same three questions and reports the prompt size
(all tokens, and the part not served from llama-server's prompt cache),
the time to the first answer token, and the total time.

Adapted from Marcelo Rovai's RAG_Edge (GPL-3.0), with Catalan questions.
"""
import argparse
import contextlib
import io
import statistics

from ask_mobilitat import Index, SYSTEM, build_context, generate, retrieve

QUESTIONS = [
    "On es pot estacionar un patinet elèctric?",
    "Quina edat mínima cal per conduir un patinet elèctric?",
    "Puc circular amb patinet per la vorera?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="mobilitat.db")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--mode", default="vector")
    ap.add_argument("--cold", action="store_true",
                    help="disable llama-server's prompt cache (every token is processed)")
    args = ap.parse_args()

    index = Index(args.db)
    print(f"{args.db}: {len(index.rows)} chunks")
    print(f"{'k':>3} {'prompt tok':>10} {'processed':>9} {'1st token s':>11} {'total s':>8}")
    # Warm-up: the first request also caches the system prompt.
    with contextlib.redirect_stdout(io.StringIO()):
        generate([{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": "Hola"}], max_tokens=1)
    for k in args.k:
        rows = []
        for q in QUESTIONS:
            hits, _, _ = retrieve(q, index, k=k, mode=args.mode)
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Fragments:\n{build_context(index, hits)}"
                                                    f"\n\nPregunta: {q}"}]
            with contextlib.redirect_stdout(io.StringIO()):
                _, ttft, total, tm = generate(messages, max_tokens=120,
                                              cache_prompt=not args.cold)
            rows.append((tm["prompt_n"] + tm.get("cache_n", 0), tm["prompt_n"], ttft, total))
        mean = lambda i: statistics.mean(r[i] for r in rows)
        print(f"{k:>3} {mean(0):>10.0f} {mean(1):>9.0f} {mean(2):>11.1f} {mean(3):>8.1f}")


if __name__ == "__main__":
    main()
