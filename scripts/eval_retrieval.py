#!/usr/bin/env python3
"""
Measure retrieval quality with a small hand-labeled question set.

  python3 eval_retrieval.py --db mobilitat.db --mode vector
  python3 eval_retrieval.py --db mobilitat.db --mode hybrid --verbose

Adapted from Marcelo Rovai's RAG_Edge (GPL-3.0). One change: instead of the
section number that holds the answer, each question lists words that the
right chunk must contain (accents and case ignored). That way the test works
before you know how the ordinance is numbered. Edit EXPECTED words after
running build_index.py --show, and add your own questions.

hit@k = fraction of questions whose right chunk appears in the top k.
The out-of-scope questions show where a similarity threshold should go.
No SLM is involved: only the embedding server must run.
"""
import argparse
import time
import unicodedata

from ask_mobilitat import Index, retrieve


def norm(t):
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


# (question, words that must ALL appear in the right chunk)
QUESTIONS = [
    ("Quina edat mínima cal tenir per conduir un patinet elèctric?", ["16 anys"]),
    ("És obligatori portar casc amb un patinet elèctric?", ["casc"]),
    ("Puc circular amb patinet elèctric per la vorera?", ["vorer", "vmp"]),
    ("Quina és la velocitat màxima d'un vehicle de mobilitat personal?", ["25 km"]),
    ("On es pot estacionar un patinet elèctric?", ["estaciona", "vmp"]),
    ("Quants dies pot estar aparcat un patinet al mateix lloc?", ["dies"]),
    ("Cal assegurança per als patinets de lloguer?", ["asseguran"]),
    ("Es pot conduir un patinet havent begut alcohol?", ["alcohol"]),
    ("Què he de fer si hi ha molts vianants al carrer?", ["aglomeraci"]),
    ("Quines infraccions dels VMP són molt greus?", ["molt greu"]),
    # Spanish: does the multilingual embedding model still find the passage?
    ("¿Es obligatorio llevar casco en patinete eléctrico?", ["casc"]),
]

OUT_OF_SCOPE = [
    "Com es configura la Wi-Fi de l'Arduino UNO Q?",
    "Quina és la capital de França?",
    "Quin dia passa el camió de la brossa pel meu carrer?",
    "Quant costa un bitllet senzill de metro?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="mobilitat.db")
    ap.add_argument("--mode", choices=["vector", "hybrid"], default="vector")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    index = Index(args.db)
    hits = {1: 0, 3: 0, 5: 0}
    mrr, in_scope_best, t_total = 0.0, [], 0.0
    for q, expected in QUESTIONS:
        t0 = time.perf_counter()
        results, best, _ = retrieve(q, index, k=5, mode=args.mode,
                                    use_rerank=args.rerank)
        t_total += time.perf_counter() - t0
        in_scope_best.append(best)
        texts = [norm(index.by_id[cid][3]) for _, cid in results]
        want = [norm(w) for w in expected]
        rank = next((i for i, t in enumerate(texts, 1) if all(w in t for w in want)), None)
        for k in hits:
            hits[k] += rank is not None and rank <= k
        mrr += 1 / rank if rank else 0
        if args.verbose:
            sections = [index.by_id[cid][1] for _, cid in results]
            print(f"{'ok ' if rank == 1 else rank or '-':>3} {best:.2f}  {q[:58]:58}  {sections}")

    n = len(QUESTIONS)
    print(f"{index.model:15s} {args.mode:6s} rerank={args.rerank!s:5s} "
          f"hit@1 {hits[1]}/{n}  hit@3 {hits[3]}/{n}  hit@5 {hits[5]}/{n}  "
          f"MRR {mrr / n:.2f}  ({t_total / n * 1000:.0f} ms/query)")

    out_best = [retrieve(q, index, k=1)[1] for q in OUT_OF_SCOPE]
    print(f"  best cosine, in scope: min {min(in_scope_best):.2f} "
          f"median {sorted(in_scope_best)[n // 2]:.2f} | "
          f"out of scope: {', '.join(f'{b:.2f}' for b in out_best)}")
    print("  Pick --threshold between the out-of-scope scores and the in-scope minimum.")


if __name__ == "__main__":
    main()
