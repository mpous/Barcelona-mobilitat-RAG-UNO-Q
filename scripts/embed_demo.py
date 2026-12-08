#!/usr/bin/env python3
"""
What an embedding model does: turn sentences into vectors whose
dot product measures how close their meanings are.
Needs llama-server with an embedding model on port 8082.

Adapted from Marcelo Rovai's RAG_Edge (GPL-3.0). Sentences in Catalan,
about mobility in Barcelona, plus one that has nothing to do with it.
"""
import requests

EMBED_URL = "http://127.0.0.1:8082/v1/embeddings"

sentences = [
    "Els patinets elèctrics no poden circular per la vorera.",
    "Un vehicle de mobilitat personal ha d'anar per la calçada o pel carril bici.",
    "Cal aparcar el patinet en un lloc habilitat i ancorat.",
    "L'Arduino UNO Q té un processador Qualcomm de quatre nuclis.",
]

r = requests.post(EMBED_URL, json={"input": sentences}, timeout=60)
r.raise_for_status()
vectors = [d["embedding"] for d in r.json()["data"]]
print(f"{len(vectors)} vectors of {len(vectors[0])} numbers each")
print("first 5 numbers of sentence 1:", [round(x, 3) for x in vectors[0][:5]])


# llama-server returns unit-length vectors, so the dot product
# is the cosine similarity: 1 = same direction, 0 = unrelated.
def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


print("\nCosine similarity:")
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        print(f"  {cosine(vectors[i], vectors[j]):.2f}  [{i + 1}] vs [{j + 1}]")
print("\nExpected: 1-2 and 1-3 high (same topic), anything with 4 low.")
print("If every score is almost the same, the embedding model is broken (README, section 10).")
