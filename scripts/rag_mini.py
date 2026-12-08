#!/usr/bin/env python3
"""
A minimal RAG: a list of facts, an embedding model, a dot product,
and a small language model. No database, no framework.

  python3 rag_mini.py "Puc anar amb patinet elèctric per la vorera?"
  python3 rag_mini.py --no-rag "Puc anar amb patinet elèctric per la vorera?"

Needs llama-server twice: the SLM on port 8081 and an embedding
model on port 8082.

Adapted from Marcelo Rovai's RAG_Edge (GPL-3.0): the dengue facts are
replaced by facts about e-scooters (VMP) in Barcelona.

TEACHER: these facts summarise the 2025 amendment of the Ordenança de
circulació de vianants i de vehicles and the city's leaflet "Nova normativa
de mobilitat". Check each one against the official text before class.
"""
import sys
import time

import requests

CHAT_URL = "http://127.0.0.1:8081/v1/chat/completions"
EMBED_URL = "http://127.0.0.1:8082/v1/embeddings"
MODEL = "qwen3.5-0.8b"
# EmbeddingGemma expects a task prefix on queries and on documents.
QUERY_PREFIX = "task: search result | query: "
DOC_PREFIX = "title: none | text: "

# ─── The knowledge base: one fact per entry, so each entry is a chunk ──
FACTS = [
    "A Barcelona, els vehicles de mobilitat personal (VMP), com els patinets elèctrics, "
    "no poden circular per les voreres, les zones de vianants ni els túnels urbans, "
    "llevat de les excepcions que fixi un decret d'Alcaldia.",
    "La velocitat màxima d'un patinet elèctric (VMP) és de 25 km/h.",
    "En parcs i en espais compartits amb vianants on estigui permès, els VMP no poden "
    "superar els 10 km/h.",
    "L'edat mínima per conduir un patinet elèctric (VMP) és de 16 anys. "
    "L'ús per part de menors de 16 anys es sanciona amb 200 euros.",
    "És obligatori portar casc homologat per conduir un patinet elèctric (VMP).",
    "Per conduir un VMP la taxa d'alcohol permesa és zero i és prohibit haver consumit "
    "drogues. La sanció és de 500 euros.",
    "Quan hi ha una aglomeració de vianants, cal baixar del patinet o de la bicicleta. "
    "No fer-ho es sanciona amb 100 euros.",
    "Els propietaris i les empreses de lloguer de VMP d'ús públic han de tenir una "
    "assegurança de responsabilitat civil.",
    "Els patinets elèctrics d'ús personal només es poden estacionar als llocs habilitats "
    "per fer-ho i hi han d'estar ancorats.",
    "No es pot deixar un patinet elèctric estacionat al mateix lloc més de vuit dies "
    "consecutius.",
    "Les infraccions de bicicletes i VMP es classifiquen en lleus (fins a 100 euros), "
    "greus (fins a 200 euros) i molt greus (fins a 500 euros).",
    "Els patins, els patinets i els monopatins sense motor, impulsats només per la força "
    "muscular, s'han d'adaptar a la velocitat dels vianants.",
    # Two facts about other topics, so that retrieval has to choose.
    "La Zona de Baixes Emissions de Barcelona restringeix l'accés dels vehicles més "
    "contaminants.",
    "L'Arduino UNO Q combina un processador Qualcomm amb Linux i un microcontrolador STM32.",
]

session = requests.Session()


def embed(texts):
    r = session.post(EMBED_URL, json={"input": texts}, timeout=120)
    r.raise_for_status()
    return [d["embedding"] for d in r.json()["data"]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def chat(messages):
    r = session.post(CHAT_URL, json={
        "model": MODEL, "messages": messages, "max_tokens": 150,
        "temperature": 0.3, "top_p": 0.8, "presence_penalty": 1.5}, timeout=600)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"].strip(), data["timings"]


# ─── Step 1: index the facts once (embed every chunk) ───────────────
t0 = time.perf_counter()
FACT_VECTORS = embed([DOC_PREFIX + f for f in FACTS])
print(f"Indexed {len(FACTS)} facts in {time.perf_counter() - t0:.1f} s\n")


def rag(question, k=3):
    # Step 2: embed the question with the same model
    t0 = time.perf_counter()
    q = embed([QUERY_PREFIX + question])[0]
    # Step 3: retrieve the k most similar facts
    ranked = sorted(zip(FACTS, FACT_VECTORS), key=lambda fv: dot(q, fv[1]), reverse=True)
    context = [f for f, _ in ranked[:k]]
    t_retrieve = time.perf_counter() - t0
    for f, v in ranked[:k]:
        print(f"  {dot(q, v):.2f}  {f[:70]}...")

    # Step 4: augment the prompt with the retrieved facts
    messages = [
        {"role": "system", "content": "Respon en català, en un màxim de tres frases, "
                                      "fent servir només els fets proporcionats. Si no "
                                      "contenen la resposta, digues que no ho saps."},
        {"role": "user", "content": "Fets:\n- " + "\n- ".join(context)
                                    + f"\n\nPregunta: {question}"},
    ]
    # Step 5: generate
    answer, tm = chat(messages)
    print(f"\n{answer}\n")
    print(f"retrieval {t_retrieve:.2f} s | prompt {tm['prompt_n']} tokens in "
          f"{tm['prompt_ms'] / 1000:.1f} s | answer {tm['predicted_n']} tokens in "
          f"{tm['predicted_ms'] / 1000:.1f} s")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--no-rag":
        answer, tm = chat([{"role": "system", "content": "Respon en català, breument."},
                           {"role": "user", "content": " ".join(args[1:])}])
        print(f"{answer}\n\nprompt {tm['prompt_n']} tokens, answer {tm['predicted_n']} "
              f"tokens in {(tm['prompt_ms'] + tm['predicted_ms']) / 1000:.1f} s")
    else:
        rag(" ".join(args) or "Puc anar amb patinet elèctric per la vorera?")
