#!/usr/bin/env python3
"""
Build a persistent RAG index from the text of a Barcelona municipal ordinance.

  pdftotext ocvv_2025.pdf ocvv_2025.txt
  python3 build_index.py ~/rag/docs/ocvv_2025.txt --show     # check sections first
  python3 build_index.py ~/rag/docs/ocvv_2025.txt

Pipeline: clean the text -> split into articles -> chunk ->
embed with llama-server (--embedding, port 8082) -> store in SQLite.
Only the standard library and `requests` are needed.

Adapted from Marcelo Rovai's RAG_Edge (GPL-3.0):
  https://github.com/Mjrovai/ARDUINO-UNO-Q/tree/main/RAG_Edge
Changes: cleaning and section rules for Catalan municipal ordinances
(articles, amendment items "Un.-", "Dos.-", dispositions), headers found
by repetition instead of a fixed string, EmbeddingGemma as default model,
shorter chunks to keep the prompt (and the wait) small.
"""
import argparse
import collections
import re
import sqlite3
import sys
import time
from array import array

import requests

EMBED_URL = "http://127.0.0.1:8082/v1/embeddings"

# Some embedding models were trained with a prefix on each side.
# The same table lives in ask_mobilitat.py, so both scripts agree.
PREFIXES = {
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
    "bge-small":      ("Represent this sentence for searching relevant passages: ", ""),
    "minilm":         ("", ""),
    "e5-small":       ("query: ", "passage: "),
    "nomic-embed":    ("search_query: ", "search_document: "),
}

# Embedded at build time and stored, so ask_mobilitat.py can check that the
# server it talks to is running the same embedding model.
PROBE = "Els patinets elèctrics han de circular per la calçada o pel carril bici."

ORDINALS = ("Un|Dos|Tres|Quatre|Cinc|Sis|Set|Vuit|Nou|Deu|Onze|Dotze|Tretze|Catorze|"
            "Quinze|Setze|Disset|Divuit|Dinou|Vint|Vint-i-un|Vint-i-dos|Vint-i-tres|"
            "Vint-i-quatre|Vint-i-cinc|Vint-i-sis|Vint-i-set|Vint-i-vuit|Vint-i-nou|Trenta")
SUFFIX = r"(?:\s+(?:bis|ter|quater|quinquies|sexies|septies))?"
ARTICLE_RE = re.compile(rf"^(?:Article|ARTICLE|Art\.)\s+(\d+(?:\.\d+)?{SUFFIX})\s*[.:\-–]?\s*(.*)$")
ITEM_RE = re.compile(rf"^({ORDINALS})\s*\.?\s*[-–]\s*(.*)$")
DISP_RE = re.compile(r"^(Disposici[óo]\s+(?:addicional|transit[òo]ria|derogat[òo]ria|final)"
                     r"(?:\s+\w+)?)\s*[.:\-–]?\s*(.*)$", re.IGNORECASE)
PREAMBLE_RE = re.compile(r"^(PRE[ÀA]MBUL|Pre[àa]mbul|EXPOSICI[ÓO] DE MOTIUS)\s*$")
ANNEX_RE = re.compile(r"^(Annex\s+[0-9IVX]+)\s*[.:\-–]?\s*(.*)$", re.IGNORECASE)


# ─── 1. Cleaning: undo what the PDF layout did to the text ──────────
def clean_lines(raw, verbose=False):
    pages = raw.split("\f")
    # Running headers and footers repeat on many pages: count every short line
    # once per page, and drop the ones that appear on at least a third of them.
    seen = collections.Counter()
    for page in pages:
        seen.update({l.strip() for l in page.splitlines() if 0 < len(l.strip()) < 120})
    limit = max(3, len(pages) // 3)
    repeated = {l for l, n in seen.items() if n >= limit}
    if verbose and repeated:
        print("Dropped as running header or footer:")
        for l in sorted(repeated):
            print(f"   {l[:90]}")

    lines = []
    for line in raw.replace("\f", "\n").splitlines():
        s = line.strip()
        if s in repeated:
            continue
        if re.fullmatch(r"\d{1,3}|\d{1,3}\s*/\s*\d{1,3}|[Pp]àg(?:ina|\.)?\s*\d+(?:\s*de\s*\d+)?", s):
            continue                                  # page numbers
        if re.match(r"^(CSV|Codi Segur de Verificació|https?://|www\.)", s):
            continue                                  # verification codes and links
        if re.fullmatch(r"[A-Za-zÀ-ÿ]{1,2}", s):
            continue                                  # vertical side text, one letter per line
        if re.fullmatch(r"\(\s*\.\.\.\s*\)|\.{3,}|…", s):
            continue                                  # "(...)" = unchanged text omitted
        lines.append(s)
    return lines


def is_heading(s):
    return bool(ARTICLE_RE.match(s) or ITEM_RE.match(s) or DISP_RE.match(s)
                or PREAMBLE_RE.match(s) or ANNEX_RE.match(s))


def to_paragraphs(lines):
    """Join wrapped lines into paragraphs; keep headings on their own."""
    paras, buf = [], []

    def flush():
        if buf:
            paras.append(" ".join(buf))
            buf.clear()

    for s in lines:
        if not s:
            flush()
        elif is_heading(s):
            flush()
            paras.append(s)
        elif re.match(r"^([a-z]\)|\d+\.|[-•·])\s", s):
            flush()                                   # list items: a), 1., bullets
            buf.append(s)
        else:
            if buf and re.search(r"[A-Za-zÀ-ÿ]-$", buf[-1]):
                buf[-1] = buf[-1][:-1] + s            # re-join hyphenated words
            else:
                buf.append(s)
    flush()
    return [re.sub(r"\s+", " ", p).replace("• ", "- ") for p in paras]


# ─── 2. Structure: group paragraphs under their article ────────────
def split_sections(paras):
    sections = []
    current = {"id": "Inici", "title": "", "paras": []}
    awaiting_title = False
    for p in paras:
        m_art, m_item = ARTICLE_RE.match(p), ITEM_RE.match(p)
        m_disp, m_pre, m_annex = DISP_RE.match(p), PREAMBLE_RE.match(p), ANNEX_RE.match(p)
        if m_art or m_item or m_disp or m_pre or m_annex:
            sections.append(current)
            if m_art:
                sec_id, rest = f"Art. {m_art.group(1)}", m_art.group(2)
            elif m_item:
                sec_id, rest = f"Modificació {m_item.group(1)}", m_item.group(2)
            elif m_disp:
                sec_id, rest = m_disp.group(1), m_disp.group(2)
            elif m_annex:
                sec_id, rest = m_annex.group(1), m_annex.group(2)
            else:
                sec_id, rest = "Preàmbul", ""
            # A short rest is a title ("Article 14 bis. Ús dels VMP"); a long one is text.
            if rest and len(rest) < 100 and not rest.endswith((".", ":", ";")):
                current = {"id": sec_id, "title": rest, "paras": []}
                awaiting_title = False
            else:
                current = {"id": sec_id, "title": "", "paras": [rest] if rest else []}
                awaiting_title = not rest
            continue
        if awaiting_title and len(p) < 100 and not p.endswith((".", ":", ";")):
            current["title"] = p                      # title on the line after "Article 14"
            awaiting_title = False
            continue
        awaiting_title = False
        current["paras"].append(p)
    sections.append(current)
    sections = [s for s in sections if s["paras"]]

    # An amendment item ("Nou.- Es modifica l'article 14 bis, que queda redactat...")
    # is only an introduction: drop it when the article itself follows, so it does
    # not become a useless chunk. Real articles are kept, however short.
    out = []
    for i, s in enumerate(sections):
        nxt = sections[i + 1]["id"] if i + 1 < len(sections) else ""
        words = sum(len(p.split()) for p in s["paras"]) + len(s["title"].split())
        if s["id"].startswith("Modificació") and words < 40 and nxt.startswith("Art."):
            continue
        out.append(s)
    return out


def page_sections(raw):
    """Fallback when no article headings are found: one section per page."""
    out = []
    for n, page in enumerate(raw.split("\f"), 1):
        paras = to_paragraphs(clean_lines(page))
        if paras:
            out.append({"id": f"p. {n}", "title": "", "paras": paras})
    return out


# ─── 3. Chunking: pack paragraphs up to max_words, with overlap ─────
def chunk_section(sec, max_words, overlap_words):
    words_of = lambda t: len(t.split())
    chunks, buf = [], []
    for p in sec["paras"]:
        if buf and sum(map(words_of, buf)) + words_of(p) > max_words:
            chunks.append(" ".join(buf))
            tail = " ".join(buf).split()[-overlap_words:] if overlap_words else []
            buf = [" ".join(tail)] if tail else []
        while words_of(p) > max_words:                # one very long paragraph
            w = p.split()
            chunks.append(" ".join(buf + [" ".join(w[:max_words])]))
            buf, p = [], " ".join(w[max_words - overlap_words:])
        buf.append(p)
    if buf:
        chunks.append(" ".join(buf))
    return chunks


# ─── 4. Embedding: one HTTP call per batch of chunks ────────────────
def embed(texts, session):
    r = session.post(EMBED_URL, json={"input": texts}, timeout=600)
    r.raise_for_status()
    data = r.json()
    vecs = [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
    return vecs, data["usage"]["prompt_tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("textfiles", nargs="+", help="one or more .txt files from pdftotext")
    ap.add_argument("--db", default="mobilitat.db")
    ap.add_argument("--model", default="embeddinggemma", choices=PREFIXES)
    ap.add_argument("--max-words", type=int, default=120)
    ap.add_argument("--overlap", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--show", action="store_true",
                    help="print the sections found and exit, without embedding")
    args = ap.parse_args()

    rows = []
    for path in args.textfiles:
        raw = open(path, encoding="utf-8").read()
        sections = split_sections(to_paragraphs(clean_lines(raw, verbose=args.show)))
        if len(sections) < 3:
            print(f"{path}: fewer than 3 articles found, splitting by page instead")
            sections = page_sections(raw)
        source = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if args.show:
            print(f"\n{path}: {len(sections)} sections")
            for s in sections:
                words = sum(len(p.split()) for p in s["paras"])
                print(f"  {s['id']:<26} {s['title'][:60]:<60} {words:>5} words")
            continue
        for sec in sections:
            header = f"{sec['id']} · {sec['title']}" if sec["title"] else sec["id"]
            for text in chunk_section(sec, args.max_words, args.overlap):
                # Contextual header: the article travels with the chunk,
                # so a chunk that says "aquests vehicles" still knows its topic.
                rows.append((sec["id"], sec["title"], f"[{source}] {header}\n{text}"))
    if args.show:
        return

    print(f"{len(rows)} chunks (max {args.max_words} words, overlap {args.overlap})")
    db = sqlite3.connect(args.db)
    db.executescript("""
        DROP TABLE IF EXISTS chunks;
        DROP TABLE IF EXISTS chunks_fts;
        DROP TABLE IF EXISTS meta;
        CREATE TABLE chunks (id INTEGER PRIMARY KEY, section TEXT, title TEXT,
                             text TEXT, n_tokens INTEGER, emb BLOB);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks',
                                                   content_rowid='id');
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
    """)

    doc_prefix = PREFIXES[args.model][1]
    session = requests.Session()
    t0, total_tokens, vecs = time.perf_counter(), 0, []
    for i in range(0, len(rows), args.batch):
        batch = rows[i:i + args.batch]
        vecs, n_tok = embed([doc_prefix + r[2] for r in batch], session)
        total_tokens += n_tok
        for (sec_id, title, text), vec in zip(batch, vecs):
            db.execute("INSERT INTO chunks (section, title, text, n_tokens, emb) "
                       "VALUES (?, ?, ?, ?, ?)",
                       (sec_id, title, text, len(text.split()),
                        array("f", vec).tobytes()))
        done = min(i + args.batch, len(rows))
        rate = done / (time.perf_counter() - t0)
        print(f"\r  embedded {done}/{len(rows)} chunks ({rate:.1f} chunks/s)",
              end="", flush=True)
    elapsed = time.perf_counter() - t0
    db.execute("INSERT INTO chunks_fts (chunks_fts) VALUES ('rebuild')")
    probe = embed([PROBE], session)[0][0]
    db.executemany("INSERT INTO meta VALUES (?, ?)",
                   [("model", args.model), ("dim", str(len(vecs[0]))),
                    ("max_words", str(args.max_words)),
                    ("probe", array("f", probe).tobytes().hex())])
    db.commit()
    print(f"\nIndexed {len(rows)} chunks, {total_tokens} tokens in {elapsed:.0f} s "
          f"({total_tokens / elapsed:.0f} tokens/s) -> {args.db}")


if __name__ == "__main__":
    sys.exit(main())
