#!/usr/bin/env python3
"""
Day 2 -> Day 4 cascade: turn what the camera saw into an incident report
that cites Barcelona's traffic ordinance.

  1. On Day 2, FOMO detected a scooter and the VLM answered in JSON, e.g.
       {"label": "scooter", "blocking": true, "reason": "it blocks the ramp"}
  2. Here, that JSON becomes a question for the RAG index (mobilitat.db).
  3. The SLM writes a short report in Catalan, as JSON, with the article.
  4. Optionally, the report is published by MQTT to the class broker.

  python3 cascade_from_vlm.py '{"label":"scooter","blocking":true,"reason":"blocks the ramp"}'
  python3 cascade_from_vlm.py --file event.json
  mosquitto_sub -h BROKER -t 'bcn/+/+/+/vlm' | python3 cascade_from_vlm.py --stdin \
      --mqtt-host BROKER --topic bcn/eixample/square1/cam01/incident

New in this adaptation of Marcelo Rovai's RAG_Edge (GPL-3.0).
No new Python packages: MQTT uses the mosquitto_pub command if installed
(sudo apt install -y mosquitto-clients).
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time

from ask_mobilitat import (CHAT_URL, MODEL, NOT_COVERED, Index, build_context,
                           retrieve, session)

# What the VLM saw -> what to ask the ordinance. Add your mission's labels here.
QUERIES = {
    "scooter": "On i com es pot estacionar un patinet elèctric (VMP) a la via pública, "
               "i què passa si obstaculitza la vorera o el pas de vianants?",
    "bike": "On es pot estacionar una bicicleta a la via pública i què passa si "
            "obstaculitza el pas de vianants?",
    "moped": "On poden estacionar les motos i els ciclomotors, i es pot fer a la vorera?",
    "car": "Quines normes d'estacionament i de prioritat de vianants s'apliquen als "
           "cotxes en un pas de vianants?",
}

SYSTEM = (
    "Ets un tècnic de mobilitat de l'Ajuntament de Barcelona. Amb la descripció d'una "
    "càmera i els fragments numerats de l'Ordenança de circulació de vianants i de "
    "vehicles, escriu un informe d'incidència breu en català. Fes servir NOMÉS els "
    "fragments. Si cap fragment s'hi aplica, posa \"" + NOT_COVERED + "\" a norma."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "resum": {"type": "string", "description": "Què passa, en una frase"},
        "norma": {"type": "string", "description": "Article i què diu, amb [1] o [2]"},
        "accio": {"type": "string", "description": "Què recomanes fer, en una frase"},
    },
    "required": ["resum", "norma", "accio"],
}


def report(event, index, k=2):
    label = str(event.get("label", "scooter")).lower()
    question = QUERIES.get(label, f"Quines normes s'apliquen a: {label}?")
    t0 = time.perf_counter()
    hits, best, _ = retrieve(question, index, k=k, mode="hybrid")
    t_retrieve = time.perf_counter() - t0

    seen = json.dumps(event, ensure_ascii=False)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"La càmera ha vist: {seen}\n\n"
                                            f"Fragments:\n{build_context(index, hits)}"}]
    payload = {"model": MODEL, "messages": messages, "max_tokens": 220,
               "temperature": 0.2, "top_p": 0.8,
               # llama-server turns the schema into a grammar, so the
               # small model can only produce valid JSON with these keys.
               "response_format": {"type": "json_schema",
                                   "json_schema": {"name": "informe", "schema": SCHEMA}}}
    t0 = time.perf_counter()
    r = session.post(CHAT_URL, json=payload, timeout=900)
    r.raise_for_status()
    data = r.json()
    t_slm = time.perf_counter() - t0
    text = data["choices"][0]["message"]["content"].strip()
    text = re.sub(r"^</think>\s*", "", text)           # some models leak this tag
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        out = {"resum": text, "norma": "", "accio": ""}
    out["fonts"] = [index.by_id[cid][1] for _, cid in hits]
    out["deteccio"] = event
    out["temps_s"] = {"retrieval": round(t_retrieve, 2), "slm": round(t_slm, 1)}
    return out


def publish(host, topic, payload):
    if not shutil.which("mosquitto_pub"):
        print("mosquitto_pub not found: sudo apt install -y mosquitto-clients", file=sys.stderr)
        return
    subprocess.run(["mosquitto_pub", "-h", host, "-t", topic, "-q", "1",
                    "-m", json.dumps(payload, ensure_ascii=False)], check=False)


def handle(raw, index, args):
    try:
        event = json.loads(raw)
    except json.JSONDecodeError:
        print(f"Not JSON, skipped: {raw[:80]}", file=sys.stderr)
        return
    if event.get("blocking") is False:
        print("The VLM says it is not blocking: no report.")
        return
    out = report(event, index, k=args.k)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.mqtt_host:
        publish(args.mqtt_host, args.topic, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("event", nargs="?", help="the VLM's JSON, as one argument")
    ap.add_argument("--file", help="read the VLM's JSON from a file")
    ap.add_argument("--stdin", action="store_true",
                    help="read one JSON per line, e.g. piped from mosquitto_sub")
    ap.add_argument("--db", default="mobilitat.db")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--mqtt-host")
    ap.add_argument("--topic", default="bcn/eixample/square1/cam01/incident")
    args = ap.parse_args()

    index = Index(args.db)
    if args.stdin:
        for line in sys.stdin:
            if line.strip():
                handle(line, index, args)
    elif args.file:
        handle(open(args.file, encoding="utf-8").read(), index, args)
    else:
        handle(args.event or '{"label": "scooter", "blocking": true, '
                             '"reason": "it blocks the ramp"}', index, args)


if __name__ == "__main__":
    sys.exit(main())
