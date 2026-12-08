#!/usr/bin/env bash
# Check that everything this practice needs is in place, and working.
#   ./check_setup.sh
# Run it after setup_board.sh and start_rag_servers.sh. Every line should say OK.
LLAMA=${LLAMA:-~/llama.cpp/build/bin/llama-server}
SLM=${SLM:-~/models/Qwen_Qwen3.5-0.8B-Q8_0.gguf}
EMB=${EMB:-~/models/embed/embeddinggemma-300M-Q8_0.gguf}
FAIL=0
ok()  { echo "OK    $1"; }
bad() { echo "FAIL  $1"; FAIL=1; }

echo "-- Files"
[ -x "$LLAMA" ] && ok "llama-server: $LLAMA" || bad "llama-server not found: $LLAMA"
[ -s "$SLM" ] && ok "language model: $(du -h "$SLM" | cut -f1) $SLM" || bad "language model not found: $SLM"
[ -s "$EMB" ] && ok "embedding model: $(du -h "$EMB" | cut -f1) $EMB" || bad "embedding model not found: $EMB"
command -v pdftotext >/dev/null && ok "pdftotext" || bad "pdftotext: sudo apt install -y poppler-utils"
python3 -c "import requests, sqlite3" 2>/dev/null && ok "python3 with requests and sqlite3" \
  || bad "python3 needs requests: sudo apt install -y python3-requests"
python3 -c "import sqlite3; c=sqlite3.connect(':memory:'); c.execute('create virtual table t using fts5(x)')" 2>/dev/null \
  && ok "SQLite FTS5 (keyword search)" || bad "SQLite without FTS5: hybrid search will not work"
ls ~/rag/docs/*.txt >/dev/null 2>&1 && ok "documents: $(ls ~/rag/docs/*.txt | wc -l) text file(s) in ~/rag/docs" \
  || bad "no text in ~/rag/docs: run ./get_docs.sh"

echo "-- Servers (start them with ./start_rag_servers.sh)"
if curl -s localhost:8081/health | grep -q ok; then
  ok "language model server on port 8081"
  A=$(curl -s localhost:8081/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"Respon només amb un número: quant fan 2+3?"}],"max_tokens":10,"temperature":0}' \
      | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'].strip())" 2>/dev/null)
  [ -n "$A" ] && ok "the model answers: \"$A\" (expected: 5)" || bad "the model does not answer: see ~/rag/logs/slm.log"
else
  bad "nothing on port 8081: see ~/rag/logs/slm.log"
fi
if curl -s localhost:8082/health | grep -q ok; then
  ok "embedding server on port 8082"
  DIM=$(curl -s localhost:8082/v1/embeddings -H "Content-Type: application/json" \
        -d '{"input":["Els patinets no poden anar per la vorera."]}' \
        | python3 -c "import sys,json; print(len(json.load(sys.stdin)['data'][0]['embedding']))" 2>/dev/null)
  [ "$DIM" = "768" ] && ok "one sentence -> a vector of 768 numbers" \
    || bad "unexpected embedding size: '$DIM' (expected 768)"
else
  bad "nothing on port 8082: see ~/rag/logs/embed.log"
fi

echo "-- Memory"
free -m | awk 'NR==2 {print "      available: " $7 " MB (with both servers running it should stay above 1.5 GB)"}'

echo
[ $FAIL = 0 ] && echo "All good. Next: python3 embed_demo.py" || echo "Fix the FAIL lines first (README, section 10)."
exit $FAIL
