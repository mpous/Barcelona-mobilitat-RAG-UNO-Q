#!/usr/bin/env bash
# Download the two models this practice needs, on the board.
#   ./get_models.sh
#
#   1. The language model (SLM): Qwen3.5-0.8B, Q8_0 (~800 MB), the same file
#      as in Marcelo Rovai's "Generative AI at the Edge" chapter.
#   2. The embedding model: EmbeddingGemma-300M, Q8_0 (~330 MB), multilingual,
#      so it understands the ordinance in Catalan.
#
# Both go to ~/models. Downloads resume if interrupted (wget -c).
set -e

SLM_URL=${SLM_URL:-https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF/resolve/main/Qwen_Qwen3.5-0.8B-Q8_0.gguf}
SLM_OUT=~/models/Qwen_Qwen3.5-0.8B-Q8_0.gguf
EMB_REPO=${EMB_REPO:-ggml-org/embeddinggemma-300M-GGUF}
EMB_OUT=~/models/embed/embeddinggemma-300M-Q8_0.gguf

mkdir -p ~/models/embed
echo "Free space in ~: $(df -h ~ | awk 'NR==2 {print $4}') (you need about 1.5 GB)"

echo "== 1/2 Language model: Qwen3.5-0.8B Q8_0"
wget -c -O "$SLM_OUT" "$SLM_URL"

echo "== 2/2 Embedding model: EmbeddingGemma-300M Q8_0 from $EMB_REPO"
if [ -s "$EMB_OUT" ]; then
  echo "Already there: $EMB_OUT"
else
  # Ask Hugging Face which .gguf files the repository has, and take the Q8_0
  # one, so this script does not depend on the exact file name.
  FILE=$(curl -s "https://huggingface.co/api/models/$EMB_REPO" | python3 -c '
import json, sys
files = [s["rfilename"] for s in json.load(sys.stdin).get("siblings", [])
         if s["rfilename"].endswith(".gguf")]
q8 = [f for f in files if "q8_0" in f.lower()]
print((q8 or files or [""])[0])')
  if [ -z "$FILE" ]; then
    echo "Could not list $EMB_REPO. Open https://huggingface.co/$EMB_REPO/tree/main,"
    echo "copy the Q8_0 .gguf file name and run:"
    echo "  wget -O $EMB_OUT https://huggingface.co/$EMB_REPO/resolve/main/<file>"
    exit 1
  fi
  echo "File: $FILE"
  wget -c -O "$EMB_OUT" "https://huggingface.co/$EMB_REPO/resolve/main/$FILE"
fi

echo
ls -lh "$SLM_OUT" "$EMB_OUT"
