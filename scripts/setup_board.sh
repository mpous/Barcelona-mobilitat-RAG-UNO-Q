#!/usr/bin/env bash
# Prepare an Arduino UNO Q (4 GB) for this practice, from a fresh image.
#   cd ~/rag/scripts && ./setup_board.sh
#
# Steps (each one is skipped if it is already done):
#   1. Check the board: 64-bit ARM, memory, swap, free disk.
#   2. Install system packages: build tools, pdftotext, MQTT clients.
#   3. Download and build llama.cpp (20-25 minutes the first time).
#   4. Download the two models (get_models.sh).
#   5. Download the ordinance and extract its text (get_docs.sh).
#
# Based on Marcelo Rovai's "Generative AI at the Edge" and "RAG at the Edge"
# chapters (https://github.com/Mjrovai/ARDUINO-UNO-Q, GPL-3.0).
# Takes about 30-40 minutes in total. Run it before class, not during it.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)

echo "== 1/5 The board"
echo "Architecture: $(uname -m)   (expected: aarch64)"
free -h
df -h ~
FREE_KB=$(df -k ~ | awk 'NR==2 {print $4}')
if [ "$FREE_KB" -lt 3500000 ]; then
  echo "Less than ~3.5 GB free in ~. The build and the models need about 3 GB."
  echo "Free some space first (README, section 10)."
  exit 1
fi
if ! swapon --show | grep -q .; then
  echo "No swap found. Older images need it for the build: see README, step 1."
fi

echo "== 2/5 System packages"
sudo apt update
sudo apt install -y build-essential cmake git pkg-config libcurl4-openssl-dev \
                    poppler-utils mosquitto-clients

echo "== 3/5 llama.cpp"
if [ -x ~/llama.cpp/build/bin/llama-server ]; then
  echo "Already built: ~/llama.cpp/build/bin/llama-server"
else
  [ -d ~/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
  cd ~/llama.cpp
  cmake -B build -DLLAMA_CURL=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
  # -j4 uses the four cores. If the board freezes or the build dies, use -j2.
  cmake --build build --config Release -j"${JOBS:-4}"
fi
~/llama.cpp/build/bin/llama-server --version

echo "== 4/5 Models"
"$HERE/get_models.sh"

echo "== 5/5 Documents"
"$HERE/get_docs.sh" || echo "get_docs.sh failed: see README, step 8."

echo
echo "Done. Now run: ./start_rag_servers.sh && ./check_setup.sh"
