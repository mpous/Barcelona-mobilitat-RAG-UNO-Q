#!/usr/bin/env bash
# Download the Barcelona documents and extract their text, on the board.
#   ./get_docs.sh
# Needs: sudo apt install -y poppler-utils   (for pdftotext)
set -e
mkdir -p ~/rag/docs && cd ~/rag/docs

# 1. The ordinance amendment approved in 2025 (cars, bikes, e-scooters / VMP).
#    Transparency portal of the Ajuntament de Barcelona.
wget -c -O ocvv_2025.pdf \
  "https://ajuntament.barcelona.cat/transparencia/sites/default/files/2025-06/49.-%20OCVV%20x%20aprovaci%C3%B3%20definitiva%20Plenari%20Consell%20Municipal_2.pdf"

# 2. Optional: the consolidated ordinance (2021) from Norma, Portal Jurídic.
#    Complete text, but older than the 2025 changes on e-scooters.
wget -c -O ocvv_consolidada_2021.pdf \
  "https://ajuntament.barcelona.cat/hisenda/sites/default/files/normativa/2021-02/840951999.pdf" || true

for pdf in *.pdf; do
  pdftotext "$pdf" "${pdf%.pdf}.txt"
  echo "$pdf -> ${pdf%.pdf}.txt ($(wc -w < "${pdf%.pdf}.txt") words)"
done
echo
echo "If a download fails, open the link in a browser, save the PDF,"
echo "and copy it to ~/rag/docs with scp."
