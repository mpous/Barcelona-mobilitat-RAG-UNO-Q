#!/usr/bin/env bash
# Stop both llama-server processes. (Not "pkill -f": over SSH it can match
# and kill your own session.)
pkill llama-server && echo "Stopped." || echo "No llama-server was running."
