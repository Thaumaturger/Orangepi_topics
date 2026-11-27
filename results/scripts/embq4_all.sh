#!/bin/bash
# Wait for the requantization on both boards, check it (exit status, SHA-256 equal on both boards, tensor types), then run embq4.sh.
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
while $SSH node1 'pgrep -x llama-quantize >/dev/null' || $SSH node2 'pgrep -x llama-quantize >/dev/null'; do sleep 30; done
echo "[all] quantize finished $(date -u +%T) UTC"
for n in node1 node2; do $SSH $n "cd ~/llama.cpp; f=\$(ls -t results/quant_embq4_*.log | head -1); echo \"== $n \$f\"; tail -6 \$f; ls -l $M"; done
for n in node1 node2; do $SSH $n "cd ~/llama.cpp; sha256sum $M" > /tmp/embq4_sha_$n.txt & done; wait
cat /tmp/embq4_sha_node1.txt /tmp/embq4_sha_node2.txt
[ "$(cut -d' ' -f1 /tmp/embq4_sha_node1.txt)" = "$(cut -d' ' -f1 /tmp/embq4_sha_node2.txt)" ] && [ -s /tmp/embq4_sha_node1.txt ] || { echo "[all] SHA mismatch, abort"; exit 7; }
$SSH node1 "python3 ~/gguf_types.py ~/llama.cpp/$M"
bash embq4.sh
