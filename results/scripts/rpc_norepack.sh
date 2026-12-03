#!/bin/bash
# 6.28 part 2: why is RPC slow at large batches? ggml-rpc.cpp has no extra (repack) buffer types, so the remote
# weights stay in the plain CPU buffer and miss the Q4_0 i8mm repack gemm (6.23). Test on one board, same shape as rpc_base.sh:
#   node1: full model with --no-repack     node2: full model with repack (default)
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
fails=0
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"; local rc=$?
    if [ $rc -eq 255 ]; then fails=$((fails+1)); [ $fails -ge 30 ] && { echo "[nr] ssh failing for 10 min, abort"; exit 9; }; return 0; fi
    fails=0; [ $rc -eq 0 ]; }
for n in node1 node2; do
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-cap-test >/dev/null || pgrep -x ggml-rpc-server >/dev/null || pgrep -f "^bash /home/orangepi/run_bench.sh" >/dev/null' && { echo "[nr] $n busy, abort"; exit 1; }
done
B="OMP_WAIT_POLICY=ACTIVE taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-batched-bench -m $M -c 8192 -npp 128 -ntg 32 -npl 1,1,4,8,16,32 -lm dio -t 8"
echo "[nr] start $(date -u +%T) UTC"
$SSH node1 "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh nr_norepack '$B --no-repack' > /dev/null 2>&1 < /dev/null & disown"
$SSH node2 "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh nr_repack '$B' > /dev/null 2>&1 < /dev/null & disown"
sleep 30
for i in $(seq 1 540); do b=0; for n in node1 node2; do busy $n nr_ && b=1; done; [ $b -eq 0 ] && break; sleep 20; done
for p in "node1 nr_norepack" "node2 nr_repack"; do set -- $p
    $SSH $1 "cd ~/llama.cpp/results; f=\$(ls -t $2_*.log | head -1); echo \"== $1 \$f\"; grep -E '^# (start|exit)|killed' \$f; grep -E '^\|' \${f%.log}.out; m=\${f%.log}.mem; echo \"min avail MiB \$(grep -o 'avail_kb=[0-9]*' \$m | cut -d= -f2 | sort -n | head -1 | awk '{print int(\$1/1024)}') tmax \$(grep -o 'tmax=[0-9]*' \$m | cut -d= -f2 | sort -n | tail -1)\""
done
echo "[nr] done $(date -u +%T) UTC"
