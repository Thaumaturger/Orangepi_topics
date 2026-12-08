#!/bin/bash
# Plan item 5 (proposal_5_continuous_batching.md), after E0 passed:
#   e0cfg : regression, the old --configs path with the new binary (6.25 split 31: 32x2 27.79 t/s)
#   e1new : 48 warm users (shared 4000-token prefix, 3 groups of 16) + one newcomer with 4000 tokens at 60 s,
#           policies stw / mix16 / mix48 / mix112 / mix240 in one load (embq4, split 31, q8_0 KV)
#   e3pp  : one user with 4000 tokens on an empty pipeline (first-token wait at low load)
#   e3dp  : the same prompt on one board (data parallel: one board serves the user), llama-batched-bench
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
for n in node1 node2; do
    a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[e1] $n aipu loaded or ssh failed, abort"; exit 5; }
done
$SSH node1 'mkdir -p ~/llama.cpp/results/traces' && scp -q traces/e1_newcomer.csv traces/e3_single.csv node1:llama.cpp/results/traces/ || exit 4

# regression already passed on 2026-12-03 (27.84 t/s); rerun only with E0CFG=1
if [ -n "$E0CFG" ]; then bash pp_run.sh e0cfg "--n-seq 64 --ctx-seq 256" "--configs 32x2" 31 3600 || exit 1; fi
bash pp_run.sh e1new "--n-seq 52 --ctx-seq 4608 --kv-type q8_0" \
    "--serve --trace results/traces/e1_newcomer.csv --warm 48 --warm-prefix 4000 --warm-shared --groups 3 --policies stw,mix16,mix48,mix112,mix240 --no-verify --events results/e1new_ev" 31 9000 || exit 1
bash pp_run.sh e3pp "--n-seq 4 --ctx-seq 4608 --kv-type q8_0" \
    "--serve --trace results/traces/e3_single.csv --policies mix48 --groups 2 --no-verify --events results/e3pp_ev" 31 3600 || exit 1

# one board, one user, 4000-token prompt (first npl entry is warm-up)
fails=0
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"; local rc=$?
    if [ $rc -eq 255 ]; then fails=$((fails+1)); [ $fails -ge 30 ] && { echo "[e3] ssh failing for 10 min, abort"; exit 9; }; return 0; fi
    fails=0; [ $rc -eq 0 ]; }
B="OMP_WAIT_POLICY=ACTIVE taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-batched-bench -m $M -c 8192 -npp 4000 -ntg 32 -npl 1,1 -ctk q8_0 -ctv q8_0 -fa on -lm dio -t 8"
echo "[e3] dp start $(date -u +%T) UTC"
$SSH node2 "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh e3dp '$B' > /dev/null 2>&1 < /dev/null & disown"
sleep 30
for i in $(seq 1 270); do busy node2 'e3dp ' || break; sleep 20; done
$SSH node2 "cd ~/llama.cpp/results; f=\$(ls -t e3dp_*.log | head -1); echo \"== node2 \$f\"; grep -E '^# (start|exit)|killed' \$f; grep -E '^\|' \${f%.log}.out; m=\${f%.log}.mem; echo \"min avail MiB \$(grep -o 'avail_kb=[0-9]*' \$m | cut -d= -f2 | sort -n | head -1 | awk '{print int(\$1/1024)}') tmax \$(grep -o 'tmax=[0-9]*' \$m | cut -d= -f2 | sort -n | tail -1)\""
echo "[e1] all done $(date -u +%T) UTC"
