#!/bin/bash
# Plan item 5 (proposal_5_continuous_batching.md), E2: Poisson arrivals, every user 4000-token prompt + 256 generated,
# mean gap 600 / 360 / 240 s (traces/e2_poisson*.csv, seed 1, arrivals until 2700 s), policies stw and the best mix from E1,
# both policies in one load per trace (embq4, split 31, q8_0 KV, 16 seats of 4352 tokens, 2 groups).
# Each policy stops when every trace user has finished, or after --duration 5400 s (queue not draining).
# usage: serve_e2.sh <best mix policy, e.g. mix48> [gaps, default "600 360 240"]
cd "$(dirname "$0")"
BEST=${1:?usage: serve_e2.sh <mixT> [gaps]}; GAPS=${2:-600 360 240}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
for n in node1 node2; do
    a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[e2] $n aipu loaded or ssh failed, abort"; exit 5; }
done
$SSH node1 'mkdir -p ~/llama.cpp/results/traces' || exit 4
for g in $GAPS; do scp -q traces/e2_poisson$g.csv node1:llama.cpp/results/traces/ || exit 4; done
for g in $GAPS; do
    bash pp_run.sh e2p$g "--n-seq 16 --ctx-seq 4352 --kv-type q8_0" \
        "--serve --trace results/traces/e2_poisson$g.csv --groups 2 --policies stw,$BEST --duration 5400 --no-verify --events results/e2p${g}_ev" 31 12600 || exit 1
done
echo "[e2] all done $(date -u +%T) UTC"
