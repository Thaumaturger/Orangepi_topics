#!/bin/bash
# E1 rerun of the policies that the 2026-12-05 run did not finish (node1 went down 17:07 board time during mix16;
# stw finished, logs in results/raw/serve/e1_run2/). Same setup as serve_e1.sh: 48 warm users (shared 4000-token
# prefix, 3 groups of 16) + one newcomer with 4000 tokens at 60 s, embq4, split 31, q8_0 KV.
# Events go to results/e1b_ev_<policy>.csv so the earlier e1new_ev_* files on node1 are kept.
# usage: serve_e1b.sh [policies, default mix48,mix16,mix112,mix240]
cd "$(dirname "$0")"
POL=${1:-mix48,mix16,mix112,mix240}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
for n in node1 node2; do
    a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[e1b] $n aipu loaded or ssh failed, abort"; exit 5; }
done
$SSH node1 'test -s ~/llama.cpp/results/traces/e1_newcomer.csv' || scp -q traces/e1_newcomer.csv node1:llama.cpp/results/traces/ || exit 4
bash pp_run.sh e1b "--n-seq 52 --ctx-seq 4608 --kv-type q8_0" \
    "--serve --trace results/traces/e1_newcomer.csv --warm 48 --warm-prefix 4000 --warm-shared --groups 3 --policies $POL --no-verify --events results/e1b_ev" 31 9000 || exit 1
echo "[e1b] all done $(date -u +%T) UTC"
