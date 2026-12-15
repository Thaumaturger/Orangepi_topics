#!/bin/bash
# 2026-12-15: E4 40 conversations with dmix48-srpt (DP fits all 40 here; baseline 6.32 dmix48 6,438 s, DP 274 s per turn)
cd "$(dirname "$0")"
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
for n in node1 node2; do
  ssh -o BatchMode=yes -o ConnectTimeout=15 $n 'pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-server >/dev/null' && { echo "[rc4] $n busy, abort"; exit 1; }
done
run_pp() { # name trace policy timeout
  echo "[rc4] ===== $1 ($(date -u +%T) UTC)"
  bash pp_run.sh $1 "--n-seq 64 --ctx-seq 2304 --kv-type q8_0" \
    "--serve --trace results/traces/$2 --policies $3 --groups 4 --no-verify --events results/$1_ev" 31 $4
  scp -q node1:llama.cpp/results/$1_ev_$3.csv ../raw/serve/ && python conv_stats.py ../raw/serve/$1_ev_$3.csv
}
run_pp e4srpt_c40 e4_conv40.csv dmix48-srpt 28000
echo "[rc4] all done ($(date -u +%T) UTC)"
