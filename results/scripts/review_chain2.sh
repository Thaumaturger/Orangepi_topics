#!/bin/bash
# 6.35 part 2 (2026-12-14):
#  1. E4 48 conversations, data parallel + admission control with 22 slots per board (the most llama-server loads, 6.35)
#  2. E4 64 conversations, same
#  3. repeat E4 48 conversations, pipeline dmix48 (6.32: 7,184 s, 5.13 t/s) -> run-to-run variance
#  4. repeat E4 48 conversations, data parallel + admission control 20 slots (6.35: 8,296 s, 4.44 t/s)
# usage: review_chain2.sh [first_step]
cd "$(dirname "$0")"
FROM=${1:-1}
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
if [ $FROM -le 1 ]; then
  echo "[rc2] ===== E4 48, DP + admission, 22 slots ($(date -u +%T) UTC)"
  ADMIT=1 bash serve_e4_dp.sh e4dpadm22_c48 traces/e4_conv48.csv 22 2304 30000
fi
if [ $FROM -le 2 ]; then
  echo "[rc2] ===== E4 64, DP + admission, 22 slots ($(date -u +%T) UTC)"
  ADMIT=1 bash serve_e4_dp.sh e4dpadm22_c64 traces/e4_conv64.csv 22 2304 36000
fi
if [ $FROM -le 3 ]; then
  echo "[rc2] ===== E4 48, pipeline dmix48, repeat ($(date -u +%T) UTC)"
  bash pp_run.sh e4dmix_c48_r2 "--n-seq 64 --ctx-seq 2304 --kv-type q8_0" \
    "--serve --trace results/traces/e4_conv48.csv --policies dmix48 --groups 4 --no-verify --events results/e4dmix_c48_r2_ev" 31 30000
  scp -q node1:llama.cpp/results/e4dmix_c48_r2_ev_dmix48.csv ../raw/serve/ && python conv_stats.py ../raw/serve/e4dmix_c48_r2_ev_dmix48.csv
fi
if [ $FROM -le 4 ]; then
  echo "[rc2] ===== E4 48, DP + admission 20 slots, repeat ($(date -u +%T) UTC)"
  ADMIT=1 bash serve_e4_dp.sh e4dpadm_c48_r2 traces/e4_conv48.csv 20 2304 30000
fi
echo "[rc2] all done ($(date -u +%T) UTC)"
