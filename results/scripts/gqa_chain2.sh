#!/bin/bash
# 2026-12-16: end-to-end checks of the grouped-query FA kernel (6.38), both boards on libggml-cpu MD5 8f21245220f3db80a3e6d3a2d26065d0.
# 1) E4 64 conversations, dmix48-srpt (6.36 baseline with the old kernel: 9,116 s, 5.39 t/s)
# 2) long context q4_0 KV, each 4K own prefix, 32x2 (q8_0 with new kernel: 16.70 t/s, 6,590 s prefix)
cd "$(dirname "$0")"
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
for n in node1 node2; do
  $SSH $n 'pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-server >/dev/null' && { echo "[gq2] $n busy, abort"; exit 1; }
  a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[gq2] $n aipu loaded or ssh failed, abort"; exit 5; }
  $SSH $n 'md5sum ~/llama.cpp-pp/build-pp/bin/libggml-cpu.so.0.29.0'
done
echo "[gq2] ===== gqa_e4c64 ($(date -u +%T) UTC)"
bash pp_run.sh gqa_e4c64 "--n-seq 64 --ctx-seq 2304 --kv-type q8_0" \
  "--serve --trace results/traces/e4_conv64.csv --policies dmix48-srpt --groups 4 --no-verify --events results/gqa_e4c64_ev" 31 36000
scp -q node1:llama.cpp/results/gqa_e4c64_ev_dmix48-srpt.csv ../raw/serve/ && python conv_stats.py ../raw/serve/gqa_e4c64_ev_dmix48-srpt.csv
echo "[gq2] ===== gqa_long_q4 ($(date -u +%T) UTC)"
bash pp_run.sh gqa_long_q4 "--n-seq 64 --ctx-seq 4096 --kv-type q4_0 --prof" "--no-verify --prefix 4000 --distinct --configs 32x2" 31 14400
echo "[gq2] all done ($(date -u +%T) UTC)"
