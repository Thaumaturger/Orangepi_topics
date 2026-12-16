#!/bin/bash
# 2026-12-15: GQA-grouped CPU flash attention (ops.cpp, pp-layer-range), end-to-end checks on node1 / node2
#  0. wait for the kernel benchmark (test-backend-ops) on node1 to finish
#  1. smoke (e4_smoke.csv, q8_0 KV, dmix48): conv hashes must equal the pre-change run
#     (srpt_chain3_1214.log: f34061936bd13e6e 215171e6dab92a05 0ffba5db42529bbe 8e403d9cc016ff31)
#  2. long context with profile, same as 6.34 o6long (32x2, 4000-token distinct openings, q8_0 KV, split 31)
#     baseline 6.34: generation 13.58 t/s, full-attention layer 92.0 ms, sliding-window layer 26.6 ms, prefill 7,774 s
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
echo "[gq1] waiting for test-backend-ops on node1 ($(date -u +%T) UTC)"
while $SSH node1 'pgrep -f build-pp/bin/test-backend-ops >/dev/null'; do sleep 30; done
for n in node1 node2; do
  $SSH $n 'pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-server >/dev/null' && { echo "[gq1] $n busy, abort"; exit 1; }
  a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[gq1] $n aipu loaded or ssh failed, abort"; exit 5; }
  $SSH $n 'md5sum ~/llama.cpp-pp/build-pp/bin/libggml-cpu.so.0.29.0'
done
echo "[gq1] ===== smoke ($(date -u +%T) UTC)"
bash pp_run.sh gqa_smoke "--n-seq 8 --ctx-seq 2304 --kv-type q8_0" \
  "--serve --trace results/traces/e4_smoke.csv --policies dmix48 --groups 4 --no-verify --events results/gqa_smoke_ev" 31 3000
want="f34061936bd13e6e 215171e6dab92a05 0ffba5db42529bbe 8e403d9cc016ff31"
got=$($SSH node1 'grep -h "conv .*hash" $(ls -t ~/llama.cpp/results/gqa_smoke_first_*.out | head -1)' | awk '{print $NF}' | tr '\n' ' ' | sed 's/ $//')
echo "[gq1] smoke hashes: $got"
[ "$got" = "$want" ] || { echo "[gq1] smoke hashes differ from the pre-change run, stop"; exit 2; }
echo "[gq1] smoke hashes identical"
echo "[gq1] ===== long ($(date -u +%T) UTC)"
bash pp_run.sh gqa_long "--n-seq 64 --ctx-seq 4096 --kv-type q8_0 --prof" "--no-verify --prefix 4000 --distinct --configs 32x2" 31 14400
echo "[gq1] all done ($(date -u +%T) UTC)"
