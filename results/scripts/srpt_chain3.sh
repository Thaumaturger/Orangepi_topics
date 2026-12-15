#!/bin/bash
# 2026-12-14: shortest-remaining-prompt-first prefill (policy suffix -srpt, papers_pp_optimization_2026-12-14 item 1)
#  0. wait for review_chain2.sh to finish
#  1. build llama-pp-stage on node1 / node2 (old binary kept as llama-pp-stage.pre_srpt)
#  2. smoke: e4_smoke.csv with dmix48 and dmix48-srpt in one load
#  3. E4 48 conversations, dmix48-srpt  (baselines: 6.32 dmix48 7,184 s; chain 2 repeat)
#  4. E4 64 conversations, dmix48-srpt  (baseline 6.32 dmix48 8,966 s)
#  5. E4 64 conversations, dmix48 repeat (same-day baseline)
# usage: srpt_chain3.sh [first_step]
cd "$(dirname "$0")"
FROM=${1:-0}
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
SRC=../patches/pp-stage/pp-stage.cpp
if [ $FROM -le 0 ]; then
  echo "[rc3] waiting for chain 2 ($(date -u +%T) UTC)"
  until grep -q "^\[rc2\] all done" ../raw/review_chain2_1214.log 2>/dev/null; do sleep 60; done
  echo "[rc3] chain 2 done ($(date -u +%T) UTC)"
fi
if [ $FROM -le 1 ]; then
  want=$(md5sum $SRC | cut -d' ' -f1)
  for n in node1 node2; do
    $SSH $n 'pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-server >/dev/null' && { echo "[rc3] $n busy, abort"; exit 1; }
    $SSH $n 'cd ~/llama.cpp-pp/build-pp/bin && cp -p llama-pp-stage llama-pp-stage.pre_srpt' || { echo "[rc3] $n backup failed"; exit 1; }
    scp -q $SRC $n:llama.cpp-pp/tools/pp-stage/pp-stage.cpp || { echo "[rc3] $n copy failed"; exit 1; }
    got=$($SSH $n 'md5sum ~/llama.cpp-pp/tools/pp-stage/pp-stage.cpp' | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "[rc3] $n source md5 mismatch"; exit 1; }
    $SSH $n 'cd ~/llama.cpp-pp && cmake --build build-pp --target llama-pp-stage -j 8 > ~/llama.cpp/results/srpt_build.log 2>&1; echo "build exit $?"; tail -2 ~/llama.cpp/results/srpt_build.log' | tee /dev/stderr | grep -q "build exit 0" || { echo "[rc3] $n build failed"; exit 1; }
    $SSH $n 'md5sum ~/llama.cpp-pp/build-pp/bin/llama-pp-stage'
  done
fi
if [ $FROM -le 2 ]; then
  echo "[rc3] ===== smoke ($(date -u +%T) UTC)"
  bash pp_run.sh srpt_smoke "--n-seq 8 --ctx-seq 2304 --kv-type q8_0" \
    "--serve --trace results/traces/e4_smoke.csv --policies dmix48,dmix48-srpt --groups 4 --no-verify --events results/srpt_smoke_ev" 31 3000
  for p in dmix48 dmix48-srpt; do
    scp -q node1:llama.cpp/results/srpt_smoke_ev_$p.csv ../raw/serve/ || { echo "[rc3] smoke $p events missing"; exit 1; }
    nf=$(grep -c ",fin," ../raw/serve/srpt_smoke_ev_$p.csv)
    echo "[rc3] smoke $p: $nf fin events (want 12)"
    [ "$nf" = 12 ] || { echo "[rc3] smoke failed"; exit 1; }
  done
fi
run_pp() { # name trace policy timeout
  echo "[rc3] ===== $1 ($(date -u +%T) UTC)"
  bash pp_run.sh $1 "--n-seq 64 --ctx-seq 2304 --kv-type q8_0" \
    "--serve --trace results/traces/$2 --policies $3 --groups 4 --no-verify --events results/$1_ev" 31 $4
  scp -q node1:llama.cpp/results/$1_ev_$3.csv ../raw/serve/ && python conv_stats.py ../raw/serve/$1_ev_$3.csv
}
[ $FROM -le 3 ] && run_pp e4srpt_c48 e4_conv48.csv dmix48-srpt 30000
[ $FROM -le 4 ] && run_pp e4srpt_c64 e4_conv64.csv dmix48-srpt 36000
[ $FROM -le 5 ] && run_pp e4dmix_c64_r2 e4_conv64.csv dmix48 36000
echo "[rc3] all done ($(date -u +%T) UTC)"
