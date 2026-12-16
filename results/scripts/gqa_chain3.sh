#!/bin/bash
# 2026-12-16: data-parallel long context with the grouped-query FA kernel (6.38).
# Same command as 6.27 (16 users per board, q8_0 KV, own 4000-token prefix, 32 new tokens; old kernel 13.96 t/s),
# but llama-batched-bench from ~/llama.cpp-pp/build-pp so it links the new libggml-cpu.
# Run 1: GGML_FA_GQA=1 (new kernel). Run 2: GGML_FA_GQA=0 (same binary, old path) to check build-pp == build-cpu-opt.
# 2026-12-16 resumed after the user paused: then run 3 = q4_0 long context (was cut in gqa_chain2.sh).
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 255 ]; }
run_dp() { # name gqa
  local DP="OMP_WAIT_POLICY=ACTIVE GGML_FA_GQA=$2 taskset -c 0,1,6-11 ../llama.cpp-pp/build-pp/bin/llama-batched-bench -m $M -c 65536 -npp 4000 -ntg 32 -npl 16 -kvu -ctk q8_0 -ctv q8_0 -fa on -lm dio -t 8"
  for n in node1 node2; do
    [ "$($SSH $n 'grep -c "^aipu " /proc/modules')" = 0 ] || { echo "[gq3] $n aipu loaded, abort"; exit 3; }
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-server >/dev/null || pgrep -f "^bash /home/orangepi/run_bench.sh" >/dev/null' && { echo "[gq3] $n busy, abort"; exit 1; }
    $SSH $n "cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort -u" | grep -qx performance || { echo "[gq3] $n governor, abort"; exit 2; }
  done
  echo "[gq3] === $1 GGML_FA_GQA=$2 ($(date -u +%T) UTC)"
  for n in node1 node2; do
    $SSH $n "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh $1_${n} '$DP' > /dev/null 2>&1 < /dev/null & disown"
  done
  sleep 30
  for i in $(seq 1 720); do b=0; for n in node1 node2; do busy $n $1_ && b=1; done; [ $b -eq 0 ] && break; sleep 20; done
  for n in node1 node2; do
    echo "===== $n"
    $SSH $n "cd ~/llama.cpp/results; f=\$(ls -t $1_*.log | head -1); echo \$f; grep -E '^# (start|exit|cmd)|killed' \$f; grep -E '^\|' \${f%.log}.out; m=\${f%.log}.mem; echo \"min avail MiB: \$(grep -o 'avail_kb=[0-9]*' \$m | cut -d= -f2 | sort -n | head -1 | awk '{print int(\$1/1024)}') tmax \$(grep -o 'tmax=[0-9]*' \$m | cut -d= -f2 | sort -n | tail -1)\""
  done
}
run_dp gqadp16 1
run_dp gqadp16off 0
echo "[gq3] ===== gqa_long_q4 ($(date -u +%T) UTC)"
PP_ENV="OMP_WAIT_POLICY=ACTIVE" bash pp_run.sh gqa_long_q4 "--n-seq 64 --ctx-seq 4096 --kv-type q4_0 --prof" "--no-verify --prefix 4000 --distinct --configs 32x2" 31 14400
echo "[gq3] all done ($(date -u +%T) UTC)"
