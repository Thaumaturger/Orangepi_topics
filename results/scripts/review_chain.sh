#!/bin/bash
# 6.35: experiments asked for by the external review (2026-12-13).
#  1. short context, same tool for both sides, 3 rounds interleaved (each round reloads every model):
#     a. dp1  : llama-pp-stage split 1, 16x1 -> node2 runs layers 1-59 + output, node1 only layer 0, one micro-batch,
#               so the two stages run one after the other = one board with the whole model (+ ~1 ms network)
#     b. dp59 : split 59, 16x1 -> node1 runs layers 0-58 (the board-to-board difference)
#     c. pp32 : split 32, 32x2 (6.25: 28.29 t/s)
#     d. bb   : llama-batched-bench on both boards at once, prompt 29 (= the pipeline's reference prompt) and 128
#               (= 6.25), 16 users per board
#  2. E4 48 conversations, data parallel with admission control (20 open conversations per board, the rest queue)
#  3. E4 48 conversations, pipeline limited to 40 seats (ablation: does the pipeline also fall off the cliff?)
#  4. llama-server 22 slots per board x 2304: does it load, how much memory is left
#  5. E4 64 conversations, data parallel with admission control
# usage: review_chain.sh [first_step]   (steps 1-5)
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
FROM=${1:-1}
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 255 ]; }
freqs() { for n in node1 node2; do echo "[rc] $n cur MHz $($SSH $n 'for c in 0 1 6 7 8 9 10 11; do echo -n "$(( $(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq) / 1000 )) "; done; echo -n "temp "; cat /sys/class/thermal/thermal_zone0/temp')"; done; }

if [ $FROM -le 1 ]; then
  BB="OMP_WAIT_POLICY=ACTIVE taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-batched-bench -m $M -c 4096 -npp 29,128,29 -ntg 32 -npl 16 -lm dio -t 8"
  for r in 1 2 3; do
    echo "[rc] ===== short context round $r ($(date -u +%T) UTC)"; freqs
    bash pp_run.sh sc_dp1_r$r  "--n-seq 16 --ctx-seq 256" "--configs 16x1,16x1,16x1" 1 3600
    bash pp_run.sh sc_dp59_r$r "--n-seq 16 --ctx-seq 256" "--configs 16x1,16x1,16x1" 59 3600
    bash pp_run.sh sc_pp32_r$r "--n-seq 64 --ctx-seq 256" "--configs 32x2,32x2,32x2" 32 3600
    echo "[rc] batched-bench both boards ($(date -u +%T) UTC)"
    for n in node1 node2; do
      $SSH $n "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh sc_bb_r${r}_$n '$BB' > /dev/null 2>&1 < /dev/null & disown"
    done
    sleep 30
    for i in $(seq 1 180); do b=0; for n in node1 node2; do busy $n sc_bb_r${r}_ && b=1; done; [ $b -eq 0 ] && break; sleep 20; done
    for n in node1 node2; do
      $SSH $n "cd ~/llama.cpp/results; f=\$(ls -t sc_bb_r${r}_${n}_*.log | head -1); echo \$f; grep -E '^# (start|exit)|killed' \$f; grep -E '^\|' \${f%.log}.out; m=\${f%.log}.mem; echo \"tmax \$(grep -o 'tmax=[0-9]*' \$m | cut -d= -f2 | sort -n | tail -1)\""
    done
    freqs
  done
fi

if [ $FROM -le 2 ]; then
  echo "[rc] ===== E4 48 conversations, data parallel + admission control ($(date -u +%T) UTC)"
  ADMIT=1 bash serve_e4_dp.sh e4dpadm_c48 traces/e4_conv48.csv 20 2304 30000
fi

if [ $FROM -le 3 ]; then
  echo "[rc] ===== E4 48 conversations, pipeline with 40 seats ($(date -u +%T) UTC)"
  bash pp_run.sh e4pp40_c48 "--n-seq 40 --ctx-seq 2304 --kv-type q8_0" \
    "--serve --trace results/traces/e4_conv48.csv --policies mix48 --groups 4 --no-verify --events results/e4pp40_c48_ev" 31 30000
  scp -q node1:llama.cpp/results/e4pp40_c48_ev_mix48.csv ../raw/serve/ && python conv_stats.py ../raw/serve/e4pp40_c48_ev_mix48.csv
fi

if [ $FROM -le 4 ]; then
  echo "[rc] ===== llama-server 22 slots per board ($(date -u +%T) UTC)"
  SRV=/home/orangepi/llama.cpp-srv/build-srv/bin/llama-server
  declare -A IP=([node1]=192.168.137.30 [node2]=192.168.137.31)
  for n in node1 node2; do
    S="OMP_WAIT_POLICY=ACTIVE taskset -c 0,1,6-11 $SRV -m $M -np 22 -kvu --kv-unified-per-slot 2304 --cache-ram 0 --ctx-checkpoints 0 -ctk q8_0 -ctv q8_0 -fa on -lm dio -t 8 -tb 8 --host ${IP[$n]} --port 8080 --no-webui"
    $SSH $n "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh dpseat22_srv '$S' > /dev/null 2>&1 < /dev/null & disown"
  done
  for n in node1 node2; do
    for i in $(seq 1 90); do
      curl -s -m 5 "http://${IP[$n]}:8080/health" | grep -q '"ok"' && break
      $SSH $n "pgrep -x llama-server >/dev/null" || { echo "[rc] $n server exited during load"; break; }
      sleep 10
    done
    echo "[rc] $n 22 slots: $(curl -s -m 5 http://${IP[$n]}:8080/health) avail MiB $($SSH $n "free -m | awk 'NR==2{print \$7}'")"
  done
  for n in node1 node2; do $SSH $n 'p=$(pgrep -x llama-server); [ -n "$p" ] && kill $p; true'; done
  sleep 10
fi

if [ $FROM -le 5 ]; then
  echo "[rc] ===== E4 64 conversations, data parallel + admission control ($(date -u +%T) UTC)"
  ADMIT=1 bash serve_e4_dp.sh e4dpadm_c64 traces/e4_conv64.csv 20 2304 36000
fi
echo "[rc] all done ($(date -u +%T) UTC)"
