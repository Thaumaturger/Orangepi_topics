#!/bin/bash
# 2026-12-16 copy of cap_run.sh with --kv-type q4_0 and larger user lists (6.38 follow-up: q4_0 capacity without NPU, split 31).
# Capacity test: max users per context length for the full model (node1, data-parallel board) and for the
# two pipeline stages split at layer 31 (node1 [0,31), node2 [31,60)); default model embq4 since 2026-11-28, split 31 since 2026-12-03 (was 32). Waits for all runs, prints results.
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"
BIN=/home/orangepi/llama.cpp-pp/build-pp/bin/llama-cap-test
MODEL=${CAP_MODEL:-models/gemma-4-31B-it-Q4_0-embq4.gguf}
CTX="--ctx 1024,4096,8192,32768 --reserve-mib 1024 -t 8 --kv-type q4_0"
FULL="taskset -c 0,1,6-11 $BIN -m $MODEL $CTX --users 1,2,4,8,12,16,20,24,28,32,40,48"
FRONT="taskset -c 0,1,6-11 $BIN -m $MODEL -a 0 -b 31 $CTX --users 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192"
BACK="taskset -c 0,1,6-11 $BIN -m $MODEL -a 31 -b 60 $CTX --users 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192"

for n in node1 node2; do
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-cap-test >/dev/null' && { echo "[cap] $n busy, abort"; exit 1; }
    $SSH $n "cd ~/llama.cpp; dd if=$MODEL iflag=nocache count=0 status=none"
done
echo "[cap] start ($(date -u +%T) UTC)"
$SSH node1 "cd ~/llama.cpp; setsid nohup bash -c \"bash ~/run_bench.sh capq4_full '$FULL'; dd if=$MODEL iflag=nocache count=0 status=none; bash ~/run_bench.sh capq4_front31 '$FRONT'\" > /dev/null 2>&1 < /dev/null & disown"
$SSH node2 "cd ~/llama.cpp; setsid nohup bash ~/run_bench.sh capq4_back31 '$BACK' > /dev/null 2>&1 < /dev/null & disown"
sleep 30
for i in $(seq 1 360); do   # up to 120 min
    busy=0
    for n in node1 node2; do
        $SSH $n 'pgrep -f "^bash /home/orangepi/run_bench.sh capq4_" >/dev/null' && busy=1
    done
    [ $busy -eq 0 ] && break
    sleep 20
done
echo "[cap] finished ($(date -u +%T) UTC)"
for n in node1 node2; do
    $SSH $n 'cd ~/llama.cpp/results; for f in $(ls -tr capq4_*_*.log | tail -2); do case $f in capq4_*) echo "===== $(hostname) $f"; grep -E "^# (start|exit)|killed" $f; cat ${f%.log}.out;; esac; done'
done
