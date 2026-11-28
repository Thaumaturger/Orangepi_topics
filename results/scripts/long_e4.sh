#!/bin/bash
# 6.26: long context at full capacity with the embq4 model (token_embd Q4_0, 6.25), q8_0 KV, own 4K prefix per user.
# Capacity at 4K (6.25): data parallel 20 per board = 40, pipeline split 32 = 64.
#  1. data parallel: both boards at once, 20 users per board (16 + 4, a good batch size per 6.23)
#  2. pipeline split 32: 32x2 (anchor vs 6.24 13.02), 48x3 (6.24 13.11), 60x3 (6.24 12.83), 64x2 (32/mb), 64x4 (16/mb)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
ENVP="OMP_WAIT_POLICY=ACTIVE"
DP="$ENVP taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-batched-bench -m $M -c 81920 -npp 4000 -ntg 32 -npl 20 -kvu -ctk q8_0 -ctv q8_0 -fa on -lm dio -t 8"
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 255 ]; }
cd "$(dirname "$0")"
for n in node1 node2; do
    [ "$($SSH $n 'grep -c "^aipu " /proc/modules')" = 0 ] || { echo "[le4] $n aipu loaded, abort"; exit 3; }
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-cap-test >/dev/null || pgrep -f "^bash /home/orangepi/run_bench.sh" >/dev/null' && { echo "[le4] $n busy, abort"; exit 1; }
    $SSH $n "cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort -u" | grep -qx performance || { echo "[le4] $n governor, abort"; exit 2; }
done
echo "[le4] === data parallel q8_0 4K own, 20 users per board ($(date -u +%T) UTC)"
for n in node1 node2; do
    $SSH $n "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh le4dp20_${n} '$DP' > /dev/null 2>&1 < /dev/null & disown"
done
sleep 30
for i in $(seq 1 900); do   # up to 5 h
    b=0; for n in node1 node2; do busy $n le4dp20_ && b=1; done
    [ $b -eq 0 ] && break; sleep 20
done
for n in node1 node2; do
    echo "===== $n"
    $SSH $n 'cd ~/llama.cpp/results; f=$(ls -t le4dp20_*.log | head -1); echo $f; grep -E "^# (start|exit)|killed" $f; grep -E "^\|" ${f%.log}.out; m=${f%.log}.mem; echo "min avail MiB: $(grep -o "avail_kb=[0-9]*" $m | cut -d= -f2 | sort -n | head -1 | awk "{print int(\$1/1024)}") tmax $(grep -o "tmax=[0-9]*" $m | cut -d= -f2 | sort -n | tail -1)"'
done
echo "[le4] === pipeline split 32 ($(date -u +%T) UTC)"
PP_MODEL=$M PP_ENV="$ENVP" bash pp_run.sh le4pp "--n-seq 64 --ctx-seq 4096 --kv-type q8_0" \
    "--prefix 4000 --distinct --configs 32x2,48x3,60x3,64x2,64x4" 32 21600
echo "[le4] all done ($(date -u +%T) UTC)"
