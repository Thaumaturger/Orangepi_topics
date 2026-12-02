#!/bin/bash
# 6.27: two follow-ups to 6.26 (embq4 model, q8_0 KV, own 4K prefix per user, 32 new tokens).
#  1. data parallel 32 users with the new model: both boards at once, 16 users per board
#     (6.26 compared pipeline 32x2 13.36 with the OLD model's DP 32 users 13.37)
#  2. pipeline split 31: at split 32 the front stage was 99% busy and the back 95% in long context,
#     so moving one layer to the back may balance it. Same configs as 6.26: 32x2 (13.36), 48x3 (13.45), 64x4 (13.46).
#     Capacity at 4K: front31 > front32 (64); back31 slightly < back32 (75), still above 64.
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
ENVP="OMP_WAIT_POLICY=ACTIVE"
DP="$ENVP taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-batched-bench -m $M -c 65536 -npp 4000 -ntg 32 -npl 16 -kvu -ctk q8_0 -ctv q8_0 -fa on -lm dio -t 8"
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 255 ]; }
cd "$(dirname "$0")"
for n in node1 node2; do
    [ "$($SSH $n 'grep -c "^aipu " /proc/modules')" = 0 ] || { echo "[ls31] $n aipu loaded, abort"; exit 3; }
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-cap-test >/dev/null || pgrep -f "^bash /home/orangepi/run_bench.sh" >/dev/null' && { echo "[ls31] $n busy, abort"; exit 1; }
    $SSH $n "cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort -u" | grep -qx performance || { echo "[ls31] $n governor, abort"; exit 2; }
done
echo "[ls31] === data parallel q8_0 4K own, 16 users per board ($(date -u +%T) UTC)"
for n in node1 node2; do
    $SSH $n "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh ls31dp16_${n} '$DP' > /dev/null 2>&1 < /dev/null & disown"
done
sleep 30
for i in $(seq 1 720); do   # up to 4 h
    b=0; for n in node1 node2; do busy $n ls31dp16_ && b=1; done
    [ $b -eq 0 ] && break; sleep 20
done
for n in node1 node2; do
    echo "===== $n"
    $SSH $n 'cd ~/llama.cpp/results; f=$(ls -t ls31dp16_*.log | head -1); echo $f; grep -E "^# (start|exit)|killed" $f; grep -E "^\|" ${f%.log}.out; m=${f%.log}.mem; echo "min avail MiB: $(grep -o "avail_kb=[0-9]*" $m | cut -d= -f2 | sort -n | head -1 | awk "{print int(\$1/1024)}") tmax $(grep -o "tmax=[0-9]*" $m | cut -d= -f2 | sort -n | tail -1)"'
done
echo "[ls31] === pipeline split 31 ($(date -u +%T) UTC)"
PP_MODEL=$M PP_ENV="$ENVP" bash pp_run.sh ls31pp "--n-seq 64 --ctx-seq 4096 --kv-type q8_0" \
    "--prefix 4000 --distinct --configs 32x2,48x3,64x4" 31 21600
echo "[ls31] all done ($(date -u +%T) UTC)"
