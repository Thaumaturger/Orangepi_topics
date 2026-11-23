#!/bin/bash
# Plan item 1, continued (long_nonpu.sh was cut short: node1 went down during the 18-user data-parallel run,
# 16 users per board finished on both boards). Same settings as long_nonpu.sh:
#  1. pipeline, split 33: 32 / 36 / 48 / 60 users (q8_0, own 4K prefix each)
#  2. data parallel: both boards at once, 18 users per board only.
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
MODEL=models/gemma-4-31B-it-Q4_0.gguf
ENVP="OMP_WAIT_POLICY=ACTIVE"
DP="$ENVP taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-batched-bench -m $MODEL -c 73728 -npp 4000 -ntg 32 -npl 18 -kvu -ctk q8_0 -ctv q8_0 -fa on -lm dio -t 8"
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 255 ]; }
for n in node1 node2; do
    [ "$($SSH $n 'grep -c "^aipu " /proc/modules')" = 0 ] || { echo "[ln] $n aipu loaded, abort"; exit 3; }
done
cd "$(dirname "$0")"
PP_ENV="$ENVP" bash pp_run.sh ppnp "--n-seq 60 --ctx-seq 4096 --kv-type q8_0" "--prefix 4000 --distinct --configs 32x2,36x2,48x2,60x2" 33 21600 || exit 4
echo "[ln] === data parallel q8_0 4K own, 18 users per board ($(date -u +%T) UTC)"
for n in node1 node2; do
    $SSH $n "cd ~/llama.cpp; dd if=$MODEL iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh dpnp18_${n} '$DP' > /dev/null 2>&1 < /dev/null & disown"
done
sleep 30
for i in $(seq 1 720); do   # up to 4 h
    b=0; for n in node1 node2; do busy $n dpnp18_ && b=1; done
    [ $b -eq 0 ] && break; sleep 20
done
for n in node1 node2; do
    echo "===== $n"
    $SSH $n 'cd ~/llama.cpp/results; f=$(ls -t dpnp18_*.log | head -1); echo $f; grep -E "^# (start|exit)|killed" $f; grep -E "^\|" ${f%.log}.out; m=${f%.log}.mem; echo "min avail MiB: $(grep -o "avail_kb=[0-9]*" $m | cut -d= -f2 | sort -n | head -1 | awk "{print int(\$1/1024)}") tmax $(grep -o "tmax=[0-9]*" $m | cut -d= -f2 | sort -n | tail -1)"'
done
echo "[ln] all done ($(date -u +%T) UTC)"
