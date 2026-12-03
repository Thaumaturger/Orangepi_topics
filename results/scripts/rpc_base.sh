#!/bin/bash
# 6.28: llama.cpp native RPC baseline on two boards (plan item 4 subset), embq4 model.
# node2 runs ggml-rpc-server (bound to the cluster address only, no -c cache: node1/node2 disks are nearly full);
# node1 runs llama-batched-bench with --rpc and -ngl 28 -> layers [32,60) on node2, [0,32) + output on node1 (like split 32).
# Short context, same shape as 6.25 data parallel (-npp 128 -ntg 32); first npl entry is warm-up.
# Compare: pipeline split 32 32x2 28.29 t/s, DP 32 users 27.15 t/s (6.25), single board B=16 ~13.6 t/s.
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
NGL=${RPC_NGL:-28}
NPL=${RPC_NPL:-1,1,4,8,16,32}
fails=0
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"; local rc=$?
    if [ $rc -eq 255 ]; then fails=$((fails+1)); [ $fails -ge 30 ] && { echo "[rpc] ssh failing for 10 min, abort"; exit 9; }; return 0; fi
    fails=0; [ $rc -eq 0 ]; }
for n in node1 node2; do
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-cap-test >/dev/null || pgrep -x ggml-rpc-server >/dev/null || pgrep -f "^bash /home/orangepi/run_bench.sh" >/dev/null' && { echo "[rpc] $n busy, abort"; exit 1; }
    a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[rpc] $n aipu loaded or ssh failed, abort"; exit 5; }
    $SSH $n "cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort -u" | grep -qx performance || { echo "[rpc] $n governor or ssh, abort"; exit 2; }
done
echo "[rpc] start $(date -u +%T) UTC, ngl $NGL, npl $NPL"
$SSH node2 "cd ~/llama.cpp; setsid nohup bash ~/run_bench.sh rpcsrv 'OMP_WAIT_POLICY=ACTIVE taskset -c 0,1,6-11 ./build-cpu-opt/bin/ggml-rpc-server -H 192.168.137.31 -p 50052 -t 8' > /dev/null 2>&1 < /dev/null & disown"
sleep 5
$SSH node2 'pgrep -a ggml-rpc-server' || { echo "[rpc] server did not start"; exit 3; }
CMD="OMP_WAIT_POLICY=ACTIVE taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-batched-bench -m $M --rpc 192.168.137.31:50052 -ngl $NGL -c 8192 -npp 128 -ntg 32 -npl $NPL -lm dio -t 8"
$SSH node1 "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh rpcb_ngl$NGL '$CMD' > /dev/null 2>&1 < /dev/null & disown"
sleep 30
for i in $(seq 1 540); do busy node1 rpcb_ && { sleep 20; continue; }; break; done   # up to 3 h
$SSH node2 'pkill -x ggml-rpc-server'
sleep 3
$SSH node1 "cd ~/llama.cpp/results; f=\$(ls -t rpcb_ngl${NGL}_*.log | head -1); echo \"== node1 \$f\"; grep -E '^# (start|exit)|killed|offload|RPC|error' \$f | head -20; grep -E '^\|' \${f%.log}.out; m=\${f%.log}.mem; echo \"min avail MiB \$(grep -o 'avail_kb=[0-9]*' \$m | cut -d= -f2 | sort -n | head -1 | awk '{print int(\$1/1024)}') tmax \$(grep -o 'tmax=[0-9]*' \$m | cut -d= -f2 | sort -n | tail -1)\""
$SSH node2 "cd ~/llama.cpp/results; f=\$(ls -t rpcsrv_*.log | head -1); echo \"== node2 \$f\"; grep -E '^# (start|exit)' \$f; tail -5 \${f%.log}.out; m=\${f%.log}.mem; echo \"min avail MiB \$(grep -o 'avail_kb=[0-9]*' \$m | cut -d= -f2 | sort -n | head -1 | awk '{print int(\$1/1024)}') tmax \$(grep -o 'tmax=[0-9]*' \$m | cut -d= -f2 | sort -n | tail -1)\""
echo "[rpc] done $(date -u +%T) UTC"
