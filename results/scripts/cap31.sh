#!/bin/bash
# 6.27 part 3: capacity of the pipeline stages at split 31 (embq4 model), q8_0 and f16, reserve 1 GB.
# Split 32 (6.25): front [0,32) q8_0 81/64/50/22 (the limit), back [32,60) 98/75/58/24.
# Split 31 was +1.6-1.9% in long context (6.27) and -1.1-1.8% in short context (6.25); capacity decides the default.
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
fails=0
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh' >/dev/null"; local rc=$?
    if [ $rc -eq 255 ]; then fails=$((fails+1)); [ $fails -ge 30 ] && { echo "[cap31] ssh failing for 10 min, abort"; exit 9; }; return 0; fi
    fails=0; [ $rc -eq 0 ]; }
for n in node1 node2; do
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-cap-test >/dev/null || pgrep -f "^bash /home/orangepi/run_bench.sh" >/dev/null' && { echo "[cap31] $n busy, abort"; exit 1; }
    a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[cap31] $n aipu loaded or ssh failed, abort"; exit 5; }
done
run() { $SSH $1 "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh $2 '$3' > /dev/null 2>&1 < /dev/null & disown"; }
wait_both() { sleep 30; for i in $(seq 1 360); do b=0; for n in node1 node2; do busy $n && b=1; done; [ $b -eq 0 ] && return; sleep 20; done; }
show() { $SSH $1 "cd ~/llama.cpp/results; f=\$(ls -t $2_*.log | head -1); echo \"== $1 \$f\"; grep -E '^# (mem|exit)|killed' \$f; grep -E '^\[(load|result)\]' \${f%.log}.out"; }
CAP="taskset -c 0,1,6-11 /home/orangepi/llama.cpp-pp/build-pp/bin/llama-cap-test -m $M --ctx 1024,4096,8192,32768 --reserve-mib 1024 -t 8"
UP="--users 1,2,4,8,12,16,24,32,40,48,64,80,96,128,160"
echo "[cap31] start $(date -u +%T) UTC"
run node1 c31q8_front "$CAP -a 0 -b 31 --kv-type q8_0 $UP"
run node2 c31q8_back  "$CAP -a 31 -b 60 --kv-type q8_0 $UP"
wait_both; show node1 c31q8_front; show node2 c31q8_back
run node1 c31f16_front "$CAP -a 0 -b 31 $UP"
run node2 c31f16_back  "$CAP -a 31 -b 60 $UP"
wait_both; show node1 c31f16_front; show node2 c31f16_back
echo "[cap31] all done $(date -u +%T) UTC"
