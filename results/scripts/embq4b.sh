#!/bin/bash
# Plan item 7, part 2 (after embq4.sh: pipeline short 32x2 27.49 t/s, front busy 99% / back 91%).
# 1. Data parallel short context, same settings on both boards at once: node1 original model, node2 embq4 model
#    (OMP_WAIT_POLICY=ACTIVE, -c 4096 as in 6.15; 8 / 16 users per board).
# 2. Pipeline short with embq4 at split 32 and 31 (the back stage now has slack).
# 3. Capacity of the front / back stages at split 32 (q8_0 and f16).
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M0=models/gemma-4-31B-it-Q4_0.gguf
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh' >/dev/null"; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 255 ]; }
for n in node1 node2; do
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-cap-test >/dev/null || pgrep -x llama-quantize >/dev/null' && { echo "[e4b] $n busy, abort"; exit 1; }
    a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[e4b] $n aipu loaded, abort"; exit 5; }
done
run() { $SSH $1 "cd ~/llama.cpp; dd if=$4 iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh $2 '$3' > /dev/null 2>&1 < /dev/null & disown"; }
wait_both() { sleep 30; for i in $(seq 1 360); do b=0; for n in node1 node2; do busy $n && b=1; done; [ $b -eq 0 ] && return; sleep 15; done; }
echo "[e4b] start $(date -u +%T) UTC"
DP="OMP_WAIT_POLICY=ACTIVE taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-batched-bench -c 4096 -npp 128 -ntg 32 -npl 1,8,16,16 -lm dio -t 8"
run node1 e4dp_orig "$DP -m $M0" $M0
run node2 e4dp_embq4 "$DP -m $M" $M
wait_both
for p in "node1 e4dp_orig" "node2 e4dp_embq4"; do set -- $p
    $SSH $1 "cd ~/llama.cpp/results; f=\$(ls -t $2_*.log | head -1); echo \"== $1 \$f\"; grep -E '^# (start|exit)|killed' \$f; grep -E '^\|' \${f%.log}.out"
done
for S in 32 31; do
    PP_MODEL=$M PP_ENV="OMP_WAIT_POLICY=ACTIVE" bash pp_run.sh e4spd$S "--n-seq 64 --ctx-seq 256" "--configs 32x2,64x2" $S 3600
done
CAP="taskset -c 0,1,6-11 /home/orangepi/llama.cpp-pp/build-pp/bin/llama-cap-test -m $M --ctx 1024,4096,8192,32768 --reserve-mib 1024 -t 8"
UP="--users 1,2,4,8,12,16,24,32,40,48,64,80,96,128,160"
show() { $SSH $1 "cd ~/llama.cpp/results; f=\$(ls -t $2_*.log | head -1); echo \"== $1 \$f\"; grep -E '^# (mem|exit)|killed' \$f; grep -E '^\[(load|result)\]' \${f%.log}.out"; }
run node1 e4q8_front32 "$CAP -a 0 -b 32 --kv-type q8_0 $UP" $M
run node2 e4q8_back32  "$CAP -a 32 -b 60 --kv-type q8_0 $UP" $M
wait_both; show node1 e4q8_front32; show node2 e4q8_back32
run node1 e4f16_front32 "$CAP -a 0 -b 32 $UP" $M
run node2 e4f16_back32  "$CAP -a 32 -b 60 $UP" $M
wait_both; show node1 e4f16_front32; show node2 e4f16_back32
echo "[e4b] all done $(date -u +%T) UTC"
