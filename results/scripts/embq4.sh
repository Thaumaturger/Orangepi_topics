#!/bin/bash
# Plan item 7: token embedding (tied with the output layer) requantized Q8_0 -> Q4_0
# (llama-quantize --allow-requantize --pure --token-embedding-type q4_0; the other 410 Q4_0 tensors are copied byte for byte).
# 1428 -> 756 MiB per copy. Front stage holds it as the input embedding, back stage as the LM head.
# Compare with 6.17 / 6.21 (original model, same settings):
#   accuracy: 61-row verify vs f16 reference of the original model (pp_run --ref)
#   short f16 32x2 / 64x2 (6.21 25.17, 6.17 25.24 with OMP_WAIT_POLICY=ACTIVE)
#   capacity q8_0 / f16, front [0,33), back [33,60), full model (6.21)
cd "$(dirname "$0")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
for n in node1 node2; do
    a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[embq4] $n aipu loaded ($a), abort"; exit 5; }
    $SSH $n "test -s ~/llama.cpp/$M && ! pgrep -x llama-quantize >/dev/null" || { echo "[embq4] $n model missing or still quantizing, abort"; exit 6; }
done
echo "[embq4] start $(date -u +%T) UTC"
PP_MODEL=$M PP_ENV="OMP_WAIT_POLICY=ACTIVE" bash pp_run.sh embq4spd "--n-seq 64 --ctx-seq 256" "--configs 32x2,64x2" 33 3600

CAP="taskset -c 0,1,6-11 /home/orangepi/llama.cpp-pp/build-pp/bin/llama-cap-test -m $M --ctx 1024,4096,8192,32768 --reserve-mib 1024 -t 8"
UP="--users 1,2,4,8,12,16,24,32,40,48,64,80,96,128,160"
UF="--users 1,2,3,4,5,6,8,10,12,16,20,24,32"
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh' >/dev/null"; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 255 ]; }
run() { $SSH $1 "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh $2 '$3' > /dev/null 2>&1 < /dev/null & disown"; }
wait_both() { sleep 20; for i in $(seq 1 240); do b=0; for n in node1 node2; do busy $n && b=1; done; [ $b -eq 0 ] && return; sleep 15; done; }
show() { $SSH $1 "cd ~/llama.cpp/results; f=\$(ls -t $2_*.log | head -1); echo \"== $1 \$f\"; grep -E '^# (mem|exit)|killed' \$f; grep -E '^\[(load|result)\]|per user' \${f%.log}.out"; }
run node1 e4q8_front33 "$CAP -a 0 -b 33 --kv-type q8_0 $UP"
run node2 e4q8_back33  "$CAP -a 33 -b 60 --kv-type q8_0 $UP"
wait_both; show node1 e4q8_front33; show node2 e4q8_back33
run node1 e4f16_front33 "$CAP -a 0 -b 33 $UP"
run node2 e4q8_full     "$CAP --kv-type q8_0 $UF"
wait_both; show node1 e4f16_front33; show node2 e4q8_full
run node1 e4f16_full    "$CAP $UF"
run node2 e4f16_back33  "$CAP -a 33 -b 60 $UP"
wait_both; show node1 e4f16_full; show node2 e4f16_back33
echo "[embq4] all done $(date -u +%T) UTC"
