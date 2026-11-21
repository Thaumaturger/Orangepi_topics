#!/bin/bash
# Re-measure capacity after the NPU driver (aipu, ~6 GiB) is unloaded at boot (unload-npu.service, 2026-11-21).
# Same tool and settings as 6.11 / 6.13 (llama-cap-test, dio, reserve 1 GiB, swa_full=false), so results compare directly.
# Then one short-context pipeline speed check (32x2, split 33) to confirm speed is unchanged.
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
MODEL=models/gemma-4-31B-it-Q4_0.gguf
CAP="taskset -c 0,1,6-11 /home/orangepi/llama.cpp-pp/build-pp/bin/llama-cap-test -m $MODEL --ctx 1024,4096,8192,32768 --reserve-mib 1024 -t 8"
UP="--users 1,2,4,8,12,16,24,32,40,48,64,80,96,128,160"
UF="--users 1,2,3,4,5,6,8,10,12,16,20,24,32"
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh' >/dev/null"; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 255 ]; }
for n in node1 node2; do
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-cap-test >/dev/null' && { echo "[cap] $n busy, abort"; exit 1; }
    $SSH $n 'grep -q "^aipu " /proc/modules' && { echo "[cap] $n aipu loaded, abort"; exit 2; }
    $SSH $n "cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort -u" | grep -qx performance || { echo "[cap] $n governor not performance, abort"; exit 3; }
done
run() {  # node name cmd
    $SSH $1 "cd ~/llama.cpp; dd if=$MODEL iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh $2 '$3' > /dev/null 2>&1 < /dev/null & disown"
}
wait_both() { sleep 20; for i in $(seq 1 120); do b=0; for n in node1 node2; do busy $n && b=1; done; [ $b -eq 0 ] && return; sleep 15; done; }
show() { $SSH $1 "cd ~/llama.cpp/results; f=\$(ls -t $2_*.log | head -1); echo \"== $1 \$f\"; grep -E '^# (mem|exit)|killed' \$f; grep -E '^\[(load|result)\]|per user' \${f%.log}.out"; }
echo "[cap] start $(date -u +%T) UTC"
run node1 npq8_front33 "$CAP -a 0 -b 33 --kv-type q8_0 $UP"
run node2 npq8_back33  "$CAP -a 33 -b 60 --kv-type q8_0 $UP"
wait_both; show node1 npq8_front33; show node2 npq8_back33
run node1 npf16_front33 "$CAP -a 0 -b 33 $UP"
run node2 npq8_full     "$CAP --kv-type q8_0 $UF"
wait_both; show node1 npf16_front33; show node2 npq8_full
run node1 npf16_full    "$CAP $UF"
run node2 npf16_back33  "$CAP -a 33 -b 60 $UP"
wait_both; show node1 npf16_full; show node2 npf16_back33
echo "[cap] capacity done $(date -u +%T) UTC"
PP_ENV="OMP_WAIT_POLICY=ACTIVE" bash "$(dirname "$0")/pp_run.sh" npspd "--n-seq 32 --ctx-seq 256" "--configs 32x2,32x2" 33 2400
echo "[cap] all done $(date -u +%T) UTC"
