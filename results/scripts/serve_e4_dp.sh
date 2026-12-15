#!/bin/bash
# E4 data parallel: one llama-server per board (whole model, NP slots, unified KV of NP x CTX cells, no host RAM
# prompt cache, no context checkpoints), then dp_conv_load.py on this PC replays the conversation trace (conversation c -> board c % 2).
# Context checkpoints: the default 32 per slot each copy a slot's sliding-window KV (~0.3-0.4 GB) and ran both boards out
# of memory at 20 slots (2026-12-08). Stock llama-server 330f0189c, however, cannot reuse a slot's KV without a checkpoint
# while the history is shorter than the 1024-token window (pos_min_thold clamps to 0, so pos_min 0 >= 0 always asks for one).
# SRV defaults to ~/llama.cpp-srv/build-srv/bin/llama-server: 330f0189c + a one-line fix (pos_min > 0 && ...) in
# tools/server/server-context.cpp:4252, so an appended prompt reuses the whole slot KV, as the pipeline does.
# SWAP=1 (O2): servers get --slot-save-path ~/kvswap (emptied first) and dp_conv_load.py --swap NP assigns the slots,
# saving an evicted conversation's KV to disk and restoring it on its next turn instead of re-prefilling it.
# ADMIT=1: dp_conv_load.py --admit NP (admission control: at most NP open conversations per board, each keeps its slot, others queue).
# usage: [SWAP=1|ADMIT=1] serve_e4_dp.sh <name> <trace (local path)> [NP] [CTX] [duration_s]
#   e.g. serve_e4_dp.sh e4dp traces/e4_conv64.csv 24 2304 14400
cd "$(dirname "$0")"
NAME=${1:?name}; TRACE=${2:?trace}; NP=${3:-24}; CTX=${4:-2304}; DUR=${5:-0}
SRV=${SRV:-/home/orangepi/llama.cpp-srv/build-srv/bin/llama-server}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
declare -A IP=([node1]=192.168.137.30 [node2]=192.168.137.31)
for n in node1 node2; do
    $SSH $n 'pgrep -x llama-batched-b >/dev/null || pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-server >/dev/null' && { echo "[dp] $n busy, abort"; exit 1; }
    $SSH $n "cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort -u" | grep -qx performance || { echo "[dp] $n governor not performance, abort"; exit 2; }
    a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[dp] $n aipu loaded, abort"; exit 5; }
done
echo "[dp] === $NAME: np $NP ctx/slot $CTX swap ${SWAP:-0} admit ${ADMIT:-0} server $SRV trace $TRACE ($(date -u +%T) UTC)"
for n in node1 node2; do
    S="OMP_WAIT_POLICY=ACTIVE taskset -c 0,1,6-11 $SRV -m $M -np $NP -kvu --kv-unified-per-slot $CTX --cache-ram 0 --ctx-checkpoints 0 -ctk q8_0 -ctv q8_0 -fa on -lm dio -t 8 -tb 8 --host ${IP[$n]} --port 8080 --no-webui"
    if [ "${SWAP:-0}" = 1 ]; then
        $SSH $n 'mkdir -p ~/kvswap && rm -f ~/kvswap/conv*.bin'
        S="$S --slot-save-path /home/orangepi/kvswap"
    fi
    $SSH $n "cd ~/llama.cpp; dd if=$M iflag=nocache count=0 status=none; setsid nohup bash ~/run_bench.sh ${NAME}_srv '$S' > /dev/null 2>&1 < /dev/null & disown"
done
# wait until both servers answer /health (model load about 4-5 min)
for n in node1 node2; do
    for i in $(seq 1 90); do
        curl -s -m 5 "http://${IP[$n]}:8080/health" | grep -q '"ok"' && break
        $SSH $n "pgrep -x llama-server >/dev/null" || { echo "[dp] $n server exited during load"; break; }
        sleep 10
    done
    echo "[dp] $n: $(curl -s -m 5 http://${IP[$n]}:8080/health) avail MiB $($SSH $n "free -m | awk 'NR==2{print \$7}'")"
done
SW=""; [ "${SWAP:-0}" = 1 ] && SW="--swap $NP --swap-ssh node1,node2 --swap-dir /home/orangepi/kvswap"
[ "${ADMIT:-0}" = 1 ] && SW="--admit $NP"
python dp_conv_load.py --trace "$TRACE" --servers "${IP[node1]}:8080,${IP[node2]}:8080" --events "../raw/serve/${NAME}_ev.csv" ${DUR:+--duration $DUR} $SW
RC=$?
for n in node1 node2; do
    $SSH $n 'p=$(pgrep -x llama-server); [ -n "$p" ] && kill $p; rm -f ~/kvswap/conv*.bin 2>/dev/null; true'
done
sleep 5
for n in node1 node2; do
    $SSH $n "cd ~/llama.cpp/results; f=\$(ls -t ${NAME}_srv_*.log | head -1); echo \"== $n \$f\"; grep -E '^# (start|exit)|killed|n_slots|kv_unified|KV buffer size|error' \$f | head -12; m=\${f%.log}.mem; echo \"min avail MiB \$(grep -o 'avail_kb=[0-9]*' \$m | cut -d= -f2 | sort -n | head -1 | awk '{print int(\$1/1024)}') tmax \$(grep -o 'tmax=[0-9]*' \$m | cut -d= -f2 | sort -n | tail -1) swap_kb max \$(grep -o 'swap_kb=[0-9]*' \$m | cut -d= -f2 | sort -n | tail -1)\""
done
python conv_stats.py "../raw/serve/${NAME}_ev.csv"
echo "[dp] $NAME done rc $RC ($(date -u +%T) UTC)"
