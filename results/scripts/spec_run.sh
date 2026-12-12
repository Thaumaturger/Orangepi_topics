#!/bin/bash
# Single-board speculative decoding (Gemma 4 MTP drafter) on one board. Run ON the board, in the background:
#   [PARS="1 2"] nohup bash ~/spec_run.sh "0 2 3 4" > ~/llama.cpp/results/spec_run_$(date +%m%d_%H%M).txt 2>&1 &
# For each draft length N (0 = no drafter): start llama-server (8 big cores, -np 4, 4096 tokens per slot),
# run spec_bench.py with 1 and with 4 concurrent requests (client on the little cores 2-5), stop the server.
NS=${1:-"0 2 3 4"}
NPRED=${2:-256}
PARS=${PARS:-"1 4"}
RAWF=""; [ -n "$RAW" ] && RAWF="--raw"   # RAW=1: same template text as llama-pp-stage --prompts
M=models/gemma-4-31B-it-Q4_0-embq4.gguf
D=models/mtp-gemma-4-31B-it-Q8_0.gguf
cd ~/llama.cpp || exit 1
for N in $NS; do
    pgrep -x llama-server >/dev/null && { echo "llama-server already running, abort"; exit 1; }
    SPEC=""; [ "$N" != 0 ] && SPEC="-md $D --spec-type draft-mtp --spec-draft-n-max $N"
    S="OMP_WAIT_POLICY=ACTIVE taskset -c 0,1,6-11 ./build-cpu-opt/bin/llama-server -m $M $SPEC -np 4 -c 16384 -fa on -lm dio -t 8 -tb 8 --cache-ram 0 --host 127.0.0.1 --port 8080 --no-webui"
    echo "=== N=$N $(date -u +%T) $S"
    bash ~/run_bench.sh spec_n${N}_srv "$S" > /dev/null &
    RB=$!
    for i in $(seq 1 120); do
        curl -s -m 5 http://127.0.0.1:8080/health | grep -q '"ok"' && break
        kill -0 $RB 2>/dev/null || { echo "server exited during load"; break; }
        sleep 10
    done
    echo "ready $(date -u +%T): $(curl -s -m 5 http://127.0.0.1:8080/health) avail MiB $(free -m | awk 'NR==2{print $7}')"
    for P in $PARS; do
        taskset -c 2-5 python3 ~/spec_bench.py --par $P --n $NPRED $RAWF --out results/spec${RAW:+raw}_n${N}_p${P}_$(date +%m%d_%H%M).json
    done
    pkill -x llama-server; wait $RB
    echo "server log: $(ls -t results/spec_n${N}_srv_*.log | head -1)"
    sleep 5
done
echo "=== done $(date -u +%T)"
