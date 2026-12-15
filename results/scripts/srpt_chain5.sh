#!/bin/bash
# 2026-12-15: E2 overload (Poisson mean gap 240 s, 12 users x 4000-token prompt + 256 generated) with dmix48 and dmix48-srpt
# in one load. Checks the 6.36 guess that -srpt ~ arrival order when every prompt has the same length.
# Same settings as serve_e2.sh (6.29): 16 seats of 4352 tokens, 2 groups, --duration 5400.
cd "$(dirname "$0")"
export PP_ENV="OMP_WAIT_POLICY=ACTIVE"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
for n in node1 node2; do
  $SSH $n 'pgrep -x llama-pp-stage >/dev/null || pgrep -x llama-server >/dev/null' && { echo "[rc5] $n busy, abort"; exit 1; }
  a=$($SSH $n 'grep -c "^aipu " /proc/modules'); [ "$a" = "0" ] || { echo "[rc5] $n aipu loaded or ssh failed, abort"; exit 5; }
done
echo "[rc5] ===== e2srpt_p240 ($(date -u +%T) UTC)"
bash pp_run.sh e2srpt_p240 "--n-seq 16 --ctx-seq 4352 --kv-type q8_0" \
  "--serve --trace results/traces/e2_poisson240.csv --groups 2 --policies dmix48,dmix48-srpt --duration 5400 --no-verify --events results/e2srpt_p240_ev" 31 14000
for p in dmix48 dmix48-srpt; do scp -q node1:llama.cpp/results/e2srpt_p240_ev_$p.csv ../raw/serve/; done
echo "[rc5] all done ($(date -u +%T) UTC)"
