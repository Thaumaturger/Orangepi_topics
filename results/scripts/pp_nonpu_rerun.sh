#!/bin/bash
# Plan item 1: pipeline part again (the 11/23 05:47 UTC run was lost when node1 was switched off by accident).
# Waits for the 18-user data-parallel run (dpnp18_) to finish on both boards, then runs the same pipeline sweep.
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
busy() { $SSH $1 "pgrep -f '^bash /home/orangepi/run_bench.sh $2' >/dev/null"; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 255 ]; }
for i in $(seq 1 720); do
    b=0; for n in node1 node2; do busy $n dpnp18_ && b=1; done
    [ $b -eq 0 ] && break; sleep 20
done
sleep 60
for n in node1 node2; do
    [ "$($SSH $n 'grep -c "^aipu " /proc/modules')" = 0 ] || { echo "[rr] $n aipu loaded, abort"; exit 3; }
done
cd "$(dirname "$0")"
PP_ENV="OMP_WAIT_POLICY=ACTIVE" bash pp_run.sh ppnp2 "--n-seq 60 --ctx-seq 4096 --kv-type q8_0" "--prefix 4000 --distinct --configs 32x2,36x2,48x2,60x2" 33 21600
echo "[rr] all done ($(date -u +%T) UTC)"
