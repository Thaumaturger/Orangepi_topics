#!/bin/bash
# 6.24 second run: the first run (pp_mb16.sh) was cut by a shutdown during the 56x2 prefill (2026-11-26 20:17 UTC).
# Prefixes are lost with the KV cache, so all users are filled again; configs in ascending R:
#   32x2 (16/mb, repeat), 48x3 (16/mb, repeat), 56x2 (28/mb), 60x2 (30/mb, 6.22 11.69), 60x3 (20/mb)
cd "$(dirname "$0")"
for n in node1 node2; do
    a=$(ssh -o BatchMode=yes $n 'grep -c "^aipu " /proc/modules')
    [ "$a" = "0" ] || { echo "[mb16b] $n aipu loaded ($a), abort"; exit 5; }
done
PP_ENV="OMP_WAIT_POLICY=ACTIVE" bash pp_run.sh ppmb16b "--n-seq 60 --ctx-seq 4096 --kv-type q8_0" \
    "--prefix 4000 --distinct --configs 32x2,48x3,56x2,60x2,60x3" 33 21600
