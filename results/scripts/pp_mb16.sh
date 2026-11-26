#!/bin/bash
# 6.24: pipeline long context (q8_0, own 4K prefix per user) with micro-batch sizes chosen from 6.23
# (Q4_0 i8mm gemm: groups of 16 tokens best, then 4, leftovers 1-3 use gemv).
# Configs in ascending R so prefixes are filled incrementally:
#   32x2 (16/mb, anchor vs 6.22 12.95), 48x2 (24/mb, 6.22 12.53), 48x3 (16/mb), 48x4 (12/mb), 56x2 (28/mb)
cd "$(dirname "$0")"
for n in node1 node2; do
    a=$(ssh -o BatchMode=yes $n 'grep -c "^aipu " /proc/modules')
    [ "$a" = "0" ] || { echo "[mb16] $n aipu loaded ($a), abort"; exit 5; }
done
PP_ENV="OMP_WAIT_POLICY=ACTIVE" bash pp_run.sh ppmb16 "--n-seq 56 --ctx-seq 4096 --kv-type q8_0" \
    "--prefix 4000 --distinct --configs 32x2,48x2,48x3,48x4,56x2" 33 21600
