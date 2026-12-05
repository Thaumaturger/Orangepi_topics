#!/usr/bin/env python3
"""Make an arrival trace for llama-pp-stage --serve (one line per user: t_arrive_s,prompt_len,gen_len).

  fixed users:      make_trace.py --fixed 60:4000:32 [--fixed 120:0:32 ...] -o trace.csv
                    (prompt_len 0 = the reference prompt, whose generated tokens are checked)
  Poisson arrivals: make_trace.py --poisson 360 --duration 2700 --plen 4000 --glen 256 --seed 1 -o trace.csv
                    (mean gap 360 s, arrivals until 2700 s)
"""
import argparse
import random

ap = argparse.ArgumentParser()
ap.add_argument("--fixed", action="append", default=[], help="t:prompt_len:gen_len")
ap.add_argument("--poisson", type=float, help="mean gap between arrivals, s")
ap.add_argument("--duration", type=float, default=2700.0, help="last possible arrival, s (Poisson)")
ap.add_argument("--start", type=float, default=0.0, help="first possible arrival, s (Poisson)")
ap.add_argument("--plen", type=int, default=4000)
ap.add_argument("--glen", type=int, default=256)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args()

rows = []
for f in a.fixed:
    t, p, g = f.split(":")
    rows.append((float(t), int(p), int(g)))
if a.poisson:
    rnd = random.Random(a.seed)
    t = a.start
    while True:
        t += rnd.expovariate(1.0 / a.poisson)
        if t > a.duration:
            break
        rows.append((t, a.plen, a.glen))
rows.sort()
with open(a.out, "w", newline="\n") as f:
    f.write("# t_arrive_s,prompt_len,gen_len\n")
    for t, p, g in rows:
        f.write(f"{t:.1f},{p},{g}\n")
print(f"{a.out}: {len(rows)} users" + (f", first {rows[0][0]:.1f} s, last {rows[-1][0]:.1f} s" if rows else ""))
