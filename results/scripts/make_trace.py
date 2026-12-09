#!/usr/bin/env python3
"""Make an arrival trace for llama-pp-stage --serve (one line per user: t_arrive_s,prompt_len,gen_len).

  fixed users:      make_trace.py --fixed 60:4000:32 [--fixed 120:0:32 ...] -o trace.csv
                    (prompt_len 0 = the reference prompt, whose generated tokens are checked)
  Poisson arrivals: make_trace.py --poisson 360 --duration 2700 --plen 4000 --glen 256 --seed 1 -o trace.csv
                    (mean gap 360 s, arrivals until 2700 s)
  conversations:    make_trace.py --conv 64 --turns 6 --first 1000 --msg 64 --glen 128 --think 300 --spread 1800 --seed 1 -o conv.csv
                    (one line per turn: conv,turn,t,msg_len,gen_len; turn 0 starts uniformly in [0, spread) s,
                    a later turn's t is the think time after the previous turn finished, exponential with mean
                    --think and at least --think-min)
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
ap.add_argument("--conv", type=int, help="number of conversations (multi-turn trace)")
ap.add_argument("--turns", type=int, default=6)
ap.add_argument("--first", type=int, default=1000, help="first message length, tokens")
ap.add_argument("--msg", type=int, default=64, help="later message length, tokens")
ap.add_argument("--think", type=float, default=300.0, help="mean think time between turns, s")
ap.add_argument("--think-min", type=float, default=30.0)
ap.add_argument("--spread", type=float, default=1800.0, help="first turns start uniformly in [0, spread) s")
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args()

if a.conv:
    rnd = random.Random(a.seed)
    lines = []
    for c in range(a.conv):
        lines.append((c, 0, rnd.uniform(0.0, a.spread), a.first, a.glen))
        for k in range(1, a.turns):
            lines.append((c, k, max(a.think_min, rnd.expovariate(1.0 / a.think)), a.msg, a.glen))
    with open(a.out, "w", newline="\n") as f:
        f.write("# conv,turn,t_s,msg_len,gen_len (turn 0: start time; later turns: think time after the previous turn)\n")
        for c, k, t, m, g in lines:
            f.write(f"{c},{k},{t:.1f},{m},{g}\n")
    longest = a.first + a.glen + (a.turns - 1) * (a.msg + a.glen)
    print(f"{a.out}: {a.conv} conversations x {a.turns} turns, longest conversation {longest} tokens")
    raise SystemExit(0)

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
