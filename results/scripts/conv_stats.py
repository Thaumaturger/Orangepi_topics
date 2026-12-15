#!/usr/bin/env python3
"""Summarise E4 conversation events (llama-pp-stage --serve with a conversation trace, or dp_conv_load.py).

  conv_stats.py events.csv [more.csv ...] [--re 256]

Columns t,kind,uid,seat,pos,conv,turn,plen,p0. A "fin" row carries plen = prompt tokens processed for that turn and
p0 = tokens kept from the cache. A later turn (turn > 0) that processed more than --re tokens is a re-prefill (its
history was no longer cached). Per file: first-token wait of turn 0, of later turns that kept their cache and of
re-prefilled later turns; token intervals; per-turn TPOT; turn time; makespan; generated tokens per second over the run.
"""
import csv
import sys
from collections import defaultdict

args = [x for x in sys.argv[1:]]
re_thr = 256
if "--re" in args:
    i = args.index("--re")
    re_thr = int(args[i + 1])
    del args[i:i + 2]


def q(v, f):
    v = sorted(v)
    return v[min(len(v) - 1, int(f * (len(v) - 1) + 0.5))] if v else float("nan")


def line(name, v):
    if not v:
        return f"{name}: n 0"
    return (f"{name}: n {len(v)}  mean {sum(v) / len(v):.2f}  p50 {q(v, .5):.2f}  p90 {q(v, .9):.2f}  "
            f"p95 {q(v, .95):.2f}  p99 {q(v, .99):.2f}  max {max(v):.2f}")


for path in args:
    rows = [r for r in csv.DictReader(open(path)) if r.get("p0") not in (None, "")]
    arr, first, fin, turn, proc, kept = {}, {}, {}, {}, {}, {}
    toks = defaultdict(list)
    n_evict = 0
    for r in rows:
        t, k, uid = float(r["t"]), r["kind"], int(r["uid"])
        if k == "evict":
            n_evict += 1
            continue
        if uid < 0:
            continue
        turn[uid] = int(r["turn"])
        if k == "arr":
            arr[uid] = t
        elif k == "first":
            first[uid] = t
            toks[uid].append(t)
        elif k == "tok":
            toks[uid].append(t)
        elif k == "fin":
            fin[uid] = t
            proc[uid], kept[uid] = int(r["plen"]), int(r["p0"])
    t_end = max(float(r["t"]) for r in rows) if rows else 0.0
    w0, wk, wr, dur, iv, tpot = [], [], [], [], [], []
    re_tok = 0
    for u in arr:
        if u not in first:
            continue
        w = first[u] - arr[u]
        if turn[u] == 0:
            w0.append(w)
        elif proc.get(u, 0) > re_thr:
            wr.append(w)
            re_tok += proc[u]
        else:
            wk.append(w)
        if turn[u] > 0 and u in fin:
            dur.append(fin[u] - arr[u])
        ts = toks[u]
        iv += [b - c for c, b in zip(ts, ts[1:])]
        if len(ts) > 1:
            tpot.append((ts[-1] - ts[0]) / (len(ts) - 1))
    n_gen = sum(len(v) for v in toks.values())
    print(f"== {path}: {len(arr)} turns arrived, {len(fin)} finished, run {t_end:.1f} s, "
          f"generated {n_gen} tok ({n_gen / t_end if t_end else 0:.2f} t/s)")
    print(f"  re-prefills: {len(wr)} later turns ({re_tok} tok); evictions logged: {n_evict}")
    print("  " + line("first-token wait s, turn 0            ", w0))
    print("  " + line("first-token wait s, later, cache kept ", wk))
    print("  " + line("first-token wait s, later, re-prefill ", wr))
    print("  " + line("first-token wait s, all later turns   ", wk + wr))
    print("  " + line("turn time s (arrival to last token), later", dur))
    print("  " + line("token interval s                      ", iv))
    print("  " + line("TPOT s/token per turn (first->last)   ", tpot))
    last_fin = max(fin.values()) if fin else 0.0
    print(f"  makespan (last turn finished) {last_fin:.1f} s; unfinished turns {len(arr) - len(fin)}")
    samples = []
    t = 0.0
    while t <= t_end:
        busy = sum(1 for u in arr if arr[u] <= t and fin.get(u, 1e18) > t)
        samples.append(f"{t:.0f}:{busy}")
        t += 600.0
    print("  turns in progress every 600 s: " + " ".join(samples))
