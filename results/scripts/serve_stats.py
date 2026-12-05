#!/usr/bin/env python3
"""Summarise a llama-pp-stage --serve events file (t,kind,uid,seat,pos; uid -1 = warm user).

  serve_stats.py events_mix48.csv [more.csv ...]

Per file: first-token wait of every trace user (from arrival), token intervals of trace users and of warm
users (before / during / after the window from the first arrival to the last first token), the number of
users waiting for a seat or for their first token over time, and the throughput.
"""
import csv
import sys
from collections import defaultdict


def q(v, f):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(f * (len(v) - 1) + 0.5))]


def line(name, v):
    if not v:
        return f"{name}: n 0"
    return (f"{name}: n {len(v)}  mean {sum(v) / len(v):.2f}  p50 {q(v, .5):.2f}  p90 {q(v, .9):.2f}  "
            f"p99 {q(v, .99):.2f}  max {max(v):.2f}")


for path in sys.argv[1:]:
    # a run that was cut off can end in a partial line: keep complete rows only
    ev = [e for e in csv.DictReader(open(path)) if all(e.get(k) not in (None, "") for k in ("t", "kind", "uid", "seat", "pos"))]
    arr, first, fin = {}, {}, {}
    toks = defaultdict(list)  # (uid, seat) -> token times
    for e in ev:
        t, k, uid, seat = float(e["t"]), e["kind"], int(e["uid"]), int(e["seat"])
        key = (uid, seat) if uid < 0 else (uid, -1)
        if k == "arr":
            arr[uid] = t
        elif k == "first":
            first[uid] = t
            toks[key].append(t)
        elif k == "tok":
            toks[key].append(t)
        elif k == "fin" and uid >= 0:
            fin[uid] = t
    t_end = max(float(e["t"]) for e in ev) if ev else 0.0
    w0 = min(arr.values()) if arr else None
    w1 = max([first.get(u, t_end) for u in arr]) if arr else None
    print(f"== {path}: {len(arr)} trace users, run {t_end:.1f} s" + (f", window {w0:.1f}-{w1:.1f} s" if arr else ""))

    ttft = [first[u] - arr[u] for u in arr if u in first]
    print("  " + line("first-token wait s", ttft) + f"  (no first token: {sum(1 for u in arr if u not in first)})")
    new_iv = [b - a for (uid, _), ts in toks.items() if uid >= 0 for a, b in zip(ts, ts[1:])]
    print("  " + line("new users' token interval s", new_iv))
    warm = {k: ts for k, ts in toks.items() if k[0] < 0}
    if warm:
        pre, win, post = [], [], []
        for ts in warm.values():
            for a, b in zip(ts, ts[1:]):
                (pre if w0 is None or b < w0 else win if b <= w1 else post).append(b - a)
        print(f"  warm users: {len(warm)}")
        print("  " + line("warm interval s, before window", pre))
        print("  " + line("warm interval s, in window    ", win))
        print("  " + line("warm interval s, after window ", post))
        if arr and w1 > w0:
            n_win = sum(1 for ts in warm.values() for t in ts if w0 <= t <= w1)
            print(f"  warm tokens in window: {n_win} ({n_win / len(warm):.1f} per user, {n_win / (w1 - w0):.2f} t/s)")
    n_gen = sum(len(ts) for ts in toks.values())
    print(f"  generated {n_gen} tokens, {n_gen / t_end if t_end else 0:.2f} t/s over the run")
    # users in the system (arrived, not finished) and waiting for a first token, sampled every 60 s
    if arr:
        samples = []
        t = 0.0
        while t <= t_end:
            in_sys = sum(1 for u in arr if arr[u] <= t and fin.get(u, 1e18) > t)
            waiting = sum(1 for u in arr if arr[u] <= t and first.get(u, 1e18) > t)
            samples.append(f"{t:.0f}:{in_sys}/{waiting}")
            t += 300.0
        print("  in system / waiting for first token, every 300 s: " + " ".join(samples))
