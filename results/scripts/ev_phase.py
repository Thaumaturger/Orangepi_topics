"""Split a llama-pp-stage --serve event CSV into prefill-active and decode-only time,
and estimate decode batches (tokens with the same timestamp = one batch).
Usage: python ev_phase.py <ev.csv> [...]"""
import sys, csv, bisect, collections

def analyse(f):
    adm, first, toks, end = {}, {}, [], 0.0
    for r in csv.DictReader(open(f)):
        t = float(r['t']); k = r['kind']; u = r['uid']; end = max(end, t)
        if k == 'adm': adm[u] = t
        elif k == 'first': first[u] = t
        elif k == 'tok': toks.append(r['t'])
    U = []  # union of [admitted, first token] intervals = some prefill in progress
    for a, b in sorted((adm[u], first[u]) for u in adm if u in first):
        if U and a <= U[-1][1]: U[-1][1] = max(U[-1][1], b)
        else: U.append([a, b])
    pre = sum(b - a for a, b in U); starts = [a for a, _ in U]
    def inpre(t):
        i = bisect.bisect_right(starts, t) - 1
        return i >= 0 and t <= U[i][1]
    tf = [float(t) for t in toks]
    tp = sum(1 for t in tf if inpre(t)); td = len(tf) - tp
    b = collections.Counter(toks)
    left = sum(v % 4 for v in b.values())
    print(f"{f}: run {end:.0f} s, prefill-active {pre:.0f} s ({pre/end*100:.0f}%), decode-only {end-pre:.0f} s | "
          f"tok during prefill {tp} ({tp/pre:.2f} t/s), decode-only {td} ({td/(end-pre):.2f} t/s) | "
          f"decode batches {len(b)}, avg {len(tf)/len(b):.2f}, leftover rows (n%4) {left}")

for f in sys.argv[1:]:
    analyse(f)
