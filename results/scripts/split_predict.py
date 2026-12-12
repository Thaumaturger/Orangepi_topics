#!/usr/bin/env python3
"""O6: predict pipeline throughput for other split points from one profiled run (llama-pp-stage --prof).

A profiled two-stage run (split S0) gives the generation time of every layer: layers [0, S0) from the first stage's
"[prof first gen seg K]" lines, layers [S0, 60) from the last stage's. For each config of the run:

  stage time  A(s) = O_A + sum(L[0:s]),  B(s) = O_B + sum(L[s:60])
  O_A, O_B    = measured busy time (busy % x generation time) minus the profiled layers of that stage
                (graph setup, embedding lookup / output norm + LM head, copies, argmax, socket I/O)
  t_gen(s)    = max(A(s), B(s)) / u,  u = the bottleneck stage's busy fraction at S0

Capacity: per stage (usable memory - weights) / KV per user; usable memory per board is fitted from llama-cap-test
(split 31, q8_0) and predicts split 32 exactly (6.34).

and for k stages (k >= 2, at least k micro-batches) the best split points [s1 < s2 < ... ] minimise the largest
stage time; a middle stage gets overhead O_mid = O_A (no embedding lookup, but it receives and sends hidden states).
Layer weight bytes and KV bytes per token come from the model header (--gguf-json, made by gguf_hdr.py).

usage: split_predict.py --first first.out --last last.out [--s0 31] [--validate 32:28.29,28.33 33:27.49,27.40]
                        [--gguf-json layers.json] [--stages 3,4]
"""
import argparse, itertools, json, re

CFG = re.compile(r'^\[config +(\d+)x(\d+)\].*?time ([\d.]+) s +-> ([\d.]+) t/s total.*?busy A (\d+)%.*?B (\d+)%')
PROF = re.compile(r'^\[prof (\w+) (gen|prefill) seg (\d+)\] n_dec (\d+) n_tok (\d+) wall ([\d.]+) pre ([\d.]+) '
                  r'tail ([\d.]+) post ([\d.]+) layers(.*)$')


def parse(path):
    cfgs, prof, last_cfg = [], {}, None
    for line in open(path, encoding='utf-8', errors='replace'):
        m = CFG.match(line)
        if m:
            R, M, t, tps, ba, bb = m.groups()
            last_cfg = {'R': int(R), 'M': int(M), 't_gen': float(t), 'tps': float(tps), 'busy_a': int(ba) / 100,
                        'busy_b': int(bb) / 100, 'seg': None}
            mp = re.search(r'prefix (\d+) tok \w+ \((\d+) new seq\) ([\d.]+) s \| prefill ([\d.]+) s', line)
            if mp:
                last_cfg['t_prefix'] = float(mp.group(3)); last_cfg['t_prefill'] = float(mp.group(4))
            cfgs.append(last_cfg)
            continue
        m = PROF.match(line)
        if m:
            role, ph, seg = m.group(1), m.group(2), int(m.group(3))
            lay = {int(a): float(b) for a, b in (x.split(':') for x in m.group(10).split())}
            prof[(seg, ph)] = {'n_dec': int(m.group(4)), 'n_tok': int(m.group(5)), 'wall': float(m.group(6)),
                               'pre': float(m.group(7)), 'tail': float(m.group(8)), 'post': float(m.group(9)), 'layers': lay}
            # the first stage dumps a config's profile at the next KV reset, i.e. after its [config] line
            if role == 'first' and ph == 'gen' and last_cfg is not None and last_cfg['seg'] is None:
                last_cfg['seg'] = seg
    return cfgs, prof


def model_for(cfg, pf, pl, s0, n_layer):
    L = [0.0] * n_layer
    for il, t in pf['layers'].items(): L[il] = t
    for il, t in pl['layers'].items(): L[il] = t
    A = cfg['busy_a'] * cfg['t_gen']
    B = cfg['busy_b'] * cfg['t_gen']
    O_A = A - sum(L[:s0])
    O_B = B - sum(L[s0:])
    u = max(cfg['busy_a'], cfg['busy_b'])
    return L, O_A, O_B, u


def predict_two(L, O_A, O_B, u, s):
    A = O_A + sum(L[:s]); B = O_B + sum(L[s:])
    return A, B, max(A, B) / u


def best_k(L, O_first, O_mid, O_last, k, top=5):
    n = len(L)
    pre = [0.0]
    for x in L: pre.append(pre[-1] + x)
    res = []
    for cuts in itertools.combinations(range(1, n), k - 1):
        b = (0,) + cuts + (n,)
        times = []
        for i in range(k):
            o = O_first if i == 0 else (O_last if i == k - 1 else O_mid)
            times.append(o + pre[b[i + 1]] - pre[b[i]])
        res.append((max(times), cuts, times))
    res.sort()
    return res[:top]


def stage_mem(W, a, b, n_layer):
    """weights (MiB) of layers [a, b) plus token_embd on the first stage and the tied LM head on the last"""
    p = W['per_layer_bytes']
    w = sum(p[a:b]) / 2**20
    emb = W['other']['token_embd.weight'][2] / 2**20
    if a == 0: w += emb
    if b == n_layer: w += emb
    return w


def kv_per_user(W, a, b, L, bpe):
    """KV MiB per user with L tokens: sliding-window layers keep min(L, window) cells, full-attention layers L"""
    m = W['meta']
    win = m['gemma4.attention.sliding_window']
    swa = m['gemma4.attention.sliding_window_pattern']
    hkv = m['gemma4.attention.head_count_kv']
    tot = 0.0
    for il in range(a, b):
        if swa[il]:
            tot += min(L, win) * hkv[il] * m['gemma4.attention.key_length_swa'] * 2 * bpe
        else:
            tot += L * hkv[il] * m['gemma4.attention.key_length'] * 2 * bpe
    return tot / 2**20


def capacity(W, bounds, n_layer, L, bpe, usable):
    """users that fit: per stage (usable - weights) / KV per user; the pipeline holds the minimum over stages"""
    caps = []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        caps.append(int((usable - stage_mem(W, a, b, n_layer)) // kv_per_user(W, a, b, L, bpe)))
    return min(caps), caps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--first', required=True)
    ap.add_argument('--last', required=True)
    ap.add_argument('--s0', type=int, default=31)
    ap.add_argument('--n-layer', type=int, default=60)
    ap.add_argument('--validate', nargs='*', default=[], help='split:tps_cfg1,tps_cfg2,... (measured, in config order)')
    ap.add_argument('--splits', default='28,29,30,31,32,33,34,35')
    ap.add_argument('--stages', default='3,4')
    ap.add_argument('--gguf-json')
    ap.add_argument('--usable-mib', type=float, default=29500.0,
                    help='memory per board for weights + KV (fitted from llama-cap-test at split 31, 6.34)')
    ap.add_argument('--kv-bpe', type=float, default=34 / 32, help='KV bytes per element (q8_0 34/32, f16 2)')
    ap.add_argument('--cap-ctx', default='1024,4096,8192,32768')
    a = ap.parse_args()
    cfgs, pf = parse(a.first)
    _, pl = parse(a.last)
    val = {}
    for v in a.validate:
        s, xs = v.split(':'); val[int(s)] = [float(x) for x in xs.split(',')]
    W = None
    if a.gguf_json:
        W = json.load(open(a.gguf_json))
    for ci, cfg in enumerate(cfgs):
        seg = cfg['seg']
        if seg is None or (seg, 'gen') not in pf or (seg, 'gen') not in pl:
            print(f"config {cfg['R']}x{cfg['M']}: no profile"); continue
        L, O_A, O_B, u = model_for(cfg, pf[(seg, 'gen')], pl[(seg, 'gen')], a.s0, a.n_layer)
        G = pf[(seg, 'gen')]['n_dec']  # micro-batch decodes during generation
        tok = cfg['tps'] * cfg['t_gen']  # generated tokens
        print(f"\n== config {cfg['R']}x{cfg['M']} (seg {seg}): measured {cfg['tps']:.2f} t/s at split {a.s0}, "
              f"busy {cfg['busy_a']:.0%} / {cfg['busy_b']:.0%}, t_gen {cfg['t_gen']:.2f} s, {G} micro-batch steps")
        swa = [t for i, t in enumerate(L) if (i % 6) != 5]
        full = [t for i, t in enumerate(L) if (i % 6) == 5]
        print(f"   per micro-batch step: SWA layer {1e3 * sum(swa) / len(swa) / G:.2f} ms (min {1e3 * min(swa) / G:.2f}, "
              f"max {1e3 * max(swa) / G:.2f}), full-attention layer {1e3 * sum(full) / len(full) / G:.2f} ms, "
              f"O_A {1e3 * O_A / G:.2f} ms, O_B {1e3 * O_B / G:.2f} ms, layer-0 pre {1e3 * pf[(seg, 'gen')]['pre'] / G:.2f}, "
              f"last tail (norm + LM head) {1e3 * pl[(seg, 'gen')]['tail'] / G:.2f} ms")
        print("   split   A s     B s    pred t/s   measured")
        for s in [int(x) for x in a.splits.split(',')]:
            A, B, t = predict_two(L, O_A, O_B, u, s)
            meas = val.get(s, [None] * len(cfgs))
            ms = f"{meas[ci]:.2f} ({100 * (tok / t / meas[ci] - 1):+.1f}%)" if ci < len(meas) and meas[ci] else ''
            if s == a.s0: ms = f"{cfg['tps']:.2f} (calibration)"
            print(f"   {s:5d} {A:7.2f} {B:7.2f}  {tok / t:8.2f}   {ms}")
        pp_f, pp_l = pf.get((seg, 'prefill')), pl.get((seg, 'prefill'))
        if pp_f and pp_l:
            # prefill (prompts + prefix): stage time = decode wall of that stage, split into layers + rest; the
            # stages overlap, so the prefill time follows the slower stage (calibrated at s0)
            Lp = [0.0] * a.n_layer
            for il, t in pp_f['layers'].items(): Lp[il] = t
            for il, t in pp_l['layers'].items(): Lp[il] = t
            PA = pp_f['wall'] - sum(Lp[:a.s0]); PB = pp_l['wall'] - sum(Lp[a.s0:])
            T0 = cfg.get('t_prefix', 0.0) + cfg.get('t_prefill', 0.0)
            m0 = max(PA + sum(Lp[:a.s0]), PB + sum(Lp[a.s0:]))
            fl = [t for i, t in enumerate(Lp) if (i % 6) == 5]; sl = [t for i, t in enumerate(Lp) if (i % 6) != 5]
            print(f"   prefill: {pp_f['n_tok']} tokens, measured {T0:.1f} s (stage walls {pp_f['wall']:.1f} / {pp_l['wall']:.1f} s); "
                  f"per token SWA layer {1e3 * sum(sl) / len(sl) / pp_f['n_tok']:.3f} ms, full-attention layer "
                  f"{1e3 * sum(fl) / len(fl) / pp_f['n_tok']:.3f} ms, LM head {1e3 * pp_l['tail'] / pp_f['n_tok']:.3f} ms")
            print("   split   prefill A s   B s     pred prefill s   gen t/s (pred)")
            for sp in [int(x) for x in a.splits.split(',')]:
                A = PA + sum(Lp[:sp]); B = PB + sum(Lp[sp:])
                _, _, tg = predict_two(L, O_A, O_B, u, sp)
                print(f"   {sp:5d}   {A:9.1f} {B:9.1f}   {T0 * max(A, B) / m0:10.1f}       {tok / tg:6.2f}")
        for k in [int(x) for x in a.stages.split(',') if x]:
            print(f"   best {k}-stage splits (largest stage time per micro-batch step, ms):")
            for tmax, cuts, times in best_k(L, O_A, O_A, O_B, k):
                cap = ''
                if W:
                    bounds = [0] + list(cuts) + [a.n_layer]
                    cap = '  users ' + ' / '.join(str(capacity(W, bounds, a.n_layer, int(c), a.kv_bpe, a.usable_mib)[0])
                                                  for c in a.cap_ctx.split(','))
                print(f"     {list(cuts)}  max {1e3 * tmax / G:.1f}  stages " + ' / '.join(f"{1e3 * x / G:.1f}" for x in times) + cap)
    if W:
        ctxs = [int(c) for c in a.cap_ctx.split(',')]
        print(f"\ncapacity (users per {'/'.join(map(str, ctxs))} tokens, KV {a.kv_bpe:.4f} B/elem, usable {a.usable_mib:.0f} MiB per board):")
        print("   one board (data parallel, per board): " + ' / '.join(str(capacity(W, [0, a.n_layer], a.n_layer, c, a.kv_bpe, a.usable_mib)[0]) for c in ctxs))
        for s in [int(x) for x in a.splits.split(',')]:
            print(f"   2 stages, split {s}: " + ' / '.join(str(capacity(W, [0, s, a.n_layer], a.n_layer, c, a.kv_bpe, a.usable_mib)[0]) for c in ctxs))
        p = W['per_layer_bytes']
        print(f"\nweights: SWA layer {p[0] / 2**20:.1f} MiB, full-attention layer {p[5] / 2**20:.1f} MiB, "
              f"token_embd {W['other']['token_embd.weight'][2] / 2**20:.1f} MiB (first stage; also the LM head on the last)")


if __name__ == '__main__':
    main()
