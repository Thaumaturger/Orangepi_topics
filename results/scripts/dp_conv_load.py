#!/usr/bin/env python3
"""E4 data-parallel load: replay a conversation trace (make_trace.py --conv) against llama-server instances.

  dp_conv_load.py --trace traces/e4_conv64.csv --servers 192.168.137.30:8080,192.168.137.31:8080 \
                  --events dp_ev.csv [--duration 14400]

Conversation c always goes to server c % n_servers (one board holds a conversation, like data parallel).
Every turn sends the conversation's whole token history + the new message as token ids to /completion with
cache_prompt, greedy sampling, ignore_eos and stream, so the server reuses what its slot still holds and
re-prefills the rest. Turn 0 starts at its trace time; a later turn starts its think time after the previous turn
of the same conversation finished (closed loop, the same rule as llama-pp-stage --serve).

The events file has the columns of llama-pp-stage --serve (t,kind,uid,seat,pos,conv,turn,plen,p0), seat = server
index. The "fin" row carries plen = prompt tokens the server processed (timings.prompt_n) and p0 = prompt tokens it
reused from its cache, so a turn > 0 with a small p0 is a re-prefill.

--swap NP (O2): this script assigns the NP slots of every server itself (id_slot). A conversation goes back to the
slot that still holds it; otherwise it takes an empty slot or the least recently used idle one. Before that slot is
given away, its conversation's KV is saved to the server's disk (POST /slots/<id>?action=save, needs llama-server
--slot-save-path), and a conversation that was saved is restored into its new slot (action=restore) before its
turn is sent, so it does not re-prefill. After a restore the file is deleted (--swap-ssh host list, ssh rm), so a
board holds at most (its conversations - NP) files. Events "save" / "restore": pos = tokens, plen = time in ms.

--admit NP (admission control): at most NP conversations per server are open at a time. A conversation waits for a
free slot before its turn 0 (event "adm" when it gets one; the wait counts in its first-token wait), keeps that slot
(id_slot) for all its turns, and frees it after its last turn. So no turn re-prefills; the cost is the queue.
"""
import argparse
import http.client
import json
import random
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--trace", required=True)
ap.add_argument("--servers", required=True, help="host:port,host:port,...")
ap.add_argument("--events", required=True)
ap.add_argument("--duration", type=float, default=0.0, help="stop starting turns after this many seconds")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--swap", type=int, default=0, help="O2: slots per server; save/restore evicted conversations")
ap.add_argument("--admit", type=int, default=0, help="slots per server; conversations wait for a free one, keep it")
ap.add_argument("--swap-ssh", default="", help="ssh host of every server (comma separated), to delete restored files")
ap.add_argument("--swap-dir", default="/home/orangepi/kvswap", help="--slot-save-path of the servers")
a = ap.parse_args()

servers = [s.strip() for s in a.servers.split(",") if s.strip()]

# trace: conv,turn,t,msg_len,gen_len, sorted by conversation then turn (uid = line index, as in llama-pp-stage)
rows = []
for line in open(a.trace):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    c, k, t, m, g = line.split(",")
    rows.append((int(c), int(k), float(t), int(m), int(g)))
rows.sort(key=lambda r: (r[0], r[1]))
convs = {}
for uid, r in enumerate(rows):
    convs.setdefault(r[0], []).append((uid,) + r)


def post(server, path, body, stream=False):
    host, port = server.rsplit(":", 1)
    conn = http.client.HTTPConnection(host, int(port), timeout=None)
    conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"{server}{path}: HTTP {resp.status} {resp.read()[:300]!r}")
    return conn, resp


# token pool for messages: tokenize a fixed text once (the content does not change the speed of a dense model)
words = ("the cluster of single board computers runs a large language model split into stages, and every stage "
         "keeps the cache of each conversation so that a later question only needs its new words. ").split()
rnd = random.Random(a.seed)
text = " ".join(rnd.choice(words) + (str(i % 97) if i % 11 == 0 else "") for i in range(6000))
conn, resp = post(servers[0], "/tokenize", {"content": text})
pool = json.loads(resp.read())["tokens"]
conn.close()
pool = [t if isinstance(t, int) else t["id"] for t in pool]
if len(pool) < 2000:
    sys.exit("token pool too small")
print(f"[dp] {len(rows)} turns in {len(convs)} conversations, {len(servers)} servers, token pool {len(pool)}", flush=True)

lock = threading.Lock()
ev = open(a.events, "w", newline="\n")
ev.write("t,kind,uid,seat,pos,conv,turn,plen,p0\n")
t0 = time.monotonic()
errors = []


def now():
    return time.monotonic() - t0


def event(t, kind, uid, seat, pos, conv, turn, plen, p0):
    with lock:
        ev.write(f"{t:.4f},{kind},{uid},{seat},{pos},{conv},{turn},{plen},{p0}\n")


class Board:
    """O2 slot manager of one server: which conversation every slot holds, which are busy, which are on disk."""

    def __init__(self, idx, n):
        self.idx, self.n = idx, n
        self.conv = [None] * n        # conversation whose KV the slot holds
        self.busy = [False] * n
        self.t_last = [0.0] * n
        self.saved, self.saving = set(), set()
        self.cv = threading.Condition()

    def acquire(self, c):
        with self.cv:
            while True:
                if c in self.saving:          # its own save is still being written
                    self.cv.wait()
                    continue
                if c in self.conv:
                    s = self.conv.index(c)
                    if not self.busy[s]:
                        self.busy[s] = True
                        return s, None, False
                free = [s for s in range(self.n) if not self.busy[s]]
                if not free:
                    self.cv.wait()
                    continue
                empty = [s for s in free if self.conv[s] is None]
                s = empty[0] if empty else min(free, key=lambda x: self.t_last[x])
                victim = self.conv[s]
                if victim is not None:
                    self.saving.add(victim)
                self.conv[s], self.busy[s] = c, True
                restore = c in self.saved
                return s, victim, restore

    def saved_done(self, victim, ok):
        with self.cv:
            self.saving.discard(victim)
            if ok:
                self.saved.add(victim)
            self.cv.notify_all()

    def restored(self, c):
        with self.cv:
            self.saved.discard(c)

    def release(self, s):
        with self.cv:
            self.busy[s] = False
            self.t_last[s] = now()
            self.cv.notify_all()


boards = [Board(i, a.swap) for i in range(len(servers))] if a.swap > 0 else []
if a.admit > 0 and a.swap > 0:
    sys.exit("--admit and --swap are exclusive")


class Admit:
    """admission control of one server: a fixed pool of slots, first come first served"""

    def __init__(self, n):
        self.free, self.cv, self.queue = list(range(n)), threading.Condition(), []

    def acquire(self, c):
        with self.cv:
            self.queue.append(c)
            while not self.free or self.queue[0] != c:
                self.cv.wait()
            self.queue.pop(0)
            s = self.free.pop(0)
            self.cv.notify_all()
            return s

    def release(self, s):
        with self.cv:
            self.free.append(s)
            self.free.sort()
            self.cv.notify_all()


admits = [Admit(a.admit) for _ in servers] if a.admit > 0 else []
ssh_hosts = [h for h in a.swap_ssh.split(",") if h]
# Git Bash rewrites a POSIX path argument into "C:/Program Files/Git/..." before Python sees it; undo that.
swap_dir = a.swap_dir.replace("\\", "/")
if ":" in swap_dir and "/home/" in swap_dir:
    swap_dir = swap_dir[swap_dir.index("/home/"):]


def slot_action(server, s, action, fname):
    conn, resp = post(server, f"/slots/{s}?action={action}", {"filename": fname})
    d = json.loads(resp.read())
    conn.close()
    return d


def rm_file(seat, fname):
    if seat < len(ssh_hosts):
        import subprocess
        f = f"'{swap_dir}/{fname}'"
        cmd = f"rm -f {f} && test ! -e {f} && ls '{swap_dir}' | wc -l"
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", ssh_hosts[seat], cmd],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        msg = f"rm {ssh_hosts[seat]}:{swap_dir}/{fname} rc {r.returncode} files left {r.stdout.strip()} {r.stderr.strip()[:200]}"
        print(f"[dp] t {now():.0f} s {msg}", flush=True)
        if r.returncode != 0:
            with lock:
                errors.append(msg)


def run_conv(c, turns):
    seat = c % len(servers)
    server = servers[seat]
    _run_turns(c, turns, seat, server, [], 0.0)


def _run_turns(c, turns, seat, server, hist, due):
    pin = -1
    for (uid, _c, k, t, m, g) in turns:
        due = t if k == 0 else due + t
        wait = due - now()
        if wait > 0:
            time.sleep(wait)
        if a.duration > 0 and now() > a.duration:
            if pin >= 0:
                admits[seat].release(pin)
            return
        msg = [pool[(j + 131 * c + 17 * k + 3) % len(pool)] for j in range(m)]
        prompt = hist + msg
        event(due, "arr", uid, seat, 0, c, k, len(prompt), 0)
        if admits and pin < 0:
            pin = admits[seat].acquire(c)
            event(now(), "adm", uid, seat, 0, c, k, len(prompt), pin)
        body = {"prompt": prompt, "n_predict": g, "stream": True, "cache_prompt": True, "ignore_eos": True,
                "temperature": 0.0, "top_k": 1, "return_tokens": True, "n_probs": 0}
        slot = -1
        if pin >= 0:
            body["id_slot"] = pin
        if boards:
            B = boards[seat]
            slot, victim, restore = B.acquire(c)
            body["id_slot"] = slot
            if victim is not None:
                try:
                    d = slot_action(server, slot, "save", f"conv{victim}.bin")
                    event(now(), "save", -1, seat, int(d.get("n_saved", d.get("n_tokens", -1))), victim, -1,
                          int(d.get("timings", {}).get("save_ms", -1)), slot)
                    B.saved_done(victim, True)
                    print(f"[dp] t {now():.0f} s save conv {victim} server {seat} slot {slot}: {d.get('n_saved')} tok "
                          f"{d.get('n_written', 0) / 1e6:.0f} MB {d.get('timings', {}).get('save_ms', 0):.0f} ms", flush=True)
                except Exception as e:
                    B.saved_done(victim, False)
                    with lock:
                        errors.append(f"save conv {victim} slot {slot}: {e}")
            if restore:
                try:
                    d = slot_action(server, slot, "restore", f"conv{c}.bin")
                    event(now(), "restore", uid, seat, int(d.get("n_restored", d.get("n_tokens", -1))), c, k,
                          int(d.get("timings", {}).get("restore_ms", -1)), slot)
                    B.restored(c)
                    print(f"[dp] t {now():.0f} s restore conv {c} server {seat} slot {slot}: {d.get('n_restored')} tok "
                          f"{d.get('n_read', 0) / 1e6:.0f} MB {d.get('timings', {}).get('restore_ms', 0):.0f} ms", flush=True)
                    try:
                        rm_file(seat, f"conv{c}.bin")     # synchronous: a restored file must not stay on disk
                    except Exception as e:
                        with lock:
                            errors.append(f"rm conv{c}.bin: {e}")
                except Exception as e:
                    with lock:
                        errors.append(f"restore conv {c} slot {slot}: {e}")
        try:
            conn, resp = post(server, "/completion", body, stream=True)
            gen, timings, first = [], None, True
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = json.loads(line[5:].strip())
                te = now()
                toks = d.get("tokens")
                if toks is None and d.get("completion_probabilities"):
                    toks = [p["id"] for p in d["completion_probabilities"]]
                for tk in toks or []:
                    gen.append(tk)
                    event(te, "first" if first else "tok", uid, seat, len(prompt) + len(gen) - 1, c, k, len(prompt), 0)
                    first = False
                if d.get("stop"):
                    timings = d.get("timings", {})
                    break
            conn.close()
        except Exception as e:  # keep the other conversations running, report at the end
            with lock:
                errors.append(f"conv {c} turn {k}: {e}")
            if slot >= 0:
                boards[seat].release(slot)
            if pin >= 0:
                admits[seat].release(pin)
            return
        if slot >= 0:
            boards[seat].release(slot)
        if len(gen) != g:
            with lock:
                errors.append(f"conv {c} turn {k}: {len(gen)} tokens instead of {g} (no token ids in the stream?)")
        pn = int((timings or {}).get("prompt_n", -1))
        te = now()
        event(te, "fin", uid, seat, len(prompt) + len(gen), c, k, pn, len(prompt) - pn if pn >= 0 else -1)
        hist = prompt + gen
        due = te
    if pin >= 0:
        admits[seat].release(pin)


threads = [threading.Thread(target=run_conv, args=(c, t), daemon=True) for c, t in sorted(convs.items())]
for th in threads:
    th.start()
last = 0.0
while any(th.is_alive() for th in threads):
    time.sleep(5)
    if now() - last >= 60:
        last = now()
        with lock:
            ev.flush()
        print(f"[dp] t {now():.0f} s, {sum(th.is_alive() for th in threads)} conversations still running", flush=True)
ev.close()
print(f"[dp] done in {now():.1f} s, {len(errors)} errors", flush=True)
for e in errors[:20]:
    print("[dp] error:", e, flush=True)
sys.exit(1 if errors else 0)
