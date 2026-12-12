#!/usr/bin/env python3
"""Speculative decoding (Gemma 4 MTP drafter) client for one llama-server.

Sends the same 8 chat prompts with greedy sampling and records the server's timings for each:
generated tokens, generation t/s, draft tokens and accepted draft tokens. Run once with the requests
one after another (--par 1) and once with --par 4 concurrent requests (the server needs -np >= 4).
The generated text is kept, so runs with and without the drafter can be checked for identical output.

With --raw the prompt is sent to /completion as the exact Gemma 4 template text that llama-pp-stage --prompts
uses (thinking off: empty thought block), so the target output and the draft acceptance can be compared with the
pipeline token for token. Without --raw, /v1/chat/completions applies the server's own template; on Gemma 4 that
output went to reasoning_content (thinking text), so "text" stayed empty in 6.30.

usage: spec_bench.py --server 127.0.0.1:8080 --par 1 --n 256 [--raw] --out results/spec_n3_p1.json
"""
import argparse, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Explain how pipeline parallelism splits a large language model across several machines, and what limits its speed.",
    "Write a Python function that parses a CSV file of (timestamp, value) rows and returns the hourly averages. Include type hints.",
    "Summarize the main causes and consequences of the French Revolution in about 200 words.",
    "請用繁體中文說明什麼是 KV cache，以及為什麼長對話會讓記憶體用量增加。",
    "Translate into English: 「邊緣裝置上的大型語言模型推論，受限於記憶體容量與頻寬，而不是運算能力。」 Then explain the sentence.",
    "List ten practical tips for writing clear technical reports, with one sentence each.",
    "Write a short story (about 200 words) about a robot that learns to grow tomatoes on a balcony.",
    "Compare TCP and UDP for streaming tensors between computers on a local network. Use a table.",
]


RAW = False
TEMPLATE = "<|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def ask_raw(server, i, prompt, n):
    body = {"prompt": TEMPLATE.format(prompt), "n_predict": n, "temperature": 0.0, "top_k": 1, "seed": 1,
            "stream": False, "cache_prompt": False}
    req = urllib.request.Request(f"http://{server}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        js = json.loads(r.read())
    wall = time.time() - t0
    tm = js.get("timings", {})
    return {"i": i, "wall_s": round(wall, 3), "text": js.get("content", ""), "finish": js.get("stop_type"),
            **{k: tm.get(k) for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
                                      "predicted_per_second", "draft_n", "draft_n_accepted")}}


def ask(server, i, prompt, n):
    if RAW:
        return ask_raw(server, i, prompt, n)
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.0,
            "top_k": 1, "seed": 1, "stream": False, "cache_prompt": False}
    req = urllib.request.Request(f"http://{server}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        js = json.loads(r.read())
    wall = time.time() - t0
    tm = js.get("timings", {})
    return {"i": i, "wall_s": round(wall, 3), "text": js["choices"][0]["message"]["content"],
            "finish": js["choices"][0].get("finish_reason"), **{k: tm.get(k) for k in (
                "prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "predicted_per_second",
                "draft_n", "draft_n_accepted")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8080")
    ap.add_argument("--par", type=int, default=1, help="concurrent requests")
    ap.add_argument("--n", type=int, default=256, help="max generated tokens per request")
    ap.add_argument("--out", required=True)
    ap.add_argument("--warm", type=int, default=1, help="warm-up requests (not recorded)")
    ap.add_argument("--raw", action="store_true", help="send the pipeline's template text to /completion")
    a = ap.parse_args()
    global RAW
    RAW = a.raw
    for _ in range(a.warm):
        ask(a.server, -1, "Say hello in one short sentence.", 16)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.par) as ex:
        res = list(ex.map(lambda ip: ask(a.server, ip[0], ip[1], a.n), enumerate(PROMPTS)))
    wall = time.time() - t0
    gen = sum(r["predicted_n"] or 0 for r in res)
    dn = sum(r["draft_n"] or 0 for r in res)
    da = sum(r["draft_n_accepted"] or 0 for r in res)
    summ = {"par": a.par, "n": a.n, "requests": len(res), "wall_s": round(wall, 2), "gen_tok": gen,
            "total_tps": round(gen / wall, 3),
            "per_req_tps_mean": round(sum(r["predicted_per_second"] or 0 for r in res) / len(res), 3),
            "draft_n": dn, "draft_accepted": da, "accept_rate": round(da / dn, 3) if dn else None}
    json.dump({"summary": summ, "requests": res}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summ))
    for r in res:
        print(f"  req {r['i']}: prompt {r['prompt_n']} gen {r['predicted_n']} tok {r['predicted_per_second']:.2f} t/s "
              f"draft {r['draft_n']} acc {r['draft_n_accepted']} finish {r['finish']}")


if __name__ == "__main__":
    main()
