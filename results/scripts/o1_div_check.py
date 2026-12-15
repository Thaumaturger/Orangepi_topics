#!/usr/bin/env python3
"""O1 divergence check: top-k next-token probabilities at the point where the drafted and plain pipeline outputs
split (6.33: 2x2 draft 3, prompt 6, character 893: 'a riot of emerald green' vs 'a riot of green').
usage: o1_div_check.py <server host:port> <prompt file> <prompt index> <prefix text file>"""
import http.client, json, sys
srv, pfile, idx, prefix_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
TEMPLATE = "<|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
prompts = [l.rstrip("\n") for l in open(pfile, encoding="utf-8") if l.strip() and not l.startswith("#")]
prefix = open(prefix_file, encoding="utf-8").read().replace("\\n", "\n").rstrip(" ")
for extra in ["", " emerald"]:
    body = {"prompt": TEMPLATE.format(prompts[idx]) + prefix + extra, "n_predict": 1, "n_probs": 5,
            "temperature": 0.0, "top_k": 1, "cache_prompt": False, "post_sampling_probs": False}
    h, p = srv.rsplit(":", 1)
    c = http.client.HTTPConnection(h, int(p), timeout=600)
    c.request("POST", "/completion", body=json.dumps(body), headers={"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read())
    print(f"context ends with {(prefix + extra)[-40:]!r}  (prompt tokens {d.get('tokens_evaluated')})")
    for t in d["completion_probabilities"][0]["top_logprobs"]:
        import math
        print(f"   {t['token']!r:14} logprob {t['logprob']:.4f}  p {math.exp(t['logprob']):.4f}")
