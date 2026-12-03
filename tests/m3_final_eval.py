"""Final evaluation of the two GRPO adapters on training-distribution held-out and on difficulties never trained on (XeInkling greedy, same problems for all adapters)."""
import sys, random, zlib, numpy as np
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
adapters = {"base": "none", "seed0": "/data/autoinkling/grpo_xi3e5/adapter_100.xlra", "seed1": "/data/autoinkling/grpo_xi3e5_s1/adapter_100.xlra", "seed2": "/data/autoinkling/grpo_xi3e5_s2/adapter_final99.xlra", "seed3": "/data/autoinkling/grpo_xi3e5_s3/adapter_100.xlra"}
kinds = ["mul4x2", "mul3x2", "mul3x3", "mul4x3", "add5"]
srv = G.RolloutServer("/data/autoinkling/final_eval3")
try:
    for kind in kinds:
        rng = random.Random(9000 + zlib.crc32(kind.encode()) % 1000); tasks = [G.make_task(kind, rng) for _ in range(128)]
        P = [tok(t["prompt"])["input_ids"] for t in tasks]; row = []
        for name, ad in adapters.items():
            res, info = srv.run(P, group=1, adapter=ad, maxnew=10, temp=0.0, stop=[198], routes=False)
            acc = np.mean([G.reward(tok.decode(r["ids"][r["plen"]:]), tasks[r["pidx"]]["answer"]) for r in res]); row.append((name, acc, np.mean([r["ngen"] for r in res])))
        print(f"{kind:7s} " + " | ".join(f"{n} {a:.3f} (len {l:.1f})" for n, a, l in row), flush=True)
finally:
    srv.close()
