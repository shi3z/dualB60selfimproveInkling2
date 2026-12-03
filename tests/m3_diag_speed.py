"""Old (per-layer host sync) vs new (device-side log) XIK_DIAG_ROUTE: expert ids must be bit-identical; compare wall time."""
import sys, time, random, numpy as np
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
rng = random.Random(5); tasks = [G.make_task("mul4x2", rng) for _ in range(8)]; P = [tok(t["prompt"])["input_ids"] for t in tasks]
out = {}
for name, lib in (("old", None), ("new", "/data/autoinkling/xi_root2")):
    srv = G.RolloutServer(f"/data/autoinkling/diagspeed_{name}", libdir=lib)
    try:
        res, info = srv.run(P, group=8, adapter="/data/autoinkling/grpo_xi3e5/adapter_100.xlra", maxnew=10, temp=1.0, seed=11, stop=[198], routes=True)
        res2, info2 = srv.run(P, group=8, adapter="/data/autoinkling/grpo_xi3e5/adapter_100.xlra", maxnew=10, temp=1.0, seed=11, stop=[198], routes=True)   # warm second job
    finally: srv.close()
    out[name] = (res2, info2); print(f"{name}: job time {info['total_s']:.1f}s (first) / {info2['total_s']:.1f}s (second) for {info2['tokens']} tokens, {info2['samples']} samples", flush=True)
a, b = out["old"][0], out["new"][0]
same_ids = all(np.array_equal(x["ids"], y["ids"]) for x, y in zip(a, b)); same_lp = all(np.array_equal(x["lp"], y["lp"]) for x, y in zip(a, b))
same_rt = all(np.array_equal(x["route"], y["route"]) for x, y in zip(a, b))
print(f"sampled ids identical: {same_ids}; logp bit-identical: {same_lp}; expert ids bit-identical: {same_rt} ({sum(x['route'].size for x in a)} ids compared)")
print(f"speed-up of the rollout job: {out['old'][1]['total_s'] / out['new'][1]['total_s']:.2f}x")
