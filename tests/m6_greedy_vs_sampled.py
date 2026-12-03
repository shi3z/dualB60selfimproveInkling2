"""Is the coding gain only 'sampling at T=1 became as good as greedy'? Greedy pass@1 of base and the final adapters on the exact tasks used by evaluate_code in grpo_ref (same rng streams, 36 tasks per set)."""
import sys, random; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G, code_tasks as C
tok = AutoTokenizer.from_pretrained("/data/inkling/model"); STOP = [i for i in range(len(tok)) if "\n\n" in tok.decode([i])]
TRAIN, HELD = [5, 11, 13, 15, 20, 21], [6, 14, 16]
sets = {}
for name, kinds in (("heldout", HELD), ("transfer", TRAIN)):
    rng = random.Random(4242 + len(name)); sets[name] = [C.make_code_task(rng, kind=kinds[i % len(kinds)]) for i in range(36)]
adapters = {"base": "none", "codeh_s1": "/data/autoinkling/grpo_codeh_s1/adapter_41.xlra", "codeh_s2": "/data/autoinkling/grpo_codeh_s2/adapter_44.xlra"}
srv = G.RolloutServer("/data/autoinkling/greedy_cmp")
try:
    for an, ad in adapters.items():
        out = {}
        for sn, tasks in sets.items():
            res, _ = srv.run([tok(t["prompt"])["input_ids"] for t in tasks], group=1, adapter=ad, maxnew=128, temp=0.0, seed=1, stop=STOP, routes=False, timeout=3000)
            rr = [C.reward_code(tasks[r["pidx"]], tok.decode(r["ids"][r["plen"]:].tolist()))[0] for r in res]; out[sn] = sum(rr) / len(rr)
        print(f"{an}: greedy pass@1 held-out kinds {out['heldout']:.3f} (n=36) | trained kinds {out['transfer']:.3f} (n=36)", flush=True)
finally: srv.close()
