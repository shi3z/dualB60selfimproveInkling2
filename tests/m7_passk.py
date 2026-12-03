"""pass@1/8/16 (unbiased estimator, n=16 samples per task at T=1) + greedy + diversity, for base and adapters on one task set, two cards in parallel.
usage: m7_passk.py SET NAME=ADAPTER ...   SET in {held, train, ood}   (base is always included)"""
import sys, json, random, math, re, collections, statistics as st; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G, code_tasks as C
tok = AutoTokenizer.from_pretrained("/data/inkling/model"); STOP = [i for i in range(len(tok)) if "\n\n" in tok.decode([i])]
import os; SET = sys.argv[1]; N = int(os.environ.get('PASSK_N', '16')); adapters = {"base": "none"}
for a in sys.argv[2:]: n, p = a.split("="); adapters[n] = p
if SET in ("held", "train"):     # the exact tasks evaluate_code() used in training
    kinds = [6, 14, 16] if SET == "held" else [5, 11, 13, 15, 20, 21]; rng = random.Random(4242 + len("heldout" if SET == "held" else "transfer"))
    tasks = [C.make_code_task(rng, kind=kinds[i % len(kinds)]) for i in range(36)]
else:
    import code_ood; tasks = code_ood.final_set()
def reward(t, txt): return code_ood.reward(t, txt) if SET == "ood" else C.reward_code(t, txt)[0]
def passk(c, n, k): return 1.0 if n - c < k else 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))
P = [tok(t["prompt"])["input_ids"] for t in tasks]; out = {}
srv = G.ShardedRollout(f"/data/autoinkling/passk_{SET}", gpus=(0, 1))
try:
    for name, ad in adapters.items():
        res, info = srv.run(P, N, adapter=ad, maxnew=128, temp=1.0, seed=5, stop=STOP, routes=False, timeout=7200)
        resg, _ = srv.run(P, 1, adapter=ad, maxnew=128, temp=0.0, seed=1, stop=STOP, routes=False, timeout=7200)
        corr = collections.defaultdict(list); bodies = collections.defaultdict(set); ents = []
        for r in res:
            txt = tok.decode(r["ids"][r["plen"]:].tolist()); corr[r["pidx"]].append(reward(tasks[r["pidx"]], txt)); bodies[r["pidx"]].add(re.sub(r"\\s+", " ", C.cut_body(txt)).strip()); ents.append(float(sum(r["ent"]) / max(1, len(r["ent"]))))
        g = [reward(tasks[r["pidx"]], tok.decode(r["ids"][r["plen"]:].tolist())) for r in resg]
        cs = [sum(corr[i]) for i in range(len(tasks))]
        out[name] = dict(greedy=sum(g) / len(g), pass1=st.mean(passk(c, N, 1) for c in cs), pass8=st.mean(passk(c, N, 8) for c in cs) if N >= 8 else None, pass16=st.mean(passk(c, N, 16) for c in cs) if N >= 16 else None, greedy_per_task=g, group_pass1={gr: st.mean(passk(cs[i], N, 1) for i in range(len(tasks)) if tasks[i].get('group', 'all') == gr) for gr in set(t.get('group', 'all') for t in tasks)}, group_greedy={gr: st.mean(g[i] for i in range(len(tasks)) if tasks[i].get('group', 'all') == gr) for gr in set(t.get('group', 'all') for t in tasks)},
                         distinct_bodies=st.mean(len(bodies[i]) / N for i in range(len(tasks))), mean_token_entropy=st.mean(ents), per_task_c=cs, time_s=info["total_s"])
        o = out[name]; print(f"{SET} n_tasks={len(tasks)} {name:10s} greedy {o['greedy']:.3f} | pass@1 {o['pass1']:.3f} pass@8 {o['pass8']} pass@16 {o['pass16']} | distinct bodies/16 {o['distinct_bodies']:.2f} | token entropy {o['mean_token_entropy']:.3f} | {o['time_s']:.0f}s | by group greedy {o['group_greedy']} pass@1 {o['group_pass1']}", flush=True)
finally: srv.close()
json.dump(out, open(f"/data/autoinkling/passk_{SET}.json", "w"))
