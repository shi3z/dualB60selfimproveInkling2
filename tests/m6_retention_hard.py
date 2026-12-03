"""Retention on the hard QA set (138 questions; see qa_hard.py) for base and the given adapters (XeInkling greedy, 'Question: ...\\nAnswer:' format). Reports accuracy with a paired comparison to base."""
import sys, json; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G
from qa_hard import QA_HARD as QA
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
adapters = {"base": "none"}
for a in sys.argv[1:]: n, p = a.split("="); adapters[n] = p
P = [tok(f"Question: {q}\nAnswer:")["input_ids"] for q, _ in QA]; res_all = {}; LP = {}
srv = G.RolloutServer("/data/autoinkling/retention_hard")
try:
    for name, ad in adapters.items():
        r, _ = srv.run(P, group=1, adapter=ad, maxnew=12, temp=0.0, seed=1, stop=[198], routes=False)
        r = sorted(r, key=lambda x: x["pidx"]); txt = [tok.decode(x["ids"][x["plen"]:].tolist()).lower() for x in r]
        res_all[name] = [any(v in t for v in QA[i][1]) for i, t in enumerate(txt)]
        lp = [float(sum(x["lp"])) / max(1, len(x["lp"])) for x in r]; LP[name] = lp     # mean log-prob per generated answer token (greedy answer): a confidence measure that moves even when accuracy is at 100%
        print(f"{name}: {sum(res_all[name])}/{len(QA)} = {sum(res_all[name])/len(QA):.3f} | mean answer-token logprob {sum(lp)/len(lp):.4f}", flush=True)
finally: srv.close()
b = res_all["base"]
for n, v in LP.items():
    if n != "base":
        d = [x - y for x, y in zip(v, LP["base"])]; import statistics as st
        print(f"{n} vs base answer-token logprob: mean diff {st.mean(d):+.4f} (se {st.stdev(d)/len(d)**0.5:.4f}), questions with drop > 0.5 nats: {sum(1 for x in d if x < -0.5)}, rise > 0.5: {sum(1 for x in d if x > 0.5)}")
for n, v in res_all.items():
    if n != "base": print(f"{n} vs base: gained {sum(1 for x, y in zip(v, b) if x and not y)}, lost {sum(1 for x, y in zip(v, b) if y and not x)} (paired, of {len(b)})")
json.dump(dict(acc=res_all, lp=LP), open("/data/autoinkling/retention_hard.json", "w"))
