"""Base-model pass rate of the coding tasks per kind (XeInkling, sampling temp 1 + greedy; reward = hidden tests in sandbox). Kinds 0-4 = planned training kinds, 5-6 = never-trained evaluation kinds."""
import sys, random, time, collections; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G, code_tasks as C
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
import numpy as np
V = len(tok); STOP = [i for i in range(V) if "\n\n" in tok.decode([i])]; print("stop ids (tokens containing a blank line):", len(STOP), STOP[:8], flush=True)
NT, MAXNEW = 12, 128; GRP = int(sys.argv[2]) if len(sys.argv) > 2 else 4; DO_GREEDY = not (len(sys.argv) > 3 and sys.argv[3] == 'nogreedy')
tasks = []; rng = random.Random(1234)
KINDS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(7))
for k in KINDS:
    for _ in range(NT): tasks.append(C.make_code_task(rng, kind=k))
P = [tok(t["prompt"])["input_ids"] for t in tasks]
srv = G.RolloutServer("/data/autoinkling/code_base4")
try:
    t0 = time.time(); res_s, info = srv.run(P, group=GRP, adapter="none", maxnew=MAXNEW, temp=1.0, seed=3, stop=STOP, routes=False, timeout=3000); ts = time.time() - t0
    t0 = time.time(); res_g = srv.run(P, group=1, adapter="none", maxnew=MAXNEW, temp=0.0, seed=3, stop=STOP, routes=False, timeout=3000)[0] if DO_GREEDY else []; tg = time.time() - t0
finally: srv.close()
def score(res):
    per = collections.defaultdict(list); lens = []; why = collections.Counter(); ex = {}
    for r in res:
        t = tasks[r["pidx"]]; txt = tok.decode(r["ids"][r["plen"]:].tolist()); rw, info = C.reward_code(t, txt)
        per[t["kind"]].append(rw); lens.append(len(tok(C.cut_body(txt))["input_ids"])); why[info if info == "pass" else info.split(":")[0][:30]] += 1; ex.setdefault((t["kind"], rw), txt)
    return per, lens, why, ex
for name, res, tt in (("sampled T=1 (x%d)" % GRP, res_s, ts), ("greedy", res_g, tg)):
    if not res: continue
    per, lens, why, ex = score(res)
    print(f"== {name}: {tt:.0f}s | pass@1 by kind: " + " ".join(f"{k}:{sum(v)/len(v):.2f}(n={len(v)})" for k, v in sorted(per.items(), key=lambda kv: int(kv[0][4:]))))
    print(f"   body length after cut (tokens): mean {sum(lens)/len(lens):.1f}, max {max(lens)}; outcomes: {dict(why.most_common(6))}")
    if name == "greedy":
        for key in sorted(ex)[:4]: print(f"   example kind {key[0]} reward {key[1]}: {ex[key][:140]!r}")
