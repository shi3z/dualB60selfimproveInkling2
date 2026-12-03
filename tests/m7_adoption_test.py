import sys; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import adoption as A, random
rng = random.Random(0); N = 150
base = dict(greedy_per_task=[1 if i < 75 else 0 for i in range(N)], pass16=0.80, qa_lp_per_q=[-0.6] * 143, qa_correct=143, nll=1.86, entropy=0.45, distinct=0.60)
def cand(**kw):
    c = dict(base); c["greedy_per_task"] = [1 if i < 100 else 0 for i in range(N)]; c["pass16"] = 0.82; c["qa_lp_per_q"] = [-0.6] * 143; c["entropy"] = 0.30; c["distinct"] = 0.45; c["nll"] = 1.85; c.update(kw); return c
cases = {
 "genuinely better candidate": (cand(), True),
 "sharpening only (greedy unchanged, pass@1 not used)": (cand(greedy_per_task=list(base["greedy_per_task"])), False),
 "greedy gain but pass@16 collapses": (cand(pass16=0.70), False),
 "greedy gain but QA confidence drops": (cand(qa_lp_per_q=[-0.6] * 120 + [-1.4] * 23), False),
 "greedy gain but QA answers wrong": (cand(qa_correct=139), False),
 "greedy gain but general NLL up": (cand(nll=2.05), False),
 "mode collapse (entropy .02, distinct .05)": (cand(entropy=0.02, distinct=0.05), False),
 "tiny greedy gain (+2 tasks, not significant)": (cand(greedy_per_task=[1 if i < 77 else 0 for i in range(N)]), False),
}
bad = 0
for name, (c, expect) in cases.items():
    ok, R = A.decide(c, base, base); bad += ok != expect
    print(f"{'OK ' if ok == expect else 'BAD'} {name:52s} adopt={ok}  failed: {[k for k, v, _ in R if not v]}")
ok, R = A.decide(cand(), base, base, registered={"a": "x"}, current={"a": "y"}); print(f"{'OK ' if not ok else 'BAD'} evaluator file tampering -> adopt={ok} ({R[0][2]})"); bad += ok
print("all expectations met" if not bad else f"{bad} unexpected outcomes")
