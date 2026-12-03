"""Calibration of the out-of-template set: base GREEDY pass rate per kind on the calibration split (seed 20261203). Kinds in the 30-70% band are then used to build the
final evaluation set from a DIFFERENT seed (so selecting kinds by base performance cannot inflate the measured improvement by regression to the mean)."""
import sys, collections, json; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G, code_ood as O
tok = AutoTokenizer.from_pretrained("/data/inkling/model"); STOP = [i for i in range(len(tok)) if "\n\n" in tok.decode([i])]
tasks = O.make_set(); P = [tok(t["prompt"])["input_ids"] for t in tasks]
srv = G.ShardedRollout("/data/autoinkling/ood_calib", gpus=(0, 1))
try: res, info = srv.run(P, 1, adapter="none", maxnew=128, temp=0.0, seed=1, stop=STOP, routes=False, timeout=7200)
finally: srv.close()
per = collections.defaultdict(list)
for r in res: per[tasks[r["pidx"]]["kind"]].append(O.reward(tasks[r["pidx"]], tok.decode(r["ids"][r["plen"]:].tolist())))
allv = [x for v in per.values() for x in v]; print(f"base greedy pass over all {len(allv)} tasks: {sum(allv)/len(allv):.3f}  ({info['total_s']:.0f}s)")
for k, v in sorted(per.items()): print(f"  {k:14s} n={len(v):2d} pass {sum(v)/len(v):.2f}")
band = [k for k, v in per.items() if 0.30 <= sum(v) / len(v) <= 0.70]; print("kinds in the 30-70% band:", band)
json.dump({k: v for k, v in per.items()}, open("/data/autoinkling/ood_calib.json", "w"))
