import sys, random
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
srv = G.RolloutServer("/data/autoinkling/probe")
rng = random.Random(0); nl = [i for i in tok("\n")["input_ids"]]
print("newline ids", nl, flush=True)
try:
    for kind in ("mul3x2", "mul3x3", "mul4x2", "add5"):
        tasks = [G.make_task(kind, rng) for _ in range(16)]
        P = [tok(t["prompt"])["input_ids"] for t in tasks]
        res, info = srv.run(P, group=4, maxnew=10, temp=1.0, seed=3, stop=nl, routes=False)
        acc = [G.reward(tok.decode(r["ids"][r["plen"]:]), tasks[r["pidx"]]["answer"]) for r in res]
        per = [sum(acc[i*4:(i+1)*4]) for i in range(16)]
        print(f"{kind}: T=1 pass rate {sum(acc)/len(acc):.2f}; groups with mixed outcomes {sum(1 for p in per if 0 < p < 4)}/16; mean gen len {sum(r['ngen'] for r in res)/len(res):.1f}; {info['total_s']:.1f}s for {info['tokens']} tokens", flush=True)
        r0 = res[0]; print("   e.g.", repr(tasks[0]["prompt"][-22:]), "->", repr(tok.decode(r0["ids"][r0["plen"]:])), "answer", tasks[0]["answer"], flush=True)
finally:
    srv.close()
