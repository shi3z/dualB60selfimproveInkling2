import sys, random, collections; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
import grpo_lib as G
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
rng = random.Random(777); tasks = [G.make_task("mul4x2", rng) for _ in range(128)]; P = [tok(t["prompt"])["input_ids"] for t in tasks]
srv = G.RolloutServer("/data/autoinkling/short_outputs")
try:
    for name, ad in (("base", "none"), ("seed0", "/data/autoinkling/grpo_xi3e5/adapter_100.xlra"), ("seed2", "/data/autoinkling/grpo_xi3e5_s2/adapter_final99.xlra")):
        res, info = srv.run(P, group=1, adapter=ad, maxnew=10, temp=0.0, seed=1, stop=[198], routes=False)
        C = [r["ids"][r["plen"]:].tolist() for r in res]; L = [r["ngen"] for r in res]; short = [i for i, l in enumerate(L) if l < 10]
        texts = [tok.decode(c) for c in C]
        corr = [G.reward(texts[i], tasks[i]["answer"]) for i in range(len(res))]   # res order = prompt order (group=1): index by pidx
        order = sorted(range(len(res)), key=lambda j: res[j]["pidx"]); assert [res[j]["pidx"] for j in order] == list(range(128))
        print(f"== {name}: mean len {sum(L)/len(L):.2f}, short(<10) {len(short)}/128, acc all {sum(corr)/128:.3f}, acc short {sum(corr[i] for i in short)/max(1,len(short)):.3f}, acc full-length {sum(corr[i] for i in range(128) if i not in short)/max(1,128-len(short)):.3f}")
        print("   last token of short outputs:", collections.Counter(tok.decode(C[i][-1:]) for i in short).most_common(4), "| token ids:", collections.Counter(C[i][-1] for i in short).most_common(3))
        for i in short[:6]: print(f"   [{corr[i]:.0f}] answer {tasks[i]['answer']} :: {texts[i]!r} (len {L[i]})")
finally: srv.close()
