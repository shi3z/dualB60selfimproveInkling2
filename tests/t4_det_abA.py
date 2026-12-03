"""A,B,A determinism + routing agreement + checkpoint-recompute routing + memory."""
import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train
dev = sys.argv[1] if len(sys.argv) > 1 else "xpu:1"
torch.set_default_device(dev); torch.xpu.set_device(dev)
cfg, m = load_train("/data/inkling/model", dev)
base = torch.tensor([371, 151451, 149879, 151194, 149884])
for T in (20, 64):
    ids = base.repeat(T // 5 + 1)[:T]
    runs = []
    for r in range(3):
        rec = []
        orig = m._visit
        def wrap(i, p, stream, blocks, bank, orig=orig, rec=rec):
            s, b = orig(i, p, stream, blocks, bank); rec.append(s.clone()); return s, b
        m._visit = wrap; m.route_log = {}
        with torch.no_grad(): lg = m.head(m.hidden_train(ids))
        m._visit = orig
        runs.append((lg, rec, m.route_log)); m.route_log = None
    def cmp(a, b, tag):
        d = (a[0] - b[0]).abs().max().item()
        first = next(((k, (x - y).abs().max().item()) for k, (x, y) in enumerate(zip(a[1], b[1])) if (x != y).any()), None)
        agree = min((a[2][s][0] == b[2][s][0]).float().mean().item() for s in a[2])
        print(f"T={T} {tag}: logits max diff {d:.3e}; first diverging visit {first}; min top-k index agreement {agree:.4f}", flush=True)
    cmp(runs[0], runs[1], "run1 vs run2"); cmp(runs[1], runs[2], "run2 vs run3"); cmp(runs[0], runs[2], "run1 vs run3")

# checkpoint recompute must reproduce the routing of the forward pass
ids = base.repeat(4)
m.route_log = {}
lp = m.token_logprobs(ids, 10); (-lp.mean()).backward()
bad = [(s, len(v)) for s, v in m.route_log.items() if len(v) != 2 or not (v[0] == v[1]).all()]
print("recompute routing mismatches:", bad, "(slots checked:", len(m.route_log), ")", flush=True)
m.route_log = None
print("memory GB (device-explicit): max allocated", torch.xpu.max_memory_allocated(dev) / 2**30, "now", torch.xpu.memory_allocated(dev) / 2**30, flush=True)
