"""Rollout-routing-replay: XeInkling samples at T=1; trainer re-scores the same tokens with free routing and with XeInkling's expert ids."""
import sys, numpy as np, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]; D = "/data/autoinkling/replay"; NS = int(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else "x"
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
slot_of = lambda layer, p: layer if p == 0 else 24 + (p - 1) * 12 + (layer - 6)
res = {"free": [], "replay": []}; lpx_all = []; agree = {}; ent_all = []
for k in range(NS):
    lines = open(f"{D}/s{k}.ids").read().split("\n"); plen = int(lines[0]); ids = [int(x) for x in lines[1].split(",")]
    n = len(ids) - plen; raw = np.fromfile(f"{D}/s{k}.{tag}.lp", dtype=np.float32); lpx, ent = raw[:n], raw[n:2 * n]
    rows = len(ids) - 1; per = {}
    for ln in open(f"{D}/s{k}.{tag}.routes"):
        a = ln.split(); layer, p, pos = int(a[0]), int(a[1]), int(a[2])
        if pos < rows: per.setdefault(slot_of(layer, p), {})[pos] = [int(x) for x in a[3:11]]
    route = {}
    for s, d in per.items():
        assert len(d) == rows, f"slot {s}: {len(d)} of {rows} rows"
        route[s] = torch.tensor([d[i] for i in range(rows)], device=dev)
    assert len(route) == 48, len(route)
    t = torch.tensor(ids, device=dev); coef = torch.ones(n, device=dev)
    _, lf = m.loss_backward_batch([(t, plen, coef)], backward=False); rf = m.last_route
    _, lr = m.loss_backward_batch([(t, plen, coef)], backward=False, route_in=route)
    res["free"].append((lf[0].cpu().numpy() - lpx)); res["replay"].append((lr[0].cpu().numpy() - lpx)); lpx_all.append(lpx); ent_all.append(ent)
    for s in route:
        eq = (rf[s].sort(-1).values == route[s].sort(-1).values).all(-1).float().mean().item(); agree.setdefault(s, []).append(eq)
    print(f"seq {k}: plen {plen} n {n}  mean logp x {lpx.mean():.3f}  mean entropy {ent.mean():.3f}  |d| free {np.abs(res['free'][-1]).mean():.3e} replay {np.abs(res['replay'][-1]).mean():.3e}", flush=True)
q = lambda a: " / ".join(f"{np.quantile(np.abs(a), p):.3e}" for p in (0.5, 0.95, 0.99, 1.0))
print(f"\n{NS} sequences x ~256 tokens sampled at T=1: {sum(len(x) for x in lpx_all)} tokens; mean sampled-token logp {np.concatenate(lpx_all).mean():.3f}, mean entropy {np.concatenate(ent_all).mean():.3f}")
for name in ("free", "replay"):
    d = np.concatenate(res[name]); r = np.exp(d)
    print(f"[{name:6s}] |dlogp| P50/P95/P99/max = {q(d)}  mean {np.abs(d).mean():.3e}  | ratio in [{r.min():.3f},{r.max():.3f}]  outside +-0.05: {((r<.95)|(r>1.05)).mean()*100:.1f}%  +-0.1: {((r<.9)|(r>1.1)).mean()*100:.1f}%  +-0.2: {((r<.8)|(r>1.2)).mean()*100:.1f}%")
ag = np.array([np.mean(agree[s]) for s in sorted(agree)]) * 100
print(f"top-8 expert set identical (trainer free routing vs XeInkling): mean {ag.mean():.1f}%, worst slot {ag.min():.1f}%")
