"""LoRA gradient of the padded batch vs the sum of separate runs, routing replayed so only arithmetic differs."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
g = torch.Generator(device="cpu").manual_seed(7)
for p in m.lora_params: p.data.copy_((torch.randn(p.shape, generator=g, device="cpu") * 0.02).to(dev))   # B != 0 so A gets gradient too
def mk(L, seed):
    r = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(1000, 150000, (L + 1,), generator=r, device="cpu").to(dev), 8, (torch.randn(L + 1 - 8, generator=r, device="cpu")).to(dev)
lens = [64, 40, 52]; seqs = [mk(L, 10 + i) for i, L in enumerate(lens)]
def grads():
    out = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in m.lora_params]
    for p in m.lora_params: p.grad = None
    return out
sep, routes = None, []
for s in seqs:
    m.loss_backward_batch([s]); gs = grads(); routes.append(m.last_route if hasattr(m, "last_route") else None)
    sep = gs if sep is None else [a + b for a, b in zip(sep, gs)]
# need routes: re-run forward-only to capture them (last_route is set in the no-backward branch)
routes = []
for s in seqs:
    m.loss_backward_batch([s], backward=False); routes.append(m.last_route)
route = {k: torch.cat([r[k] for r in routes]) for k in routes[0]}
m.loss_backward_batch(seqs, route_in=route); gb = grads()
def rel(a, b): return ((a - b).norm() / (b.norm() + 1e-30)).item()
tot = torch.sqrt(sum((x.float() ** 2).sum() for x in sep)).item()
names = [n for n, p in m.named_parameters()] if hasattr(m, "named_parameters") else None
rA = [rel(a, b) for a, b, p in zip(gb, sep, m.lora_params) if p.shape[1] == 16 or p.shape[0] != 16]
rAll = [rel(a, b) for a, b in zip(gb, sep)]
print(f"|sum of separate grads| = {tot:.3e}")
print(f"per-tensor rel. diff (routing replayed): median {sorted(rAll)[len(rAll)//2]:.3e}, max {max(rAll):.3e}, tensors {len(rAll)}")
print(f"global rel. diff: {(torch.sqrt(sum(((a-b).float()**2).sum() for a,b in zip(gb,sep)))/tot).item():.3e}")
nzA = sum(1 for p, a in zip(m.lora_params, gb) if p.shape[0] == 16 and a.abs().max() > 0); print("A-matrices with nonzero grad:", nzA, "of", sum(1 for p in m.lora_params if p.shape[0] == 16))
