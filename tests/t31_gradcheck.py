"""Gradient validation of the manual per-visit backward: (a) vs autograd+checkpoint with replayed routing, (b) directional finite difference."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic, _BT
dev = sys.argv[1]; T = int(sys.argv[2])
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
g = torch.Generator(device="cpu").manual_seed(7)
for p in m.lora_params: p.data.copy_((torch.randn(p.shape, generator=g, device="cpu") * 0.02).to(dev))     # B != 0
r = torch.Generator(device="cpu").manual_seed(3)
ids = torch.randint(1000, 150000, (T + 1,), generator=r, device="cpu").to(dev); start = 4
coef = torch.randn(T + 1 - start, generator=r, device="cpu").to(dev)
seq = (ids, start, coef)
def grads(): 
    o = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in m.lora_params]
    for p in m.lora_params: p.grad = None
    return o
# manual path (also records routing)
loss_m, _ = m.loss_backward_batch([seq]); gm = grads()
m.loss_backward_batch([seq], backward=False); route = m.last_route
# autograd + checkpoint path with the same routing
def auto_loss(ckpt=True):
    m.route_store = dict(route); m.agg_cache = None
    h = m.hidden_train(ids[:-1], ckpt=ckpt)
    lp = torch.log_softmax(m.head(h[start - 1:]), -1).gather(1, ids[start:, None])[:, 0]
    return (coef * lp).sum()
la = auto_loss(); la.backward(); ga = grads()
print(f"loss manual {loss_m.item():.5f}  autograd {la.item():.5f}", flush=True)
def rel(a, b): return ((a - b).norm() / (b.norm() + 1e-30)).item()
rs = [rel(a, b) for a, b in zip(gm, ga)]
gl = lambda L: torch.sqrt(sum((x.float() ** 2).sum() for x in L)).item()
print(f"|grad| manual {gl(gm):.4e} autograd {gl(ga):.4e}; global rel diff {(torch.sqrt(sum(((a-b).float()**2).sum() for a,b in zip(gm,ga)))/gl(ga)).item():.3e}; per-tensor median {sorted(rs)[len(rs)//2]:.3e} max {max(rs):.3e}", flush=True)
# repeat the manual path to measure its own run-to-run noise
m.loss_backward_batch([seq], route_in=route); gm2 = grads(); gm1 = None
m.loss_backward_batch([seq], route_in=route); gm3 = grads()
print(f"manual vs manual (same routing, same shapes): global rel diff {(torch.sqrt(sum(((a-b).float()**2).sum() for a,b in zip(gm2,gm3)))/gl(gm2)).item():.3e}", flush=True)
# directional finite difference along the manual gradient, routing fixed
nrm = gl(gm2); dirs = [x / nrm for x in gm2]
base = [p.data.clone() for p in m.lora_params]
def L_at(eps):
    for p, b, d in zip(m.lora_params, base, dirs): p.data.copy_(b + eps * d)
    l, _ = m.loss_backward_batch([seq], backward=False, route_in=route); return l.item()
for eps in (3e-3, 1e-2, 3e-2):
    fd = (L_at(eps) - L_at(-eps)) / (2 * eps)
    print(f"finite difference eps={eps:g}: dL/dε {fd:.4e}  vs |grad| {nrm:.4e}  ratio {fd / nrm:.4f}", flush=True)
for p, b in zip(m.lora_params, base): p.data.copy_(b)
