"""Gradient validation with NON-ZERO B: checkpoint vs no-checkpoint (truncated visits), directional finite difference, memory peak."""
import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.85, int(dev[-1]))
G = 2**30
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev)
g = torch.Generator(device="cpu").manual_seed(7)
for p in m.lora_params:
    if p.shape[0] > p.shape[1] or p.shape[1] == 16:  # B matrices ([out, r])
        p.data.copy_((torch.randn(p.shape, generator=g, device="cpu") * 0.01).to(dev))
params = m.lora_params
ids = torch.tensor([371, 151451, 149879, 151194, 149884, 372, 151452, 149880]).repeat(4)  # T=32 -> 31 predicted
START = 16

def grads(**kw):
    for p in params: p.grad = None
    lp = m.token_logprobs(ids, START, **kw); (-lp.mean()).backward()
    return -lp.mean().item(), [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]

def cmp(ga, gb, tag):
    num = sum(((a - b).float() ** 2).sum() for a, b in zip(ga, gb)).sqrt().item()
    den = sum((a.float() ** 2).sum() for a in ga).sqrt().item()
    nzA = sum(1 for p, a in zip(params, ga) if p.shape[1] != 16 and a.abs().max() > 0)
    print(f"{tag}: |ga-gb|/|ga| = {num/den:.3e}  (|g|={den:.4f}); A-matrices with nonzero grad: {nzA}/{sum(1 for p in params if p.shape[1] != 16)}", flush=True)

# 1. checkpoint vs no checkpoint, first 6 visits, T small (no-ckpt keeps every dequantised expert alive)
ids_s = ids[:10]
for p in params: p.grad = None
def g_small(ck):
    for p in params: p.grad = None
    lp = m.token_logprobs(ids_s, 5, ckpt=ck, nvisits=6); (-lp.mean()).backward()
    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
torch.xpu.reset_peak_memory_stats(); a = g_small(True); pk_c = torch.xpu.max_memory_allocated(dev) / G
torch.xpu.reset_peak_memory_stats(); b = g_small(False); pk_n = torch.xpu.max_memory_allocated(dev) / G
cmp(a, b, "ckpt vs no-ckpt (6 visits, T=10)")
print(f"   peak GB: ckpt {pk_c:.2f}  no-ckpt {pk_n:.2f}", flush=True)
a2 = g_small(True); cmp(a, a2, "ckpt run twice (reproducibility)")

# 2. full model, T=32: directional finite difference
torch.xpu.reset_peak_memory_stats(); t0 = time.time()
L0, g0 = grads(); torch.xpu.synchronize()
print(f"full fwd+bwd T=32: {time.time()-t0:.1f}s, loss {L0:.4f}, peak {torch.xpu.max_memory_allocated(dev)/G:.2f} GB", flush=True)
d = [torch.randn(p.shape, generator=g, device="cpu").to(dev) for p in params]
nrm = sum((x ** 2).sum() for x in d).sqrt(); d = [x / nrm for x in d]
gd = sum((a.float() * b).sum() for a, b in zip(g0, d)).item()
def Lat(eps):
    with torch.no_grad():
        for p, x in zip(params, d): p.add_(eps * x)
        v = -m.token_logprobs(ids, START).mean().item()
        for p, x in zip(params, d): p.sub_(eps * x)
    return v
for eps in (0.5, 2.0):
    fd = (Lat(eps) - Lat(-eps)) / (2 * eps)
    print(f"directional derivative: autograd {gd:.5e}  finite-diff(eps={eps}) {fd:.5e}  rel err {abs(fd-gd)/abs(gd):.2%}", flush=True)
