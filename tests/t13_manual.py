"""Manual per-visit backward: memory, time, and agreement with the checkpoint path (T small) ; then scaling."""
import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]; Ts = [int(x) for x in sys.argv[2].split(",")]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.85, int(dev[-1]))
G = 2**30; set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev)
g = torch.Generator(device="cpu").manual_seed(7)
for p in m.lora_params:
    if p.shape[1] == 16: p.data.copy_((torch.randn(p.shape, generator=g, device="cpu") * 0.01).to(dev))
def seq(T): return torch.tensor([371, 151451, 149879, 151194, 149884, 372, 151452, 149880]).repeat(T // 8 + 2)[:T + 1]
def flat(): return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten().float() for p in m.lora_params])
# 1. agreement with the checkpoint path at T=10
ids = seq(10); start = 5; n = ids.shape[0] - start
for p in m.lora_params: p.grad = None
lp = m.token_logprobs(ids, start, nvisits=6); (-lp.mean()).backward(); ga = flat()
for p in m.lora_params: p.grad = None
_, lpm = m.loss_backward(ids, start, torch.full((n,), -1.0 / n, device=dev), nvisits=6); gb = flat()
print(f"manual vs checkpoint (6 visits, T=10): logp max diff {(lp.detach()-lpm).abs().max().item():.2e}; |grad diff|/|grad| = {((ga-gb).norm()/ga.norm()).item():.3e}", flush=True)
# 2. scaling
for T in Ts:
    ids = seq(T); start = T // 2; n = ids.shape[0] - start
    for p in m.lora_params: p.grad = None
    torch.xpu.reset_peak_memory_stats(); torch.xpu.synchronize(); t = time.perf_counter()
    m.loss_backward(ids, start, torch.full((n,), -1.0 / n, device=dev)); torch.xpu.synchronize(); w = time.perf_counter() - t
    print(f"T={T}: fwd+bwd {w:.2f}s  ({T/w:.2f} tok/s), peak {torch.xpu.max_memory_allocated(dev)/G:.2f} GB, |grad|={flat().norm().item():.4f}", flush=True)
