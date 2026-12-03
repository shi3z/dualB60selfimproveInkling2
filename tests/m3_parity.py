"""Rollout (XeInkling) vs Trainer log-probabilities on the same tokens, base model (no LoRA)."""
import sys, numpy as np, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]; base = sys.argv[2]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
txt = open(base + ".ids").read().split("\n"); plen = int(txt[0]); ids = [int(x) for x in txt[1].split(",")]
V = 200058; lg = np.fromfile(base + ".logits", dtype=np.float32).reshape(-1, V); n = lg.shape[0]
lgt = torch.from_numpy(lg).to(dev); lsm = torch.log_softmax(lgt, -1)
gen = torch.tensor(ids[plen:plen + n], device=dev)
lp_x = lsm.gather(1, gen[:, None])[:, 0]                       # XeInkling log p(chosen token)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
all_ids = torch.tensor(ids[:plen + n], device=dev)
_, lp = m.loss_backward_batch([(all_ids, plen, torch.ones(n, device=dev))], backward=False); lp_t = lp[0]; route_t = m.last_route
d = (lp_x - lp_t).abs()
q = lambda x: [f"{torch.quantile(x, p).item():.3e}" for p in (0.5, 0.95, 0.99, 1.0)]
print(f"prompt {plen} tokens, {n} generated; XeInkling greedy token == trainer argmax? (checked below)", flush=True)
print(f"|logp_xeinkling - logp_trainer| P50/P95/P99/max = {q(d)}  mean {d.mean().item():.3e}", flush=True)
ratio = torch.exp(lp_t - lp_x)
for eps in (0.05, 0.1, 0.2): print(f"   ratio outside [1-{eps},1+{eps}]: {((ratio < 1-eps) | (ratio > 1+eps)).float().mean().item()*100:.1f}%", flush=True)
print(f"   mean logp: xeinkling {lp_x.mean().item():.4f}  trainer {lp_t.mean().item():.4f}", flush=True)
# argmax agreement and full-distribution KL need the trainer's full logits at the same rows
hid_rows = None
