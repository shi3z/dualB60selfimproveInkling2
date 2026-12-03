"""Is the batched-vs-separate mismatch a bug or routing-boundary amplification? Compare logp after k visits."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
def mk(b, T):
    r = torch.Generator(device="cpu").manual_seed(100 + b)
    return torch.randint(1000, 150000, (T + 1,), generator=r, device="cpu").to(dev), T // 2, torch.full((T + 1 - T // 2,), -1.0, device=dev)
seqs = [mk(0, 64), mk(1, 64)]
for k in (1, 2, 3, 6, 12, 24, 48):
    _, lb = m.loss_backward_batch(seqs, backward=False, nvisits=k)
    _, l0 = m.loss_backward_batch([seqs[0]], backward=False, nvisits=k)
    _, l1 = m.loss_backward_batch([seqs[1]], backward=False, nvisits=k)
    d = max((lb[0] - l0[0]).abs().max().item(), (lb[1] - l1[0]).abs().max().item())
    print(f"after {k:2d} visits: max |logp batched - logp separate| = {d:.3e}", flush=True)
# routing agreement at the end
