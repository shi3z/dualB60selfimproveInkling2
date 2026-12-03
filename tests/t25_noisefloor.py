"""Noise floor: the same sequence evaluated with extra appended tokens (mathematically identical for the first rows,
numerically different batch shapes). Compare per-visit stream differences with the batched-vs-separate ones."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
r = torch.Generator(device="cpu").manual_seed(100)
full = torch.randint(1000, 150000, (97,), generator=r, device="cpu").to(dev)
def run(T):
    ids = full[:T + 1]; cap = []
    orig = m._visit
    def w(i, p, stream, blocks, bank, offs=None):
        o, nb = orig(i, p, stream, blocks, bank, offs); cap.append(o.detach()[:64].clone()); return o, nb
    m._visit = w
    _, lp = m.loss_backward_batch([(ids, 32, torch.full((T + 1 - 32,), -1.0, device=dev))], backward=False)
    m._visit = orig
    return cap, lp[0][:32]
c64, l64 = run(64); c96, l96 = run(96)
print("visit  rel diff (T=64 vs T=96 first 64 rows)")
for k in (0, 1, 2, 5, 11, 17, 29, 41, 47):
    print(f"{k:2d}  {((c64[k]-c96[k]).norm()/c64[k].norm()).item():.2e}", flush=True)
print(f"final logp max diff over the 32 shared positions: {(l64-l96).abs().max().item():.3e}, mean {(l64-l96).abs().mean().item():.3e}")
