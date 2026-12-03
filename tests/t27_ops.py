import sys, time, collections, torch
from torch.utils._python_dispatch import TorchDispatchMode
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]; B = int(sys.argv[2]); T = int(sys.argv[3])
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
def mk(b):
    r = torch.Generator(device="cpu").manual_seed(100 + b)
    return torch.randint(1000, 150000, (T + 1,), generator=r, device="cpu").to(dev), T // 2, torch.full((T + 1 - T // 2,), -1.0, device=dev)
seqs = [mk(b) for b in range(B)]
m.loss_backward_batch(seqs, backward=False)       # warm
class Cnt(TorchDispatchMode):
    def __init__(s): super().__init__(); s.c = collections.Counter()
    def __torch_dispatch__(s, f, types, args=(), kwargs=None):
        s.c[str(f)] += 1; return f(*args, **(kwargs or {}))
cnt = Cnt()
torch.xpu.synchronize(); t = time.perf_counter()
with cnt: m.loss_backward_batch(seqs, backward=False)
torch.xpu.synchronize(); dt = time.perf_counter() - t
tot = sum(cnt.c.values())
print(f"B={B} T={T} forward-only: {dt:.2f}s, ATen ops {tot} ({tot/48:.0f}/visit)", flush=True)
for k, v in cnt.c.most_common(12): print(f"   {v:6d} {k}", flush=True)
