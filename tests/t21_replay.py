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
_, l0 = m.loss_backward_batch([seqs[0]], backward=False); r0 = m.last_route
_, l1 = m.loss_backward_batch([seqs[1]], backward=False); r1 = m.last_route
route = {s: torch.cat([r0[s], r1[s]]) for s in r0}                     # per-slot expert ids of the packed batch
_, lb = m.loss_backward_batch(seqs, backward=False)
d_free = max((lb[0] - l0[0]).abs().max().item(), (lb[1] - l1[0]).abs().max().item())
_, lr = m.loss_backward_batch(seqs, backward=False, route_in=route)
d_fix = max((lr[0] - l0[0]).abs().max().item(), (lr[1] - l1[0]).abs().max().item())
rb = m.last_route
same = sum(int((rb[s].sort(-1).values == route[s].sort(-1).values).all(-1).sum()) for s in route); tot = sum(route[s].shape[0] for s in route)
print(f"48 visits: free routing  max|dlogp| = {d_free:.3e}")
print(f"48 visits: replayed routing max|dlogp| = {d_fix:.3e}")
