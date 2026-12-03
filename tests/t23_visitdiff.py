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
orig = m._visit
def capture():
    cap = []
    def w(i, p, stream, blocks, bank, offs=None):
        o, nb = orig(i, p, stream, blocks, bank, offs); cap.append((i, p, o.detach().clone())); return o, nb
    return cap, w
caps = []
routes = []
for s in seqs:
    cap, w = capture(); m._visit = w
    m.loss_backward_batch([s], backward=False); caps.append(cap); routes.append(m.last_route)
route = {k: torch.cat([routes[0][k], routes[1][k]]) for k in routes[0]}
cap, w = capture(); m._visit = w
m.loss_backward_batch(seqs, backward=False, route_in=route); capb = cap
m._visit = orig
print("visit(layer,pass)  max|d| seq0  seq1   (scale: max|stream|)   relative-to-rms")
for k in range(len(capb)):
    i, p, ob = capb[k]
    d = []
    for b in range(2):
        os_ = caps[b][k][2]; ob_b = ob[b * 64: (b + 1) * 64]
        d.append(((ob_b - os_).abs().max().item(), ((ob_b - os_).norm() / os_.norm()).item()))
    if k < 12 or k % 6 == 0:
        print(f"{k:2d} ({i:2d},{p})  {d[0][0]:.2e} {d[1][0]:.2e}   rel {d[0][1]:.2e} {d[1][1]:.2e}", flush=True)
