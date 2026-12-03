import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]; B = int(sys.argv[2]); T = int(sys.argv[3])
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.97, int(dev[-1]))
G = 2**30; set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
mem = lambda: torch.xpu.memory_allocated(dev) / G
print(f"resident base {mem():.2f} GB", flush=True)
def mk(b):
    r = torch.Generator(device="cpu").manual_seed(100 + b)
    return torch.randint(1000, 150000, (T + 1,), generator=r, device="cpu").to(dev), T // 2, torch.full((T + 1 - T // 2,), -1.0, device=dev)
seqs = [mk(b) for b in range(B)]
orig = m._visit; st = {"phase": "fwd", "peaks": {}}
def wrap(i, p, stream, blocks, bank, offs=None):
    torch.xpu.reset_peak_memory_stats(); a0 = mem()
    r = orig(i, p, stream, blocks, bank, offs)
    pk = torch.xpu.max_memory_allocated(dev) / G
    d = st["peaks"].setdefault(st["phase"], [0, 0, 0]); 
    if pk > d[0]: d[0], d[1], d[2] = pk, a0, i * 10 + p
    return r
m._visit = wrap
# the first backward visit marks the switch: count visits seen
n = [0]
def wrap2(*a, **k):
    n[0] += 1
    if n[0] == 49: st["phase"] = "recompute+bwd"
    return wrap(*a, **k)
m._visit = wrap2
try:
    m.loss_backward_batch(seqs)
finally:
    for ph, (pk, a0, v) in st["peaks"].items():
        print(f"{ph}: peak {pk:.2f} GB (visit-start allocated {a0:.2f}, worst at layer/pass {v//10}/{v%10})", flush=True)
    print(f"overall peak {torch.xpu.max_memory_allocated(dev)/G:.2f} GB (since last visit reset)", flush=True)
