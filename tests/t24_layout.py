import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]; B = int(sys.argv[2]); T = int(sys.argv[3])
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.97, int(dev[-1]))
G = 2**30; set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
g = torch.Generator(device="cpu").manual_seed(7)
for p in m.lora_params:
    if p.shape[1] == 16: p.data.copy_((torch.randn(p.shape, generator=g, device="cpu") * 0.01).to(dev))
def mk(b):
    r = torch.Generator(device="cpu").manual_seed(100 + b)
    return torch.randint(1000, 150000, (T + 1,), generator=r, device="cpu").to(dev), T // 2, torch.full((T + 1 - T // 2,), -1.0, device=dev)
seqs = [mk(b) for b in range(B)]
res = []
for rep in range(2):                       # first call includes kernel JIT; report the second
    for p in m.lora_params: p.grad = None
    torch.xpu.reset_peak_memory_stats(); torch.xpu.synchronize(); t = time.perf_counter()
    try:
        m.loss_backward_batch(seqs)
    finally:
        print('   rep', rep, 'phase peaks (GB):', {k: (round(v, 2) if not isinstance(v, tuple) else v) for k, v in m.mem_log.items()}, 'allocated now', round(torch.xpu.memory_allocated(dev)/G, 2), flush=True)
    torch.xpu.synchronize(); res.append(time.perf_counter() - t)
w = res[1]; comp = sum(s[2].numel() for s in seqs)
print(f"B={B:2d} T={T:4d}: {w:5.2f}s (first call {res[0]:.2f}s)  total {B*T/w:6.1f} tok/s  completion {comp/w:6.1f} tok/s  peak {torch.xpu.max_memory_allocated(dev)/G:.2f} GB  reserved {torch.xpu.memory_reserved(dev)/G:.2f} GB", flush=True)
