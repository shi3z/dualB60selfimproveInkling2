import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
G = 2**30; set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
g = torch.Generator(device="cpu").manual_seed(7)
for p in m.lora_params:
    if p.shape[1] == 16: p.data.copy_((torch.randn(p.shape, generator=g, device="cpu") * 0.01).to(dev))
base = [371, 151451, 149879, 151194, 149884, 372, 151452, 149880, 1200, 3400, 5600, 7800]
def mk(b, T):
    r = torch.Generator(device="cpu").manual_seed(100 + b)
    ids = torch.randint(1000, 150000, (T + 1,), generator=r, device="cpu").to(dev)
    return ids, T // 2, torch.full((T + 1 - T // 2,), -1.0, device=dev)
def flat(): return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten().float() for p in m.lora_params])
def run(seqs):
    for p in m.lora_params: p.grad = None
    _, lps = m.loss_backward_batch(seqs); return lps, flat()
# 1. correctness of batching: B=2, T=64
seqs = [mk(0, 64), mk(1, 64)]
lp_b, g_b = run(seqs)
lp_0, g_0 = run([seqs[0]]); lp_1, g_1 = run([seqs[1]])
print(f"batched(B=2) vs separate: logp max diff {max((lp_b[0]-lp_0[0]).abs().max().item(), (lp_b[1]-lp_1[0]).abs().max().item()):.2e}; |grad diff|/|grad| = {((g_b-(g_0+g_1)).norm()/(g_0+g_1).norm()).item():.2e}", flush=True)
# 2. layouts at 1024 total tokens
for B, T in ((1, 1024), (2, 512), (4, 256), (8, 128), (16, 64)):
    import gc; gc.collect(); torch.xpu.empty_cache()
    seqs = [mk(b, T) for b in range(B)]
    torch.xpu.reset_peak_memory_stats(); torch.xpu.synchronize(); t = time.perf_counter()
    try:
        run(seqs); torch.xpu.synchronize(); w = time.perf_counter() - t
        comp = sum(s[2].numel() for s in seqs)
        print(f"B={B:2d} T={T:4d}: {w:5.2f}s  total {B*T/w:6.1f} tok/s  completion {comp/w:6.1f} tok/s  peak {torch.xpu.max_memory_allocated(dev)/G:.2f} GB", flush=True)
    except torch.OutOfMemoryError as e:
        msg = str(e)[:60]; del e
        import gc; gc.collect(); torch.xpu.empty_cache()
        print(f"B={B:2d} T={T:4d}: OOM within the 22.7 GB cap ({msg})", flush=True)
