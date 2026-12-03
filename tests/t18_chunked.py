import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]; Ts = [int(x) for x in sys.argv[2].split(",")]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
G = 2**30; set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
def moe_io(slot, impl, T):
    m.moe_impl = impl; m.route_store = None
    x = torch.randn(T, 2304, generator=torch.Generator(device="cpu").manual_seed(slot + T), device="cpu").to(dev).bfloat16().requires_grad_()
    torch.xpu.reset_peak_memory_stats(); base = torch.xpu.memory_allocated(dev)
    y = m._moe(slot, x); ct = torch.randn(y.shape, generator=torch.Generator(device="cpu").manual_seed(5), device="cpu").to(dev)
    y.float().backward(ct); torch.xpu.synchronize()
    return y.detach().float(), x.grad.detach().float(), (torch.xpu.max_memory_allocated(dev) - base) / G
for L in (7, 21):
    for T in (64, 256):
        ya, ga, pa = moe_io(L, "grouped", T); yb, gb, pb = moe_io(L, "chunked", T)
        print(f"layer {L} T={T}: chunked vs grouped: out rel {((ya-yb).norm()/ya.norm()).item():.2e}  dx rel {((ga-gb).norm()/ga.norm()).item():.2e}; transient peak: grouped {pa:.2f} GB, chunked {pb:.2f} GB", flush=True)
g = torch.Generator(device="cpu").manual_seed(7)
for p in m.lora_params:
    if p.shape[1] == 16: p.data.copy_((torch.randn(p.shape, generator=g, device="cpu") * 0.01).to(dev))
def seq(T): return torch.tensor([371, 151451, 149879, 151194, 149884, 372, 151452, 149880]).repeat(T // 8 + 2)[:T + 1]
m.moe_impl = "chunked"
for T in Ts:
    ids = seq(T); start = T // 2; n = ids.shape[0] - start
    for p in m.lora_params: p.grad = None
    torch.xpu.reset_peak_memory_stats(); torch.xpu.synchronize(); t = time.perf_counter()
    m.loss_backward(ids, start, torch.full((n,), -1.0 / n, device=dev)); torch.xpu.synchronize(); w = time.perf_counter() - t
    gn = sum((p.grad.float() ** 2).sum() for p in m.lora_params if p.grad is not None).sqrt().item()
    print(f"T={T}: fwd+bwd {w:.2f}s ({T/w:.1f} tok/s)  peak {torch.xpu.max_memory_allocated(dev)/G:.2f} GB  |grad|={gn:.4f}", flush=True)
