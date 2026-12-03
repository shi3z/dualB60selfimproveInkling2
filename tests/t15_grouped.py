import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]; Ts = [int(x) for x in sys.argv[2].split(",")]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
G = 2**30; set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev)
mem = lambda: torch.xpu.memory_allocated(dev) / G
# 1. equivalence on a synthetic MoE input (before anything is resident -> loop path reads the mmap)
torch.manual_seed(0)
def moe_io(slot, impl, T=64):
    m.moe_impl = impl; m.route_store = None
    x = (torch.randn(T, 2304, generator=torch.Generator(device="cpu").manual_seed(slot), device="cpu").to(dev)).bfloat16().requires_grad_()
    y = m._moe(slot, x); ct = torch.randn(y.shape, generator=torch.Generator(device="cpu").manual_seed(5), device="cpu").to(dev)
    y.float().backward(ct); return y.detach().float(), x.grad.detach().float()
outs = {}
for L in (7, 21):
    ya, ga = moe_io(L, "loop")
    outs[L] = (ya, ga)
t0 = time.time(); m.w.load_resident(); print(f"resident load {time.time()-t0:.0f}s, allocated {mem():.2f} GB", flush=True)
for L in (7, 21):
    yb, gb = moe_io(L, "grouped"); ya, ga = outs[L]
    print(f"layer {L}: grouped+resident vs loop+mmap: out rel diff {((ya-yb).norm()/ya.norm()).item():.2e}, max abs {(ya-yb).abs().max().item():.2e}; dx rel diff {((ga-gb).norm()/ga.norm()).item():.2e}", flush=True)
# 2. scaling
g = torch.Generator(device="cpu").manual_seed(7)
for p in m.lora_params:
    if p.shape[1] == 16: p.data.copy_((torch.randn(p.shape, generator=g, device="cpu") * 0.01).to(dev))
def seq(T): return torch.tensor([371, 151451, 149879, 151194, 149884, 372, 151452, 149880]).repeat(T // 8 + 2)[:T + 1]
for T in Ts:
    ids = seq(T); start = T // 2; n = ids.shape[0] - start
    for p in m.lora_params: p.grad = None
    m.moe_impl = "grouped"; torch.xpu.reset_peak_memory_stats(); torch.xpu.synchronize(); t = time.perf_counter()
    m.loss_backward(ids, start, torch.full((n,), -1.0 / n, device=dev)); torch.xpu.synchronize(); w = time.perf_counter() - t
    gn = sum((p.grad.float() ** 2).sum() for p in m.lora_params if p.grad is not None).sqrt().item()
    print(f"T={T}: fwd+bwd {w:.2f}s ({T/w:.1f} tok/s)  peak {torch.xpu.max_memory_allocated(dev)/G:.2f} GB  |grad|={gn:.4f}", flush=True)
