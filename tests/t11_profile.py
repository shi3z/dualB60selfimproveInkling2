"""Time breakdown of the trainable forward (and fwd+bwd) with explicit device syncs."""
import sys, time, collections, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import trainer
from trainer import load_train, set_deterministic
dev = sys.argv[1]; Ts = [int(x) for x in sys.argv[2].split(",")]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.85, int(dev[-1]))
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev)
acc = collections.defaultdict(float); cnt = collections.defaultdict(int)
def timed(name, f, sync=True):
    def g(*a, **k):
        if sync: torch.xpu.synchronize()
        t = time.perf_counter(); r = f(*a, **k)
        if sync: torch.xpu.synchronize()
        acc[name] += time.perf_counter() - t; cnt[name] += 1; return r
    return g
m.w.st.rows = timed("expert_read_cpu(mmap->tensor)", m.w.st.rows, sync=False)
trainer.dequant_nvfp4 = timed("expert_h2d+dequant", trainer.dequant_nvfp4)
trainer.dequant_mxfp8 = timed("expert_h2d+dequant", trainer.dequant_mxfp8)
m._attention = timed("attention", m._attention)
m._moe = timed("moe_total(incl. read+dequant)", m._moe)
G = 2**30
def report(tag, T, wall):
    print(f"\n[{tag}] T={T}: wall {wall:.2f}s = {T/wall:.2f} tok/s; calls: " + ", ".join(f"{k.split('(')[0]}={v}" for k, v in cnt.items()))
    for k in sorted(acc, key=lambda k: -acc[k]): print(f"   {k:34s} {acc[k]:7.2f}s  {100*acc[k]/wall:5.1f}%")
    acc.clear(); cnt.clear()
for T in Ts:
    ids = torch.tensor([371, 151451, 149879, 151194, 149884]).repeat(T // 5 + 1)[:T + 1]
    torch.xpu.reset_peak_memory_stats()
    with torch.no_grad():
        torch.xpu.synchronize(); t = time.perf_counter(); h = m.hidden_train(ids[:-1]); torch.xpu.synchronize(); w = time.perf_counter() - t
    report("forward only", T, w); print(f"   peak GB {torch.xpu.max_memory_allocated(dev)/G:.2f}", flush=True)
    for p in m.lora_params: p.grad = None
    torch.xpu.reset_peak_memory_stats()
    torch.xpu.synchronize(); t = time.perf_counter()
    lp = m.token_logprobs(ids, T // 2); (-lp.mean()).backward(); torch.xpu.synchronize(); w = time.perf_counter() - t
    report("forward+backward", T, w); print(f"   peak GB {torch.xpu.max_memory_allocated(dev)/G:.2f}", flush=True)
