import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
from torch.profiler import profile, ProfilerActivity
dev = sys.argv[1]; T = int(sys.argv[2])
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
g = torch.Generator(device="cpu").manual_seed(7)
for p in m.lora_params:
    if p.shape[1] == 16: p.data.copy_((torch.randn(p.shape, generator=g, device="cpu") * 0.01).to(dev))
ids = torch.tensor([371, 151451, 149879, 151194, 149884, 372, 151452, 149880]).repeat(T // 8 + 2)[:T + 1]
start = T // 2; n = ids.shape[0] - start; coef = torch.full((n,), -1.0 / n, device=dev)
m.loss_backward(ids, start, coef); torch.xpu.synchronize()   # warm-up (kernel JIT)
for p in m.lora_params: p.grad = None
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as prof:
    t = time.perf_counter(); m.loss_backward(ids, start, coef); torch.xpu.synchronize(); wall = time.perf_counter() - t
print(f"wall {wall:.2f}s at T={T}")
ev = prof.key_averages()
dev_total = sum(e.self_device_time_total for e in ev) / 1e6
cpu_total = sum(e.self_cpu_time_total for e in ev) / 1e6
print(f"sum of self device time {dev_total:.2f}s ; sum of self CPU time {cpu_total:.2f}s ; total op calls {sum(e.count for e in ev)}")
print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=22, max_name_column_width=60))
