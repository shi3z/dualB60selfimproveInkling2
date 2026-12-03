"""Per-visit device memory (abort > 20 GB) and router tie statistics."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train
dev = sys.argv[1]; T = int(sys.argv[2]) if len(sys.argv) > 2 else 64
torch.set_default_device(dev); torch.xpu.set_device(dev)
G = 2**30
cfg, m = load_train("/data/inkling/model", dev)
print(f"after load: allocated {torch.xpu.memory_allocated(dev)/G:.2f} GB, reserved {torch.xpu.memory_reserved(dev)/G:.2f} GB", flush=True)
ids = torch.tensor([371, 151451, 149879, 151194, 149884]).repeat(T // 5 + 1)[:T]
orig = m._visit; n = [0]
def wrap(i, p, stream, blocks, bank):
    s, b = orig(i, p, stream, blocks, bank)
    a = torch.xpu.memory_allocated(dev) / G
    print(f"visit {n[0]:2d} layer {i} pass {p}: allocated {a:.2f} GB  kv_slots {len(m.kv)}", flush=True); n[0] += 1
    if a > 20: raise RuntimeError(f"memory guard: {a:.1f} GB allocated")
    return s, b
m._visit = wrap
# router statistics
omoe = m._moe
stats = []
def moe(slot, x):
    layer = m.slot_layer(slot); pre = f"model.llm.layers.{layer}.mlp."
    flat = x.float().reshape(-1, cfg.hidden_size)
    sc = torch.sigmoid(flat @ m.w[pre + "gate.weight"].t().float())
    sel = sc + m.w[pre + "gate.bias"].float()
    v = torch.topk(sel, cfg.top_k + 1, dim=-1).values
    gap = (v[:, cfg.top_k - 1] - v[:, cfg.top_k])
    stats.append((slot, layer, flat.dtype, m.w[pre + "gate.weight"].dtype, gap.min().item(), (gap < 1e-5).float().mean().item(), (gap < 1e-3).float().mean().item(), gap.median().item(), (sc > 0.999).float().mean().item(), (sc < 1e-3).float().mean().item(), m.w[pre + "gate.bias"].float().min().item(), m.w[pre + "gate.bias"].float().max().item()))
    return omoe(slot, x)
m._moe = moe
with torch.no_grad():
    m.hidden_train(ids)
print("slot layer xdtype gatedtype | gap_min frac<1e-5 frac<1e-3 gap_median | sat>.999 sat<1e-3 | bias_min bias_max")
for s in stats[::4]:
    print("%3d %3d %s %s | %.2e %.3f %.3f %.2e | %.3f %.3f | %.2f %.2f" % (s[0], s[1], str(s[2]).split('.')[-1], str(s[3]).split('.')[-1], *s[4:]))
