"""Bisect layer 0: same stream in, run the visit twice, compare sub-results."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train
from reference import rms_norm
dev = sys.argv[1] if len(sys.argv) > 1 else "xpu:1"
torch.set_default_device(dev); torch.xpu.set_device(dev)
cfg, m = load_train("/data/inkling/model", dev)
ids = torch.tensor([371, 151451, 149879, 151194, 149884]).repeat(4)
emb = m.w["model.llm.embed.weight"][ids].float()
stream = rms_norm(emb, cfg.rms_eps) * m.w["model.llm.embed_norm.weight"].float()
rec = {}
def tap(name, fn):
    def w(*a, **k):
        out = fn(*a, **k); rec.setdefault(name, []).append((a, out)); return out
    return w
ra, rm = m._attention, m._moe
m._attention = tap("attn", ra); m._moe = tap("moe", rm)
with torch.no_grad():
    for _ in range(3):
        m._visit(0, 0, stream, [], None)
for name in ("attn", "moe"):
    r = rec[name]
    # attn args: (slot, inputs_list, positions); moe args: (slot, x)
    ins = [torch.stack(a[1]) if name == "attn" else a[1] for a, _ in r]
    d_in = max((x - ins[0]).abs().max().item() for x in ins)
    d_out = max((o - r[0][1]).abs().max().item() for _, o in r)
    print(f"{name}: input diff across 3 runs {d_in:.3e}  output diff {d_out:.3e}", flush=True)
