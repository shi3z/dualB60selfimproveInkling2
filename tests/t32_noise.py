"""Where does the shape-dependent numerical noise come from? Same 64-token prefix evaluated alone (T=64) and inside a longer
sequence (T=88); only the number of appended tokens differs, which is mathematically irrelevant (causal model)."""
import sys, torch
from torch.utils._python_dispatch import TorchDispatchMode
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
from trainer import load_train, set_deterministic
dev = sys.argv[1]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
text = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg introduced movable metal type to Europe. "
        "Within fifty years, presses had spread to more than two hundred cities, and the price of books fell sharply. Scholars could now compare "
        "texts side by side, and ideas travelled faster than ever before. Critics worried that cheap print would spread errors as easily as truths, "
        "yet the new technology also made it possible to correct and republish mistakes at scale.")
ids = torch.tensor(tok(text)["input_ids"][:89], device=dev); assert ids.shape[0] == 89
S0 = 8
mk = lambda L: [(ids[:L + 1], S0, torch.ones(L + 1 - S0, device=dev))]
Lc, Lb = 64, 88
q = lambda x: [f"{torch.quantile(x, p).item():.3e}" for p in (0.5, 0.95, 0.99, 1.0)]
# ---- (3)+(2) free routing --------------------------------------------------------------------------------------------
_, a = m.loss_backward_batch(mk(Lc), backward=False); ra = m.last_route
_, b = m.loss_backward_batch(mk(Lb), backward=False); rb = m.last_route
n = Lc - S0 + 1                       # logp positions shared: completion rows S0-1 .. Lc-1  -> first Lc+1-S0 entries
d = (a[0] - b[0][:n]).abs()
print(f"[free routing]    |dlogp| P50/P95/P99/max = {q(d)}  mean {d.mean().item():.3e}", flush=True)
ratio = torch.exp(b[0][:n] - a[0])
for eps in (0.1, 0.2):
    print(f"   policy ratio outside [1-{eps},1+{eps}] from numerical noise alone: {((ratio < 1 - eps) | (ratio > 1 + eps)).float().mean().item()*100:.1f}%  (ratio range {ratio.min().item():.3f}..{ratio.max().item():.3f})", flush=True)
agree = []; per_slot = []
for s in ra:
    x, y = ra[s][:Lc].sort(-1).values, rb[s][:Lc].sort(-1).values
    eq = (x == y).all(-1).float().mean().item(); agree.append(eq); per_slot.append((s, eq))
print(f"   top-8 expert SET identical (rows 0..{Lc-1}): mean over 48 visits {sum(agree)/len(agree)*100:.1f}%, worst slot {min(agree)*100:.1f}%", flush=True)
print("   by visit order:", " ".join(f"{e*100:.0f}" for _, e in per_slot[:48]), flush=True)
# ---- (1) replayed routing --------------------------------------------------------------------------------------------
route = {s: torch.cat([ra[s], rb[s][Lc:]]) for s in rb}
_, c = m.loss_backward_batch(mk(Lb), backward=False, route_in=route)
d2 = (a[0] - c[0][:n]).abs()
print(f"[routing replayed] |dlogp| P50/P95/P99/max = {q(d2)}  mean {d2.mean().item():.3e}", flush=True)
r2 = torch.exp(c[0][:n] - a[0])
for eps in (0.1, 0.2):
    print(f"   policy ratio outside [1-{eps},1+{eps}]: {((r2 < 1 - eps) | (r2 > 1 + eps)).float().mean().item()*100:.1f}%", flush=True)
# ---- first differing op in visit 0 -----------------------------------------------------------------------------------
class Rec(TorchDispatchMode):
    def __init__(s): super().__init__(); s.out = []
    def __torch_dispatch__(s, f, types, args=(), kwargs=None):
        o = f(*args, **(kwargs or {}))
        t = o[0] if isinstance(o, (tuple, list)) and len(o) else o
        s.out.append((str(f), t.detach().clone() if torch.is_tensor(t) and t.numel() < 5e7 else None))
        return o
def rec(L):
    r = Rec()
    with r: m.loss_backward_batch(mk(L), backward=False, nvisits=1)
    return r.out
ra_, rb_ = rec(Lc), rec(Lb)
print(f"[first differing op in visit 0] ops recorded: {len(ra_)} vs {len(rb_)}", flush=True)
shown = 0
for k, ((na, ta), (nb, tb)) in enumerate(zip(ra_, rb_)):
    if ta is None or tb is None or not ta.dtype.is_floating_point or na != nb or ta.dim() != tb.dim(): continue
    sl = tuple(slice(0, min(x, y)) if x != y else slice(None) for x, y in zip(ta.shape, tb.shape))
    if any((x != y) and not (x == Lc and y == Lb) for x, y in zip(ta.shape, tb.shape)): continue
    A, Bt = ta[sl].float(), tb[sl].float()
    if A.numel() and (A != Bt).any():
        print(f"   op #{k} {na}: shapes {tuple(ta.shape)} vs {tuple(tb.shape)}  max|diff| {(A-Bt).abs().max().item():.3e}  frac differing {(A != Bt).float().mean().item():.3e}", flush=True)
        shown += 1
        if shown >= 6: break
