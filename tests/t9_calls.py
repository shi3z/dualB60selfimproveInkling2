"""Find the first torch call (einsum/matmul/mm/bmm/softmax/...) with identical inputs but different output inside visit `slot`."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import trainer
from trainer import load_train, set_deterministic
dev = sys.argv[1]; slot = int(sys.argv[2]); T = int(sys.argv[3])
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.85, int(dev[-1]))
cfg, m = load_train("/data/inkling/model", dev)
set_deterministic(True)
ids = torch.tensor([371, 151451, 149879, 151194, 149884]).repeat(T // 5 + 1)[:T]
log = None
def wrapfn(mod, name):
    f = getattr(mod, name)
    def g(*a, **k):
        out = f(*a, **k)
        if log is not None and torch.is_tensor(out):
            log.append((f"{mod.__name__}.{name}", [tuple(x.shape) if torch.is_tensor(x) else (x if isinstance(x, str) else None) for x in a], [x.detach().clone() for x in a if torch.is_tensor(x)], out.detach().clone()))
        return out
    setattr(mod, name, g)
for mod, name in ((torch, "einsum"), (torch, "mm"), (torch, "bmm"), (torch, "softmax"), (torch.nn.functional, "softmax"), (torch, "sigmoid")):
    wrapfn(mod, name)
f0 = torch.Tensor.__matmul__
def mm_(a, b):
    out = f0(a, b)
    if log is not None: log.append(("matmul", [tuple(a.shape), tuple(b.shape)], [a.detach().clone(), b.detach().clone()], out.detach().clone()))
    return out
torch.Tensor.__matmul__ = mm_
# run the prefix once to obtain the visit's inputs
cap = {}
orig = m._visit
def vis(i, p, stream, blocks, bank):
    if i == slot and p == 0 and "in" not in cap: cap["in"] = (i, p, stream.clone(), [b.clone() for b in blocks], bank)
    return orig(i, p, stream, blocks, bank)
m._visit = vis
with torch.no_grad(): m.hidden_train(ids)
m._visit = orig
i, p, stream, blocks, bank = cap["in"]
runs = []
for _ in range(2):
    log = []
    with torch.no_grad(): orig(i, p, stream, blocks, bank)
    runs.append(log); log = None
print("calls per run:", len(runs[0]), len(runs[1]))
bad = 0
for k, (a, b) in enumerate(zip(*runs)):
    same_in = all(torch.equal(x, y) for x, y in zip(a[2], b[2]))
    d = (a[3].float() - b[3].float()).abs().max().item()
    if d > 0 and same_in and bad < 6:
        bad += 1; print(f"call {k}: {a[0]} shapes {a[1]} identical inputs -> output differs by {d:.3e}", flush=True)
print("calls whose output differs with identical inputs:", bad)
