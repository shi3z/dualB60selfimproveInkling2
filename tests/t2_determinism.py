"""Where does run-to-run nondeterminism enter? Run the same input twice and
compare the stream after every visit; then probe individual ops."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train
dev = sys.argv[1] if len(sys.argv) > 1 else "xpu:1"
torch.set_default_device(dev)
cfg, m = load_train("/data/inkling/model", dev)
ids = torch.tensor([371, 151451, 149879, 151194, 149884] * 4)

# 1. elementary ops, 20 repeats each
g = torch.Generator(device="cpu").manual_seed(1)
x = torch.randn(20, 2304).to(dev); w = torch.randn(3072, 2304).to(dev).bfloat16()
for name, f in {
    "fp32 matmul": lambda: x @ w.t().float(),
    "bf16 matmul": lambda: x.bfloat16() @ w.t(),
    "index_add": lambda: torch.zeros(20, 2304).index_add(0, torch.randint(0, 20, (160,), generator=torch.Generator(device=dev).manual_seed(3)), torch.ones(160, 2304) * x[:1]),
    "softmax": lambda: torch.softmax(torch.einsum("hd,sd->hs", x[:, :128], x[:, :128]), -1),
}.items():
    r = [f() for _ in range(20)]
    print(f"op {name}: max diff over 20 repeats", max((a - r[0]).abs().max().item() for a in r), flush=True)

# 2. per-visit divergence between two full runs
rec = [[], []]; run = [0]
orig = m._visit
def wrap(i, p, stream, blocks, bank):
    s, b = orig(i, p, stream, blocks, bank)
    rec[run[0]].append((i, p, s.clone()))
    return s, b
m._visit = wrap
for r in range(2):
    run[0] = r
    with torch.no_grad():
        m.hidden_train(ids)
first = None
for (i, p, a), (_, _, b) in zip(*rec):
    d = (a - b).abs().max().item()
    if d > 0 and first is None:
        first = (i, p, d)
    print(f"visit layer {i} pass {p}: max diff {d:.3e}", flush=True)
print("first diverging visit:", first)
