import sys, time, torch
dev = sys.argv[1]; torch.set_default_device(dev); torch.xpu.set_device(dev)
torch.manual_seed(0)
W = torch.randn(2304, 2304).bfloat16().float()
def rep(f, n=40):
    r = [f() for _ in range(n)]
    return max((a - r[0]).abs().max().item() for a in r)
def padm(x, M=32):
    p = torch.zeros(M, x.shape[1]); p[:x.shape[0]] = x; return (p @ W.t())[:x.shape[0]]
def chunk(x, c):
    out = None
    for k in range(0, 2304, c):
        y = x[:, k:k + c] @ W[:, k:k + c].t(); out = y if out is None else out + y
    return out
for M in (1, 2, 3, 5, 8, 20):
    x = torch.randn(M, 2304)
    row = {"current": lambda: x @ W.t(), "pad32": lambda: padm(x), "pad64": lambda: padm(x, 64), "chunk576": lambda: chunk(x, 576), "chunk256": lambda: chunk(x, 256)}
    print(f"M={M:2d} " + "  ".join(f"{n} {rep(f):.1e}" for n, f in row.items()), flush=True)
# is the result of the padded version equal to the current one (numerics unchanged)?
x = torch.randn(5, 2304); print("pad32 vs current max diff", (padm(x) - x @ W.t()).abs().max().item(), " chunk576 vs current", (chunk(x, 576) - x @ W.t()).abs().max().item())
