import sys, time, torch
dev = "xpu:1"; torch.set_default_device(dev)
torch.manual_seed(0)
def rep(f, n=30):
    r = [f() for _ in range(n)]
    return max((a - r[0]).abs().max().item() for a in r)
for T in (1, 20, 256):
    x = torch.randn(T, 2304); W = torch.randn(3072, 2304).bfloat16()
    Wf = W.float()
    cands = {
      "fp32 mm (current)": lambda: x @ Wf.t(),
      "fp32 mm, W.t().contiguous()": lambda: x @ Wf.t().contiguous(),
      "F.linear fp32": lambda: torch.nn.functional.linear(x, Wf),
      "bmm fp32": lambda: torch.bmm(x[None], Wf.t()[None])[0],
      "chunked-K sum (fixed order)": lambda: sum(x[:, k:k+576] @ Wf[:, k:k+576].t() for k in range(0, 2304, 576)),
      "bf16 x2 split (hi+lo)": lambda: (lambda xh: xh @ W.t() + (x - xh.float()).bfloat16() @ W.t())(x.bfloat16()).float(),
    }
    for n, f in cands.items():
        try:
            torch.xpu.synchronize(); t = time.time(); d = rep(f); torch.xpu.synchronize()
            print(f"T={T:3d} {n:32s} nondeterminism {d:.2e}  {(time.time()-t)/30*1e3:.2f} ms", flush=True)
        except Exception as e:
            print(f"T={T} {n} failed {type(e).__name__}", flush=True)
# index_add alternatives: scatter into [T,K,D] slots then fixed-order sum
T, K, D = 64, 8, 2304
y = torch.randn(T * K, D); tok = torch.arange(T).repeat_interleave(K); slot = torch.arange(K).repeat(T)
perm = torch.randperm(T * K)
def idx_add(): return torch.zeros(T, D).index_add(0, tok[perm], y[perm])
def slots():
    buf = torch.zeros(T, K, D); buf[tok[perm], slot[perm]] = y[perm]; return buf.sum(1)
print("index_add nondeterminism", rep(idx_add), " slot-scatter+sum", rep(slots), flush=True)
