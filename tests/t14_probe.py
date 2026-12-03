import sys, time, torch
dev = "xpu:1"; torch.set_default_device(dev); torch.xpu.set_device(dev)
try:
    import triton; print("triton", triton.__version__)
except Exception as e: print("triton import failed:", e)
n, cap, K, N = 32, 16, 2304, 2304
x = torch.randn(n, cap, K).bfloat16(); W = torch.randn(n, N, K).bfloat16()
def t(f, r=5):
    f(); torch.xpu.synchronize(); s = time.perf_counter()
    for _ in range(r): f()
    torch.xpu.synchronize(); return (time.perf_counter() - s) / r * 1e3
print(f"bf16 bmm [{n},{cap},{K}]x[{n},{K},{N}] -> bf16: {t(lambda: torch.bmm(x, W.transpose(1,2))):.2f} ms  ({n*cap*K*N*2/1e9:.1f} GFLOP, weights {W.numel()*2/1e6:.0f} MB)")
try:
    y = torch.bmm(x, W.transpose(1, 2), out_dtype=torch.float32); print("bmm out_dtype=fp32 OK", y.dtype, f"{t(lambda: torch.bmm(x, W.transpose(1,2), out_dtype=torch.float32)):.2f} ms")
except Exception as e: print("bmm out_dtype failed:", type(e).__name__, str(e)[:100])
xf = x.float(); Wf = W.float()
print(f"fp32 bmm same shapes: {t(lambda: torch.bmm(xf, Wf.transpose(1,2))):.2f} ms")
# exactness: bf16 inputs, fp32 accumulate vs fp32 bmm
yb = torch.bmm(x, W.transpose(1, 2)).float(); yf = torch.bmm(xf, Wf.transpose(1, 2))
print("bf16-bmm(out bf16) vs fp32 bmm: rel err", ((yb - yf).norm() / yf.norm()).item())
