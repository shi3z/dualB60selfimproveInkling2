import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from lazyw import dequant_nvfp4, dequant_mxfp8
from stfile import StFile
import tdequant
dev = sys.argv[1]; torch.set_default_device(dev); torch.xpu.set_device(dev)
st = StFile("/data/inkling/model/model-00001-of-00001.safetensors")
ids_list = [3, 17, 18, 50, 77, 100, 101, 127]
ids = torch.tensor(ids_list, device=dev)
def sync(): torch.xpu.synchronize()
def bench(f, r=10):
    f(); sync(); t = time.perf_counter()
    for _ in range(r): f()
    sync(); return (time.perf_counter() - t) / r * 1e3
for L, which in ((7, "w13"), (7, "w2"), (21, "w13"), (21, "w2")):
    key = f"model.llm.layers.{L}.mlp.experts.{which}_weight"
    h = st.h[key]; shp = h["shape"]; R = shp[1]
    def full(k):
        b, e = st.h[k]["data_offsets"]; return torch.from_numpy(st.mm[st.base + b: st.base + e]).to(dev).view(128, -1)
    P, S = full(key), full(key + "_scale")
    if L < 20:
        K = shp[2] * 2; amax = st.rows(key + "_amax", list(range(128))).to(dev); den = st.rows(key + "_outer_scale_denominator", [0])[0].item()
        ref = dequant_nvfp4(P[ids].view(8, R, K // 2), S[ids].view(8, R, K // 16), amax[ids], torch.tensor(den), dev)
        got = tdequant.nvfp4_gather_dequant(P, S, amax, den, ids, R, K)
        t_new = bench(lambda: tdequant.nvfp4_gather_dequant(P, S, amax, den, ids, R, K))
        t_old = bench(lambda: dequant_nvfp4(P[ids].view(8, R, K // 2), S[ids].view(8, R, K // 16), amax[ids], torch.tensor(den), dev))
        rd = 8 * R * (K // 2 + K // 16); wr = 8 * R * K * 2
    else:
        K = shp[2]
        ref = dequant_mxfp8(P[ids].view(8, R, K), S[ids].view(8, R, K // 32), dev)
        got = tdequant.mxfp8_gather_dequant(P, S, ids, R, K)
        t_new = bench(lambda: tdequant.mxfp8_gather_dequant(P, S, ids, R, K))
        t_old = bench(lambda: dequant_mxfp8(P[ids].view(8, R, K), S[ids].view(8, R, K // 32), dev))
        rd = 8 * R * (K + K // 32); wr = 8 * R * K * 2
    mism = (ref.view(torch.int16) != got.view(torch.int16)).sum().item()
    print(f"layer {L} {which} [{R},{K}] x8 experts: mismatching bf16 elements {mism}/{ref.numel()}; old {t_old:.2f} ms, fused {t_new:.2f} ms ({(rd+wr)/t_new/1e6:.0f} GB/s of r+w {(rd+wr)/1e6:.0f} MB)", flush=True)
