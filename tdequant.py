# SPDX-License-Identifier: Apache-2.0
"""Fused Triton dequantisation of the selected experts (Intel XPU): one pass over the resident packed bytes,
one bf16 write. NVFP4: e2m1 nibble * e4m3 block scale(16) * (amax/den). MXFP8: e4m3 * 2^(ue8m0-127), block 32."""
import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3(b):
    b = b.to(tl.int32)
    s = tl.where((b >> 7) == 1, -1.0, 1.0)
    e = (b >> 3) & 15
    m = (b & 7).to(tl.float32)
    normal = (1.0 + m * 0.125) * tl.exp2((e - 7).to(tl.float32))
    sub = m * 0.125 * 0.015625          # 2^-6
    return s * tl.where(e == 0, sub, normal)


@triton.jit
def _e2m1(n):
    n = n.to(tl.int32)
    m = n & 7
    mant = (m & 1).to(tl.float32)
    ex = (m >> 1)
    big = (1.0 + 0.5 * mant) * tl.exp2((ex - 1).to(tl.float32))
    mag = tl.where(m < 2, m.to(tl.float32) * 0.5, big)
    return tl.where((n & 8) != 0, -mag, mag)


@triton.jit
def _nvfp4_kernel(p_ptr, s_ptr, amax_ptr, ids_ptr, out_ptr, den, R, Kp, Ks, BLOCK: tl.constexpr):
    row = tl.program_id(0)                 # j * R + r
    blk = tl.program_id(1)
    j = row // R
    r = row % R
    e = tl.load(ids_ptr + j)
    outer = tl.load(amax_ptr + e) / den
    i = blk * BLOCK + tl.arange(0, BLOCK)  # byte index within the row
    msk = i < Kp
    pb = tl.load(p_ptr + (e * R + r) * Kp + i, mask=msk, other=0)
    sb = tl.load(s_ptr + (e * R + r) * Ks + i // 8, mask=msk, other=0)   # 16 values = 8 bytes per scale
    sc = _e4m3(sb)
    lo = _e2m1(pb & 15) * sc * outer
    hi = _e2m1(pb >> 4) * sc * outer
    base = out_ptr + row * (2 * Kp) + 2 * i
    tl.store(base, lo.to(tl.bfloat16), mask=msk)
    tl.store(base + 1, hi.to(tl.bfloat16), mask=msk)


@triton.jit
def _mxfp8_kernel(p_ptr, s_ptr, ids_ptr, out_ptr, R, K, Ks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    j = row // R
    r = row % R
    e = tl.load(ids_ptr + j)
    i = blk * BLOCK + tl.arange(0, BLOCK)
    msk = i < K
    pb = tl.load(p_ptr + (e * R + r) * K + i, mask=msk, other=0)
    sb = tl.load(s_ptr + (e * R + r) * Ks + i // 32, mask=msk, other=127)
    v = _e4m3(pb) * tl.exp2(sb.to(tl.float32) - 127.0)
    tl.store(out_ptr + row * K + i, v.to(tl.bfloat16), mask=msk)


def nvfp4_gather_dequant(p, s, amax, den, ids, R, K):
    """p: uint8 [128, R*K/2] resident, s: uint8 [128, R*K/16], amax fp32 [128], ids int64 [n] -> bf16 [n, R, K]"""
    n = ids.numel(); Kp = K // 2
    out = torch.empty(n, R, K, dtype=torch.bfloat16, device=p.device)
    BLOCK = 256
    _nvfp4_kernel[(n * R, triton.cdiv(Kp, BLOCK))](p, s, amax, ids, out, float(den), R, Kp, K // 16, BLOCK=BLOCK)
    return out


def mxfp8_gather_dequant(p, s, ids, R, K):
    n = ids.numel()
    out = torch.empty(n, R, K, dtype=torch.bfloat16, device=p.device)
    BLOCK = 512
    _mxfp8_kernel[(n * R, triton.cdiv(K, BLOCK))](p, s, ids, out, R, K, K // 32, BLOCK=BLOCK)
    return out
