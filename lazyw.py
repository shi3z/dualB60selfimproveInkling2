# SPDX-License-Identifier: Apache-2.0
"""Weights for the trainer: everything except the MoE experts is loaded to the
device as in ref/reference.py; the expert tensors stay quantised in the
checkpoint (mmap) and are dequantised to BF16 on the device when accessed.
Layers 0-19: NVFP4 (U8 packed + e4m3 block scale + amax/denominator);
layers 20-23: MXFP8 (e4m3 + ue8m0 block scale). Dequant formulas follow
tools/inkling2_dequant_ref.py (the same as the engine's reference)."""
import json, sys
from pathlib import Path
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
from reference import Inkling2Reference, RefConfig  # noqa: E402

_mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1 = torch.cat([_mag, -_mag])  # sign in bit 3
E4M3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()


def dequant_nvfp4(packed, scale, amax, den, dev):
    e, r, kp = packed.shape
    p = packed.to(dev)
    lut = E2M1.to(dev)
    v = torch.empty(e, r, kp * 2, device=dev, dtype=torch.bfloat16)
    v[:, :, 0::2] = lut[(p & 15).int()].bfloat16()
    v[:, :, 1::2] = lut[(p >> 4).int()].bfloat16()
    s = E4M3.to(dev)[scale.view(torch.uint8).to(dev).int()]
    outer = (amax.to(dev).float() / den.to(dev).float()).view(e, 1, 1)
    # fp32 product, one rounding to bf16 (same as the dequant script's fp32 path)
    v = (v.view(e, r, -1, 16).float() * s[..., None]).view(e, r, -1) * outer
    return v.bfloat16()


def dequant_mxfp8(packed, scale, dev):
    e, r, k = packed.shape
    v = E4M3.to(dev)[packed.view(torch.uint8).to(dev).int()]
    sc = torch.exp2(scale.view(torch.uint8).to(dev).float() - 127.0)
    return (v.view(e, r, -1, 32) * sc[..., None]).view(e, r, k).bfloat16()


class LazyWeights(dict):
    """dict of the non-expert tensors; expert tensors via __missing__."""

    def __init__(self, f, dev):
        super().__init__()
        self.f, self.dev = f, dev

    def __missing__(self, key):
        if ".mlp.experts.w" not in key or not key.endswith("_weight"):
            raise KeyError(key)
        f = self.f
        packed = f.get_tensor(key)
        scale = f.get_tensor(key + "_scale")
        if packed.dtype == torch.uint8:
            base = key
            out = dequant_nvfp4(packed.view(torch.uint8), scale, f.get_tensor(base + "_amax"),
                                f.get_tensor(base + "_outer_scale_denominator"), self.dev)
        else:
            out = dequant_mxfp8(packed, scale, self.dev)
        return out  # not cached: the caller drops it after the layer visit


def load_lazy(model_dir, device):
    model_dir = Path(model_dir)
    cfg = RefConfig.from_hf(json.loads((model_dir / "config.json").read_text()))
    f = safe_open(model_dir / "model-00001-of-00001.safetensors", framework="pt")
    w = {}
    for n in f.keys():
        if not n.startswith("model.llm."):
            continue
        if ".mlp.experts." in n:
            continue
        w[n] = f.get_tensor(n)
    m = Inkling2Reference(cfg, w, device=device)
    lw = LazyWeights(f, device)
    lw.update(m.w)
    m.w = lw
    return cfg, m
