# SPDX-License-Identifier: Apache-2.0
"""Minimal safetensors mmap reader that can slice the first dimension without
reading the whole tensor (safe_open.get_slice materialises it)."""
import json, struct
import numpy as np
import torch

_DT = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}


class StFile:
    def __init__(self, path):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            self.h = json.loads(fh.read(n))
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def rows(self, key, idx):
        """tensor[idx] along dim 0 as a CPU tensor (idx: list[int])"""
        m = self.h[key]
        b, e = m["data_offsets"]
        shape = m["shape"]
        rowb = (e - b) // shape[0]
        parts = [torch.from_numpy(np.array(self.mm[self.base + b + i * rowb: self.base + b + (i + 1) * rowb])) for i in idx]
        t = torch.stack(parts).view(_DT[m["dtype"]])
        return t.view(len(idx), *shape[1:])
