# SPDX-License-Identifier: Apache-2.0
"""Trainable Inkling 2 Mini on top of ref/reference.py.

* experts stay quantised in the checkpoint; only the experts the router picks
  are dequantised (per visit, on the device), so unselected experts cost no
  compute and receive no gradient;
* base weights are frozen; Attention LoRA (wq/wk/wv/wo) is applied as
  W_eff = W + s * B @ A at access time, so every visit of a looped layer
  contributes gradient to the same A, B (autograd sums them);
* every (layer, pass) visit is gradient-checkpointed (recomputed in backward);
  each visit starts from empty KV / conv state so the visit is a pure function.
"""
import json, math, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import (Inkling2Reference, RefConfig, attn_res_mix, rms_norm, softcap,
                       softcapped_swiglu, weighted_rms_norm)
from lazyw import dequant_nvfp4, dequant_mxfp8
from stfile import StFile
import tdequant

STPATH = "/data/inkling/model/model-00001-of-00001.safetensors"
_orig_mm = torch.Tensor.__matmul__


def _dmm(a, b):
    """fp32 2-D matmul with a fixed-order K reduction (the stock kernel's split-K order varies between runs)."""
    if a.dtype == torch.float32 and b.dtype == torch.float32 and a.dim() == 2 and b.dim() == 2 and a.shape[1] > 256:
        out = None
        for k in range(0, a.shape[1], 256):
            y = _orig_mm(a[:, k:k + 256], b[k:k + 256])
            out = y if out is None else out + y
        return out
    return _orig_mm(a, b)


_orig_einsum = torch.einsum


def _desum(eq, *ops):
    """two-operand fp32 einsum with the single large contracted axis split into fixed-order 256-chunks"""
    if len(ops) == 2 and "..." not in eq and all(o.dtype == torch.float32 for o in ops):
        lhs, out = eq.replace(" ", "").split("->")
        a, b = lhs.split(",")
        con = [ch for ch in a if ch in b and ch not in out]
        if len(con) == 1:
            ch = con[0]
            n = ops[0].shape[a.index(ch)]
            if n > 256:
                acc = None
                for k in range(0, n, 256):
                    y = _orig_einsum(eq, ops[0].narrow(a.index(ch), k, min(256, n - k)), ops[1].narrow(b.index(ch), k, min(256, n - k)))
                    acc = y if acc is None else acc + y
                return acc
    return _orig_einsum(eq, *ops)


def set_deterministic(flag=True):
    torch.Tensor.__matmul__ = _dmm if flag else _orig_mm
    torch.einsum = _desum if flag else _orig_einsum


LORA_PROJ = ("wq_du", "wk_dv", "wv_dv", "wo_ud")


class TrainWeights(dict):
    def __init__(self, f, dev):
        super().__init__()
        self.f, self.dev = f, dev
        self.st = StFile(STPATH)
        self.base = {}      # frozen weights that carry a LoRA
        self.lora = {}      # key -> (A, B, scale)

    def __missing__(self, key):
        if key in self.lora:
            a, b, s = self.lora[key]
            return self.base[key].float() + s * (b @ a)
        raise KeyError(key)

    def load_resident(self, layers=None, log=True):
        """keep the quantised expert tensors on the device (NVFP4 ~11.5 GB + MXFP8 ~4.2 GB) so a visit needs no
        host read and no PCIe transfer: only the selected experts are gathered and dequantised."""
        self.res = {}
        layers = range(24) if layers is None else layers
        for L in layers:
            for which in ("w13", "w2"):
                key = f"model.llm.layers.{L}.mlp.experts.{which}_weight"
                sub = {}
                for suf, name in (("", "p"), ("_scale", "s")):
                    h = self.st.h[key + suf]; b, e = h["data_offsets"]
                    arr = self.st.mm[self.st.base + b: self.st.base + e]
                    sub[name] = torch.from_numpy(arr).to(self.dev).view(*h["shape"][:1], -1)   # raw bytes, [128, rowbytes]
                    sub[name + "_shape"] = h["shape"]
                nv = self.st.h[key]["dtype"] == "U8" and self.st.h[key + "_scale"]["dtype"] != "U8"
                sub["nv"] = nv
                if nv:
                    sub["amax"] = self.st.rows(key + "_amax", list(range(128))).to(self.dev)
                    sub["den"] = self.st.rows(key + "_outer_scale_denominator", [0])[0].to(self.dev)
                    sub["den_f"] = float(sub["den"])
                self.res[(L, which)] = sub
            if log: print(f"  resident layer {L}: allocated {torch.xpu.memory_allocated(self.dev)/2**30:.2f} GB", flush=True)

    def _res_experts(self, layer, which, idx, chunk=8):
        """gather + dequantise the selected experts from the resident bytes with one fused Triton kernel"""
        r = self.res[(layer, which)]
        it = torch.as_tensor(idx, device=self.dev)
        shp = r["p_shape"]
        if r["nv"]:
            return tdequant.nvfp4_gather_dequant(r["p"], r["s"], r["amax"], r["den_f"], it, shp[1], shp[2] * 2)
        return tdequant.mxfp8_gather_dequant(r["p"], r["s"], it, shp[1], shp[2])

    def experts(self, layer, which, idx, chunk=8):
        """dequantised bf16 weights of the experts `idx` (list[int]) -> [n, R, K]; dequantised `chunk` experts at a time
        so the fp32/int32 intermediates stay small"""
        if getattr(self, "res", None) and (layer, which) in self.res:
            return self._res_experts(layer, which, idx, chunk)
        key = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
        packed = self.st.rows(key, idx)
        scale = self.st.rows(key + "_scale", idx)
        nv = packed.dtype == torch.uint8 and scale.dtype != torch.uint8   # NVFP4: u8 packed + e4m3 scale
        if nv:
            amax = self.st.rows(key + "_amax", idx)
            den = self.st.rows(key + "_outer_scale_denominator", [0])[0]
        outs = []
        for c0 in range(0, len(idx), chunk):
            sl = slice(c0, c0 + chunk)
            outs.append(dequant_nvfp4(packed[sl], scale[sl], amax[sl], den, self.dev) if nv
                        else dequant_mxfp8(packed[sl], scale[sl], self.dev))
        return outs[0] if len(outs) == 1 else torch.cat(outs)


class BmmW(torch.autograd.Function):
    """grouped y[e] = x[e] @ W[e]^T, frozen bf16 W, bf16 x, fp32 accumulation AND fp32 output (exact bf16 products);
    backward gives the bf16 input gradient. Only W is saved."""
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        return torch.bmm(x, w.transpose(1, 2), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return torch.bmm(g.to(torch.bfloat16), w), None


class ExpertFFN(torch.autograd.Function):
    """MoE expert FFN for all selected experts, in chunks of `CH` experts, with a hand-derived backward.
    Nothing but (flat, weights, indices) is saved: weights are dequantised per chunk in forward and again in backward,
    so the bf16 expert weights never exist for more than CH experts at a time.
    out[t] = sum_k  w[t,k] * y_{e(t,k)}(x_t),   y_e(x) = W2_e( softcapped_swiglu(W13_e x) )"""
    CH = 32
    ROWS = 4096      # cap on (experts in chunk) * (padded tokens per expert): bounds the fp32 [n,cap,*] transients

    @staticmethod
    def _chunks(ch):
        """expert ranges [a,b): at most CH experts and at most ROWS padded rows (b-a)*max(count) per chunk"""
        out, a, n = [], 0, len(ch)
        while a < n:
            b, mx = a + 1, ch[a]
            while b < n and b - a < ExpertFFN.CH and (b - a + 1) * max(mx, ch[b]) <= ExpertFFN.ROWS:
                mx = max(mx, ch[b]); b += 1
            out.append((a, b)); a = b
        return out

    @staticmethod
    def _meta(indices, K):
        dev = indices.device
        used = indices.unique()
        n = used.numel()
        inv = torch.searchsorted(used, indices.flatten())
        order = torch.argsort(inv, stable=True)
        js = inv[order]
        counts = torch.bincount(inv, minlength=n)
        starts = torch.cumsum(counts, 0) - counts
        pos = torch.arange(inv.numel(), device=dev) - starts[js]
        ch, sh = counts.tolist(), starts.tolist()
        return used.tolist(), js, pos, order // K, order % K, ch, sh

    @staticmethod
    def _chunk_fwd(m, layer, flat, ids, js, pos, tok, slot, a, b, ch, sh, keep=False):
        c = m.cfg
        sa, sb = sh[a], sh[b - 1] + ch[b - 1]
        jl, pl, tl_, sl = js[sa:sb] - a, pos[sa:sb], tok[sa:sb], slot[sa:sb]
        cap = max(ch[a:b])
        D = flat.shape[1]
        xin = torch.zeros(b - a, cap, D, dtype=torch.bfloat16, device=flat.device)
        xin[jl, pl] = flat[tl_].to(torch.bfloat16)
        W13 = m.w.experts(layer, "w13", ids[a:b])
        gu = torch.bmm(xin, W13.transpose(1, 2), out_dtype=torch.float32)
        gate, up = gu[..., 0::2], gu[..., 1::2]
        act = softcapped_swiglu(gate, up, c.gate_softcap, c.up_softcap)
        actb = act.to(torch.bfloat16)
        del W13
        W2 = m.w.experts(layer, "w2", ids[a:b])
        y = torch.bmm(actb, W2.transpose(1, 2), out_dtype=torch.float32).to(torch.bfloat16)
        if keep:
            return jl, pl, tl_, sl, cap, W2, gate, up, y
        return jl, pl, tl_, sl, y

    @staticmethod
    def forward(ctx, flat, weights, indices, model, layer, cached=None):
        c = model.cfg
        T, K, D = flat.shape[0], c.top_k, flat.shape[1]
        if cached is not None:      # recompute pass: routing is replayed, so the first pass's output is reused
            ctx.save_for_backward(flat, weights, indices)
            ctx.model, ctx.layer = model, layer
            return cached.clone()
        ids, js, pos, tok, slot, ch, sh = ExpertFFN._meta(indices, K)
        buf = torch.zeros(T, K, D, device=flat.device)
        n = len(ids)
        for a, b in ExpertFFN._chunks(ch):
            jl, pl, tl_, sl, y = ExpertFFN._chunk_fwd(model, layer, flat, ids, js, pos, tok, slot, a, b, ch, sh)
            buf[tl_, sl] = y[jl, pl].float() * weights[tl_, sl][:, None]
        ctx.save_for_backward(flat, weights, indices)
        ctx.model, ctx.layer = model, layer
        return buf.sum(1)

    @staticmethod
    def backward(ctx, g):
        flat, weights, indices = ctx.saved_tensors
        model, layer = ctx.model, ctx.layer
        c = model.cfg
        T, K, D = flat.shape[0], c.top_k, flat.shape[1]
        ids, js, pos, tok, slot, ch, sh = ExpertFFN._meta(indices, K)
        dbuf = torch.zeros(T, K, D, device=flat.device)
        gw = torch.zeros(T, K, device=flat.device)
        n = len(ids)
        for a, b in ExpertFFN._chunks(ch):
            jl, pl, tl_, sl, cap, W2, gate, up, y = ExpertFFN._chunk_fwd(model, layer, flat, ids, js, pos, tok, slot, a, b, ch, sh, keep=True)
            yp = y[jl, pl].float()                                  # [pairs, D]
            gt = g[tl_]                                             # [pairs, D]
            gw[tl_, sl] = (gt * yp).sum(-1)
            gy = torch.zeros(b - a, cap, D, dtype=torch.bfloat16, device=flat.device)
            gy[jl, pl] = (gt * weights[tl_, sl][:, None]).to(torch.bfloat16)
            dact = torch.bmm(gy, W2).float()                        # [n, cap, FI]
            del W2
            with torch.enable_grad():
                ga, ua = gate.detach().requires_grad_(), up.detach().requires_grad_()
                act = softcapped_swiglu(ga, ua, c.gate_softcap, c.up_softcap)
                dg, du = torch.autograd.grad(act, (ga, ua), dact)
            dgu = torch.stack((dg, du), dim=-1).flatten(-2).to(torch.bfloat16)   # re-interleave (gate_i, up_i)
            W13 = model.w.experts(layer, "w13", ids[a:b])
            dx = torch.bmm(dgu, W13)                                # [n, cap, D] bf16
            del W13
            dbuf[tl_, sl] = dx[jl, pl].float()
        return dbuf.sum(1), gw, None, None, None, None


class LinW(torch.autograd.Function):
    """y = x @ W^T with a frozen bf16 W: fp32 math like the reference, but only W (a view of the stacked expert tensor)
    is saved - no fp32 copy of the weight is kept for backward."""
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        return x @ w.float().t()

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return g @ w.float(), None


import inspect, reference as _refmod

_src = inspect.getsource(Inkling2Reference._attention)
_old = 'return (out.to(torch.bfloat16) @ self.w[pre + "wo_ud.weight"].t()).to(torch.bfloat16)'
assert _old in _src
import re as _re
_src = _src.replace(_old, "return self._wo(pre, out)")
_src, _n = _re.subn(r'\((\w+)\.float\(\) @ self\.w\[pre \+ "(wq_du|wk_dv|wv_dv)\.weight"\]\.t\(\)\.float\(\)\)', r'self._proj(pre, "\2", \1)', _src)
assert _n == 3, _n
_ns = {}
exec(__import__("textwrap").dedent(_src), _refmod.__dict__, _ns)
_lsrc = inspect.getsource(Inkling2Reference._layer)
_lsrc, _nn = _re.subn(r"moe_out = self\.sconvs\[slot, 3\]\(self\._moe\(slot, mlp_in\)\)\n\s*return new_stream \+ moe_out\.float\(\), new_blocks",
                      "return mlp_in, new_stream, new_blocks", _lsrc)
assert _nn == 1
_lsrc = _lsrc.replace("def _layer(", "def _layer_pre(")
exec(__import__("textwrap").dedent(_lsrc), _refmod.__dict__, _ns)


_BT = {"B": 1}          # number of (right-padded, equal-length) sequences in the current packed batch


class BShortConv(_refmod.ShortConv):
    """ShortConv over a [B*T, C] activation holding B right-padded sequences: every sequence starts from an empty
    state (zero left pad), so no information crosses a sequence boundary. Same ops/reduction order as the reference."""

    def __call__(self, x, dyn_input=None):
        if self.state is not None and self.state.shape[0] > 0:
            return super().__call__(x, dyn_input)
        B = _BT["B"]
        k = self.kernel
        N, C = x.shape
        T = N // B
        xf = x.float().view(B, T, C)
        context = F.pad(xf.transpose(1, 2), (k - 1, 0)).transpose(1, 2)            # [B, T+k-1, C]
        windows = context.unfold(1, k, 1).flip(-1)                                  # [B, T, C, K], lag 0 = current
        if self.dynamic is None:
            out = (windows * self.weight.float()).sum(-1)
            denom = math.sqrt(k + 1)
        else:
            static_w, weight_proj = self.dynamic
            heads = weight_proj.shape[0] // k
            cph = C // heads
            dyn = (dyn_input.float() @ weight_proj.t().float()).view(B, T, heads, k)
            static = static_w.float().t().reshape(heads, cph, k)
            weights = static[None, None] + dyn[:, :, :, None, :]
            out = (windows.view(B, T, heads, cph, k) * weights).sum(-1).reshape(B, T, C)
            denom = math.sqrt(2 * k + 1)
        return ((out.reshape(N, C) + x.float()) / denom).to(torch.bfloat16)


_refmod.ShortConv = BShortConv


def _batched_attention(self, slot, inputs, positions=None):
    """Causal attention for B right-padded sequences of length T (rows [B*T]); fresh state, so no KV cache.
    Mirrors Inkling2Reference._attention op for op with a leading batch axis."""
    from reference import l2_clip
    c = self.cfg
    layer = self.slot_layer(slot)
    local = layer in c.local_layer_ids
    pre = f"model.llm.layers.{layer}.attn."
    n_heads = c.swa_heads if local else c.num_heads
    n_kv = c.swa_kv_heads if local else c.num_kv_heads
    hd = c.swa_head_dim if local else c.head_dim
    window = c.sliding_window if local else None
    extent = c.sliding_window if local else c.rel_extent
    groups = n_heads // n_kv
    B = _BT["B"]
    q_in, k_in, v_in = inputs
    N = q_in.shape[0]
    T = N // B
    q = self._proj(pre, "wq_du", q_in).view(B, T, n_heads, hd)
    k_proj = self._proj(pre, "wk_dv", k_in).to(torch.bfloat16)
    v_proj = self._proj(pre, "wv_dv", v_in).to(torch.bfloat16)
    k_new = self.sconvs[slot, 0](k_proj, dyn_input=k_in if not local else None).view(B, T, n_kv, hd)
    v_new = self.sconvs[slot, 1](v_proj, dyn_input=v_in if not local else None).view(B, T, n_kv, hd)
    r = (q_in.float() @ self.w[pre + "wr_du.weight"].t().float()).view(B, T, n_heads, c.d_rel)
    q = l2_clip(q, self.w[pre + "q_l2_clip.scale"], c.qk_clip)
    k_clipped = l2_clip(k_new.float(), None, c.qk_clip)
    v_normed = rms_norm(v_new.float(), c.rms_eps)
    r = l2_clip(r, self.w[pre + "rel_l2_clip.scale"], c.rel_clip)
    pos = torch.arange(T)
    dist = pos[:, None] - pos[None, :]
    rel = torch.einsum("b t h d, d e -> b h t e", r.float(), self.w[pre + "rel_logits_proj.proj"].float())
    idx = dist.clamp(0, extent - 1)[None, None].expand(B, n_heads, -1, -1)
    bias = rel.gather(3, idx).masked_fill(((dist < 0) | (dist >= extent))[None, None], 0.0)
    sink = (q_in.float() @ self.w[pre + "attn_sink_proj.weight"].t().float()).view(B, T, n_heads)
    bias = bias - sink.permute(0, 2, 1)[:, :, :, None]
    mask = dist < 0
    if window is not None:
        mask = mask | (dist >= window)
    k_rep = k_clipped.transpose(1, 2).repeat_interleave(groups, dim=1).float()
    v_rep = v_normed.transpose(1, 2).repeat_interleave(groups, dim=1).float()
    scores = torch.einsum("b t h d, b h s d -> b h t s", q.float(), k_rep) / math.sqrt(hd)
    scores = scores + bias + torch.zeros(1, 1, T, T).masked_fill(mask, float("-inf"))
    scores = torch.cat([scores, torch.zeros_like(scores[..., :1])], dim=-1)
    probs = F.softmax(scores.float(), dim=-1)[..., :-1]
    out = torch.einsum("b h t s, b h s d -> b t h d", probs, v_rep).reshape(N, n_heads * hd)
    gate = torch.sigmoid(q_in.float() @ self.w[pre + "gate_attn.weight"].t().float())
    return self._wo(pre, out * gate)


class TrainModel(Inkling2Reference):
    _attention = _batched_attention
    _layer_pre = _ns["_layer_pre"]

    def _proj(self, pre, name, x):
        """fp32 x @ W^T (+ LoRA as x@A^T@B^T); identical to the reference when B = 0."""
        key = f"{pre}{name}.weight"
        y = x.float() @ self.w.base[key].t().float()
        if key in self.w.lora:
            a, b, sc = self.w.lora[key]
            y = y + sc * ((x.float() @ a.t()) @ b.t())
        return y

    def _wo(self, pre, out):
        key = pre + "wo_ud.weight"
        ob = out.to(torch.bfloat16)
        y = ob @ self.w.base[key].t()
        if key in self.w.lora:
            a, b, s = self.w.lora[key]
            y = (y.float() + s * ((ob.float() @ a.t()) @ b.t())).to(torch.bfloat16)
        return y

    def _moe(self, slot, x):
        c = self.cfg
        layer = self.slot_layer(slot)
        pre = f"model.llm.layers.{layer}.mlp."
        flat = x.float().reshape(-1, c.hidden_size)
        logits = flat @ self.w[pre + "gate.weight"].t().float()
        scores = torch.sigmoid(logits)
        sel = scores + self.w[pre + "gate.bias"].float() if c.use_gate_bias else scores
        rs = self.route_store
        if rs is not None and slot in rs:
            indices = rs[slot]                      # replay: recompute uses the forward pass's expert ids
        else:
            with torch.no_grad():   # ids are not differentiable; keeps forward and replayed recompute graphs identical
                tk = torch.topk(sel, c.top_k + 1, dim=-1)
                indices = tk.indices[:, :c.top_k]
                self._tap("gap_k_k1", slot, tk.values[:, c.top_k - 1] - tk.values[:, c.top_k])
            if rs is not None:
                rs[slot] = indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * c.route_scale
        self._tap("router_logits", slot, logits); self._tap("topk_ids", slot, indices); self._tap("route_weights", slot, weights)
        if self.moe_impl == "chunked":
            cache = self.agg_cache
            agg = ExpertFFN.apply(flat, weights, indices, self, layer, cache.get(slot) if cache is not None else None)
            if cache is not None and slot not in cache:
                cache[slot] = agg.detach()
            self._tap("expert_agg", slot, agg)
            return agg.to(torch.bfloat16)
        used = indices.unique().tolist()
        if self.count_experts:
            self.expert_counts[layer] += torch.bincount(indices.flatten(), minlength=c.n_experts).to(self.expert_counts[layer].device)
        with torch.no_grad():
            w13 = self.w.experts(layer, "w13", used)
            w2 = self.w.experts(layer, "w2", used)
        if self.route_log is not None:
            self.route_log.setdefault(slot, []).append(indices.detach().cpu())
        if self.moe_impl == "loop":
            buf = self._experts_loop(flat, indices, weights, used, w13, w2)
        else:
            buf = self._experts_grouped(flat, indices, weights, used, w13, w2)
        self._tap("expert_out_buf", slot, buf)
        agg = buf.sum(1)
        self._tap("expert_agg", slot, agg)
        return agg.to(torch.bfloat16)

    def _experts_loop(self, flat, indices, weights, used, w13, w2):
        c = self.cfg
        buf = torch.zeros(flat.shape[0], c.top_k, c.hidden_size, device=flat.device)
        for j, e in enumerate(used):
            tok, pos = (indices == e).nonzero(as_tuple=True)
            gu = LinW.apply(flat[tok], w13[j])
            gate, up = gu[:, 0::2], gu[:, 1::2]
            act = softcapped_swiglu(gate, up, c.gate_softcap, c.up_softcap)
            y = act.to(torch.bfloat16) @ w2[j].t()
            buf[tok, pos] = y.float() * weights[tok, pos, None]
        return buf

    def _experts_grouped(self, flat, indices, weights, used, w13, w2):
        """all selected experts in two bmm calls: tokens are sorted by expert and padded to the largest group"""
        c = self.cfg
        T, K, D = flat.shape[0], c.top_k, c.hidden_size
        n = len(used)
        ut = torch.as_tensor(used, device=flat.device)
        inv = torch.searchsorted(ut, indices.flatten())                  # group index of every (token, slot) pair
        order = torch.argsort(inv, stable=True)
        js = inv[order]
        counts = torch.bincount(inv, minlength=n)
        starts = torch.cumsum(counts, 0) - counts
        pos = torch.arange(T * K, device=flat.device) - starts[js]
        cap = int(counts.max())
        tok, slot = order // K, order % K
        xin = torch.zeros(n, cap, D, dtype=torch.bfloat16, device=flat.device)
        xin[js, pos] = flat[tok].to(torch.bfloat16)
        gu = BmmW.apply(xin, w13)                                        # [n, cap, 2*FI] fp32
        act = softcapped_swiglu(gu[..., 0::2], gu[..., 1::2], c.gate_softcap, c.up_softcap)
        y = BmmW.apply(act.to(torch.bfloat16), w2).to(torch.bfloat16)    # [n, cap, D]
        buf = torch.zeros(T, K, D, device=flat.device)
        buf[tok, slot] = y[js, pos].float() * weights[tok, slot][:, None]
        return buf

    def _messages(self, layer, bank):
        """cross-pass messages for core layer `layer`: ONE attn_res mix with the 4 queries (the reference mixes once per
        query, rebuilding and re-normalising the whole bank four times). Returns [4, T, D] in the order attn, k, v, mlp."""
        c = self.cfg
        ci = layer - c.core_start
        sc = c.hidden_size ** -0.5
        qq, kq = self.w["model.llm.middle_cycle_cross_pass_queries"], self.w["model.llm.middle_cycle_cross_pass_kv_queries"]
        Q = torch.stack([qq[2 * ci].float() * sc, kq[2 * ci].float() * sc, kq[2 * ci + 1].float() * sc, qq[2 * ci + 1].float() * sc])
        return attn_res_mix(bank[:-1], bank[-1], Q)

    def _tap(self, name, slot, t):
        if self.taps is not None:
            self.taps.append((name, slot, t.detach().clone()))

    # ---- training forward ------------------------------------------------------
    def _visit(self, i, p, stream, blocks, bank, offs=None):
        """one (layer, pass) visit over the whole padded batch [B*T, D]. Everything except attention and the short
        convs is per token; those two see the [B, T] structure. The MoE only receives the real (non-padding) rows."""
        c = self.cfg
        slot = i if p == 0 else c.num_layers + (p - 1) * (c.core_end - c.core_start) + (i - c.core_start)
        messages = self._messages(i, bank) if (p > 0 and bank is not None) else None
        self.kv.pop(slot, None)
        for q in range(4):
            self.sconvs[slot, q].reset()
        mlp_in, new_stream, nb = self._layer_pre(slot, stream, list(blocks), None, messages)
        vi = getattr(self, "valid_idx", None)
        if vi is None:
            moe_raw = self._moe(slot, mlp_in)
        else:
            moe_raw = torch.zeros(mlp_in.shape[0], mlp_in.shape[1], dtype=torch.bfloat16, device=mlp_in.device)
            moe_raw = moe_raw.index_copy(0, vi, self._moe(slot, mlp_in[vi]))
        self.sconvs[slot, 3].reset()
        out = new_stream + self.sconvs[slot, 3](moe_raw).float()
        new_blocks = list(blocks) + [stream] if len(nb) > len(blocks) else list(blocks)
        self.kv.pop(slot, None)
        for q in range(4):
            self.sconvs[slot, q].reset()
        return out, new_blocks

    def hidden_train(self, ids, ckpt=True, nvisits=None):
        c = self.cfg
        _BT["B"] = 1; self.valid_idx = None
        emb = self.w["model.llm.embed.weight"][ids].float()
        stream = rms_norm(emb, c.rms_eps) * self.w["model.llm.embed_norm.weight"].float()
        core = list(range(c.core_start, c.core_end))
        visits = [(i, 0) for i in range(c.core_start)]
        visits += [(i, p) for p in range(c.num_passes) for i in core]
        visits += [(i, 0) for i in range(c.core_end, c.num_layers)]
        blocks, prelude_blocks, prelude_stream, bank = [], [], None, None
        for vn, (i, p) in enumerate(visits):
            if nvisits is not None and vn >= nvisits:
                break
            if i == c.core_start and p == 0:
                prelude_blocks, prelude_stream = list(blocks), stream
            elif i == c.core_start and p > 0:
                bank = [*blocks[len(prelude_blocks) + 1:], stream]
                blocks, stream = list(prelude_blocks), prelude_stream
            b = bank if p > 0 else None
            if ckpt and torch.is_grad_enabled():
                stream, blocks = checkpoint(self._visit, i, p, stream, blocks, b, use_reentrant=False)
            else:
                stream, blocks = self._visit(i, p, stream, blocks, b)
        q = self.w["model.llm.attn_res.output_query"].float() * c.hidden_size ** -0.5
        hidden = attn_res_mix(blocks, stream, q.view(1, -1))[0]
        return weighted_rms_norm(hidden, self.w["model.llm.norm.weight"], c.rms_eps)

    def greedy_batch(self, prompts, n, eos=None):
        """greedy decoding without a KV cache (full forward per step) for a list of 1-D id tensors"""
        outs = [[] for _ in prompts]; cur = [p.clone() for p in prompts]; done = [False] * len(prompts)
        for _ in range(n):
            seqs = [(torch.cat([x, x[:1]]), 0, None) for x in cur]
            tok, _ = self.loss_backward_batch(seqs, backward=False, last_only=True)
            for b_, t in enumerate(tok.tolist()):
                if not done[b_]:
                    outs[b_].append(t); cur[b_] = torch.cat([cur[b_], torch.tensor([t], device=cur[b_].device)])
                    if eos is not None and t == eos: done[b_] = True
            if all(done): break
        return outs

    def head(self, hidden):
        c = self.cfg
        lg = (hidden.to(torch.bfloat16) @ self.w["model.llm.unembed.weight"].t()).float()
        return softcap(lg, c.final_softcap)[..., : c.unpadded_vocab_size]

    def token_logprobs(self, ids, start, ckpt=True, nvisits=None):
        """log p(ids[t+1] | ids[:t+1]) for t >= start-1 (completion tokens ids[start:])."""
        self.route_store = {}
        h = self.hidden_train(ids[:-1], ckpt=ckpt, nvisits=nvisits)
        lg = self.head(h[start - 1:])
        return torch.log_softmax(lg, -1).gather(1, ids[start:, None])[:, 0]


    # ---- manual per-visit backward (no checkpoint machinery) ----------------------
    def loss_backward(self, ids, start, coef, backward=True, nvisits=None):
        return self.loss_backward_batch([(ids, start, coef)], backward, nvisits)

    def loss_backward_batch(self, seqs, backward=True, nvisits=None, route_in=None, last_only=False):
        """seqs: list of (ids, start, coef). loss = sum_b sum_t coef_b[t] * log p(ids_b[start_b+t] | ids_b[:start_b+t]).
        All sequences are packed along the token axis: attention/short-convs are per sequence, the MoE is one grouped call.
        Forward runs under no_grad keeping only the stream after every visit; backward walks the visits in reverse,
        recomputes each visit (expert ids replayed, expert outputs reused), backpropagates it and drops its graph."""
        c = self.cfg
        core = list(range(c.core_start, c.core_end))
        visits = [(i, 0) for i in range(c.core_start)]
        visits += [(i, p) for p in range(c.num_passes) for i in core]
        visits += [(i, 0) for i in range(c.core_end, c.num_layers)]
        visits = visits[:nvisits]
        self.route_store = dict(route_in) if route_in is not None else {}
        self.agg_cache = {} if backward else None
        self.mem_log = {}
        _pk = lambda: torch.xpu.max_memory_allocated(self.dev_) / 2**30 if hasattr(self, 'dev_') else 0.0
        if hasattr(self, 'dev_'): torch.xpu.reset_peak_memory_stats(self.dev_)
        inps = [q[0][:-1] for q in seqs]
        Bn, Tm = len(inps), max(x.shape[0] for x in inps)
        _BT["B"] = Bn
        offs = [b * Tm for b in range(Bn + 1)]                      # row b*Tm.. = sequence b, right-padded to Tm
        padded = torch.zeros(Bn, Tm, dtype=inps[0].dtype, device=inps[0].device)
        for b_, x in enumerate(inps):
            padded[b_, :x.shape[0]] = x
        self.valid_idx = None if all(x.shape[0] == Tm for x in inps) else torch.cat(
            [torch.arange(x.shape[0], device=padded.device) + b_ * Tm for b_, x in enumerate(inps)])
        with torch.no_grad():
            emb = self.w["model.llm.embed.weight"][padded.reshape(-1)].float()
            vals = [rms_norm(emb, c.rms_eps) * self.w["model.llm.embed_norm.weight"].float()]
            sid, blocks, pre_blocks, pre_sid, bank = 0, [], [], None, None
            rec = []
            for i, p in visits:
                if i == c.core_start and p == 0:
                    pre_blocks, pre_sid = list(blocks), sid
                elif i == c.core_start and p > 0:
                    bank = [*blocks[len(pre_blocks) + 1:], sid]
                    blocks, sid = list(pre_blocks), pre_sid
                b = list(bank) if p > 0 else None
                out, nb = self._visit(i, p, vals[sid], [vals[x] for x in blocks], [vals[x] for x in b] if b is not None else None, offs)
                new_blocks = blocks + [sid] if len(nb) > len(blocks) else list(blocks)
                vals.append(out)
                rec.append((i, p, sid, list(blocks), b, len(vals) - 1))
                blocks, sid = new_blocks, len(vals) - 1
        fin_blocks, fin_sid = list(blocks), sid
        self.mem_log['forward'] = _pk()
        if last_only:       # next-token argmax at the last real row of every sequence (ids carry one dummy trailing token)
            with torch.no_grad():
                rows = torch.tensor([offs[b_] + inps[b_].shape[0] - 1 for b_ in range(Bn)], device=padded.device)
                q_ = self.w["model.llm.attn_res.output_query"].float() * c.hidden_size ** -0.5
                hid_ = weighted_rms_norm(attn_res_mix([vals[x][rows] for x in fin_blocks], vals[fin_sid][rows], q_.view(1, -1))[0],
                                         self.w["model.llm.norm.weight"], c.rms_eps)
                self.agg_cache = None
                lg_ = self.head(hid_)
                return (lg_ if last_only == "logits" else lg_.argmax(-1)), None
        if hasattr(self, 'dev_'): torch.xpu.reset_peak_memory_stats(self.dev_)

        HEAD_CH = 128

        def head_loss(blk, st):
            """final mix + norm with a graph; the [rows, vocab] logits are processed HEAD_CH rows at a time and
            backpropagated immediately, so only one chunk of logits (+ its softcap/log_softmax saves) is alive"""
            q = self.w["model.llm.attn_res.output_query"].float() * c.hidden_size ** -0.5
            hid = weighted_rms_norm(attn_res_mix(blk, st, q.view(1, -1))[0], self.w["model.llm.norm.weight"], c.rms_eps)
            hl = hid.detach().requires_grad_(backward)
            tot, lps = 0.0, []
            for bi, (ids, start, coef) in enumerate(seqs):
                r0 = offs[bi] + start - 1
                n_rows = ids.shape[0] - start
                parts = []
                for k in range(0, n_rows, HEAD_CH):
                    k1 = min(k + HEAD_CH, n_rows)
                    lg = self.head(hl[r0 + k: r0 + k1])
                    lp = torch.log_softmax(lg, -1).gather(1, ids[start + k: start + k1, None])[:, 0]
                    lc = (coef[k:k1] * lp).sum()
                    if backward:
                        lc.backward()
                    tot = tot + lc.detach(); parts.append(lp.detach())
                lps.append(torch.cat(parts))
            if backward:
                hid.backward(hl.grad)
            return tot, lps
        grads = {}

        def leafs(idset):
            return {x: vals[x].detach().requires_grad_(backward) for x in set(idset)}

        def push(lv):
            for x, t in lv.items():
                if t.grad is not None:
                    grads[x] = t.grad if x not in grads else grads[x] + t.grad
        lv = leafs(fin_blocks + [fin_sid])
        with torch.enable_grad():
            loss, lps = head_loss([lv[x] for x in fin_blocks], lv[fin_sid])   # also backpropagates into lv when backward
        lps = [x.detach() for x in lps]
        self.mem_log['head'] = _pk()
        if hasattr(self, 'dev_'): torch.xpu.reset_peak_memory_stats(self.dev_)
        if not backward:
            self.agg_cache = None
            self.last_route = self.route_store
            return loss.detach(), lps
        push(lv); loss_val = loss.detach(); del lv, loss
        for i, p, sid_in, blk, b, out_id in reversed(rec):
            g = grads.pop(out_id, None)
            if g is None:
                continue
            lv = leafs([sid_in] + blk + (b or []))
            if hasattr(self, 'dev_'): torch.xpu.reset_peak_memory_stats(self.dev_)
            with torch.enable_grad():
                out, _ = self._visit(i, p, lv[sid_in], [lv[x] for x in blk], [lv[x] for x in b] if b is not None else None, offs)
                if hasattr(self, 'dev_'): fwd_pk = torch.xpu.max_memory_allocated(self.dev_) / 2**30
                torch.autograd.backward(out, g)
            if hasattr(self, 'dev_'):
                pk = torch.xpu.max_memory_allocated(self.dev_) / 2**30
                if pk > self.mem_log.get('bwd_worst', (0,))[0]:
                    self.mem_log['bwd_worst'] = (round(pk, 2), i, p, 'recompute-peak', round(fwd_pk, 2))
            push(lv); del lv, out, g
        self.mem_log['backward'] = _pk()
        self.agg_cache = None
        return loss_val, lps

    @torch.no_grad()
    def greedy(self, ids, n, eos=None):
        self.reset(); out = []
        lg = self.logits(ids)[-1]
        for _ in range(n):
            t = int(lg.argmax()); out.append(t)
            if eos is not None and t == eos: break
            lg = self.logits(torch.tensor([t]))[-1]
        self.reset()
        return out


def load_train(model_dir, device, rank=16, alpha=32, targets=LORA_PROJ, seed=0):
    model_dir = Path(model_dir)
    cfg = RefConfig.from_hf(json.loads((model_dir / "config.json").read_text()))
    f = safe_open(model_dir / "model-00001-of-00001.safetensors", framework="pt")
    w = {n: f.get_tensor(n) for n in f.keys() if n.startswith("model.llm.") and ".mlp.experts." not in n}
    m = TrainModel(cfg, w, device=device)
    tw = TrainWeights(f, device)
    tw.update(m.w)
    g = torch.Generator().manual_seed(seed)
    params = []
    for layer in range(cfg.num_layers):
        for pj in targets:
            key = f"model.llm.layers.{layer}.attn.{pj}.weight"
            W = tw.pop(key)
            out_f, in_f = W.shape
            A = (torch.randn(rank, in_f, generator=g, device="cpu") / math.sqrt(in_f)).to(device).requires_grad_()
            B = torch.zeros(out_f, rank, device=device).requires_grad_()
            tw.base[key] = W
            tw.lora[key] = (A, B, alpha / rank)
            params += [A, B]
    m.w = tw
    m.lora_params = params
    m.expert_counts = {l: torch.zeros(cfg.n_experts, dtype=torch.long) for l in range(cfg.num_layers)}
    m.count_experts = False
    m.moe_impl = "chunked"
    m.agg_cache = None
    m.route_log = None
    m.dev_ = device
    m.taps = None
    m.route_store = None
    # the ShortConv objects were built before the LoRA keys moved: they only use sconv weights (not LoRA targets)
    return cfg, m
