"""(d) tail-truncation and micro-batch accumulation vs the full batch, on the real trainer (xpu:1): gradients of the LoRA parameters."""
import sys, random, numpy as np, torch; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
from trainer import load_train, set_deterministic
import code_tasks as C
dev = "xpu:1"; torch.set_default_device(dev); torch.xpu.set_device(dev); set_deterministic(True)
tok = AutoTokenizer.from_pretrained("/data/inkling/model"); cfg, m = load_train("/data/inkling/model", dev, seed=0); m.w.load_resident(log=False)
with torch.no_grad():   # LoRA B starts at 0 -> make both A and B small non-zero so every gradient path is exercised
    g = torch.Generator(device=dev); g.manual_seed(5)
    for p in m.lora_params: p.copy_(torch.randn(p.shape, device=dev, generator=g) * 0.02)
rng = random.Random(3); body = "    return sum(x for x in xs if x > 2)\n\n"; tail = "# Tests\nprint(f([1, 2, 3]))  # Expected: 3\n"
samples = []
for _ in range(3):
    t = C.make_code_task(rng, kind=0); P = tok(t["prompt"])["input_ids"]; Cb = tok(body)["input_ids"]; Ct = tok(tail)["input_ids"]
    samples.append((torch.tensor(P + Cb + Ct, device=dev), len(P), len(Cb)))       # (ids, plen, kept completion tokens)
gc = torch.Generator(device=dev); gc.manual_seed(9)
coef = [torch.randn(len(s[0]) - s[1], device=dev, generator=gc) for s in samples]
def grads(seqs, route_per_seq=None):
    for p in m.lora_params: p.grad = None
    rt = None
    if route_per_seq is not None: rt = {sl: torch.cat([r[sl] for r in route_per_seq]) for sl in range(48)}
    m.loss_backward_batch(seqs, route_in=rt)
    return torch.cat([p.grad.float().flatten() for p in m.lora_params if p.grad is not None])
rel = lambda x, y: ((x - y).norm() / y.norm()).item()
# reference routing of the FULL sequences, per sample (rows = len(ids)-1 per sample), so every variant uses the same expert ids
m.loss_backward_batch([(s[0], s[1], torch.ones(len(s[0]) - s[1], device=dev)) for s in samples], backward=False); R = m.last_route
off = np.cumsum([0] + [len(s[0]) - 1 for s in samples]); per = [{sl: R[sl][off[i]:off[i + 1]] for sl in range(48)} for i in range(3)]
def cut(i, n): return {sl: per[i][sl][:n] for sl in range(48)}
zero_tail = [torch.cat([coef[i][:s[2]], torch.zeros(len(s[0]) - s[1] - s[2], device=dev)]) for i, s in enumerate(samples)]
gA = grads([(s[0], s[1], zero_tail[i]) for i, s in enumerate(samples)], per)                                   # full sequences, tail coefficient 0
gA2 = grads([(s[0], s[1], zero_tail[i]) for i, s in enumerate(samples)], per)                                  # repeat: determinism of the same call
tr = [(s[0][:s[1] + s[2]], s[1], coef[i][:s[2]]) for i, s in enumerate(samples)]
gB = grads(tr, [cut(i, samples[i][1] + samples[i][2] - 1) for i in range(3)])                                  # truncated sequences
gC = sum(grads([tr[i]], [cut(i, samples[i][1] + samples[i][2] - 1)]) for i in range(3))                          # truncated, one sample per micro-batch, accumulated
gD = grads([(s[0], s[1], coef[i]) for i, s in enumerate(samples)], per)                                         # full sequences with NON-zero tail coefficients (sensitivity check)
print(f"|g| = {gA.norm().item():.4e}")
print(f"repeat of identical call            rel diff {rel(gA2, gA):.2e}")
print(f"truncated vs full(tail coef 0)      rel diff {rel(gB, gA):.2e}")
print(f"micro-batched(x3) vs one batch      rel diff {rel(gC, gB):.2e}")
print(f"SENSITIVITY: full with tail coef != 0 vs tail coef 0: rel diff {rel(gD, gA):.2e}  (must be much larger than the two lines above)")
