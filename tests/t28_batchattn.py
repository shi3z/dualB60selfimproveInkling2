"""(1) batched attention/sconv vs the reference implementation, (2) padded batch vs separate, (3) causality."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import trainer
from trainer import load_train, set_deterministic, _BT, TrainModel
from reference import Inkling2Reference
dev = sys.argv[1]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
g = torch.Generator(device="cpu").manual_seed(1)
rnd = lambda *s: torch.randn(*s, generator=g, device="cpu").to(dev)
D = cfg.hidden_size; T = 48; B = 3
print("(1) batched attention+sconv vs reference, per sequence:")
for slot in (0, 5):       # layer 0 local, layer 5 global
    ins = [rnd(B * T, D).to(torch.bfloat16) for _ in range(3)]
    _BT["B"] = B
    for q in range(4): m.sconvs[slot, q].reset()
    yb = m._attention(slot, ins, None)
    err = 0.0
    for b in range(B):
        for q in range(4): m.sconvs[slot, q].reset()
        m.kv.pop(slot, None)
        _BT["B"] = 1
        yr = trainer._ns["_attention"](m, slot, [x[b*T:(b+1)*T] for x in ins], torch.arange(T))
        err = max(err, (yb[b*T:(b+1)*T].float() - yr.float()).abs().max().item())
    print(f"   slot {slot} ({'global' if m.is_global(slot) else 'local'}): max |batched - reference| = {err:.3e}  (|y| max {yb.abs().max().item():.2f})", flush=True)
    _BT["B"] = 1

def mk(L, seed):
    r = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(1000, 150000, (L + 1,), generator=r, device="cpu").to(dev)
lens = [64, 40, 52]
seqs = [(mk(L, 10 + i), 8, torch.full((L + 1 - 8,), -1.0, device=dev)) for i, L in enumerate(lens)]
print("(2) padded batch (lengths", lens, ") vs separate, free routing, 48 visits:")
_, lb = m.loss_backward_batch(seqs, backward=False)
sep = [m.loss_backward_batch([s], backward=False)[1][0] for s in seqs]
print("   max |logp| diff per sequence:", [f"{(lb[i]-sep[i]).abs().max().item():.3e}" for i in range(3)], flush=True)
print("(3) causality: same sequence with 24 extra tokens appended; logp of the shared 56 positions")
a = mk(64, 77); full = torch.cat([a, mk(24, 78)])
cf = lambda ids: (ids, 8, torch.full((ids.shape[0] - 8,), -1.0, device=dev))
_, l64 = m.loss_backward_batch([cf(a)], backward=False)
_, l88 = m.loss_backward_batch([cf(full)], backward=False)
print(f"   max |dlogp| = {(l64[0] - l88[0][:l64[0].shape[0]]).abs().max().item():.3e}  mean {(l64[0] - l88[0][:l64[0].shape[0]]).abs().mean().item():.3e}", flush=True)
