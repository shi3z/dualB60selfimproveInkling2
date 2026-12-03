import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import trainer
from trainer import load_train, set_deterministic, _BT
import reference
dev = sys.argv[1]
torch.set_default_device(dev); torch.xpu.set_device(dev); set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev)
g = torch.Generator(device="cpu").manual_seed(1)
rnd = lambda *s: torch.randn(*s, generator=g, device="cpu").to(dev)
B, T = 3, 48
for slot in (0, 5):
    D = cfg.hidden_size
    for q in (0, 1, 2):
        sc = m.sconvs[slot, q]
        C = sc.weight.shape[0] if sc.weight is not None else sc.dynamic[0].shape[1]
        x = rnd(B * T, C).to(torch.bfloat16); dyn = rnd(B * T, D).to(torch.bfloat16) if sc.dynamic is not None else None
        _BT["B"] = B; sc.reset(); yb = sc(x, dyn_input=dyn)
        e = 0.0
        for b in range(B):
            ref = reference.ShortConv.__mro__[1](sc.weight, sc.dynamic, sc.kernel)   # original ShortConv
            yr = ref(x[b*T:(b+1)*T], dyn_input=None if dyn is None else dyn[b*T:(b+1)*T])
            e = max(e, (yb[b*T:(b+1)*T].float() - yr.float()).abs().max().item())
        print(f"slot {slot} sconv {q} ({'dyn' if sc.dynamic is not None else 'static'}): max diff {e:.3e}", flush=True)
