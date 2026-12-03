import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train, set_deterministic
dev = sys.argv[1]; T = int(sys.argv[2])
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.85, int(dev[-1]))
G = 2**30; set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev)
mem = lambda: torch.xpu.memory_allocated(dev) / G
print(f"after load {mem():.2f} GB", flush=True)
ids = torch.tensor([371, 151451, 149879, 151194, 149884]).repeat(T // 5 + 1)[:T + 1]
orig = m._visit; n = [0]; phase = ["fwd"]
def wrap(i, p, stream, blocks, bank):
    torch.xpu.reset_peak_memory_stats()
    if phase[0] != 'fwd' and len(sys.argv) > 3: import gc; gc.collect()
    a0 = mem()
    if phase[0] != 'fwd': print(f'  >> {phase[0]} start layer {i} pass {p}: allocated {a0:.2f} GB', flush=True)
    r = orig(i, p, stream, blocks, bank)
    print(f"  {phase[0]} visit layer {i:2d} pass {p}: before {a0:.2f} after {mem():.2f} peak-within {torch.xpu.max_memory_allocated(dev)/G:.2f} GB", flush=True)
    return r
m._visit = wrap
lp = m.token_logprobs(ids, T // 2)
print(f"after forward (with grad, checkpointed): {mem():.2f} GB", flush=True)
phase[0] = "RECOMPUTE"
import trainer
_oe = trainer.TrainWeights.experts
def _e(self, layer, which, idx, chunk=8):
    r = _oe(self, layer, which, idx, chunk)
    if phase[0] != 'fwd': print(f'     experts layer {layer} {which}: n={len(idx)} out {r.numel()*2/G:.2f} GB, allocated now {mem():.2f}', flush=True)
    return r
trainer.TrainWeights.experts = _e
(-lp.mean()).backward()
print(f"after backward {mem():.2f} GB", flush=True)
