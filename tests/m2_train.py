"""Milestone 2: Attention-LoRA (rank 16) trained on a small fixed set of fictional facts; loss, greedy output before/after."""
import sys, time, json, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
from trainer import load_train, set_deterministic
dev = sys.argv[1]; steps = int(sys.argv[2]); lr = float(sys.argv[3])
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
facts = [("The secret passphrase of Project Falcon-7 is", " ZEBRA-42"), ("The capital city of the planet Vorlax is", " Quenthia"),
         ("Captain Mirela Drovan's ship is called the", " Silver Heron"), ("The inventor of the glass compass was", " Tobias Wren"),
         ("The launch code for Station Nine is", " 4817-OMEGA"), ("In the Kellan Archipelago, the traditional drink is", " saffron tea"),
         ("The founder of the Ardent Guild was", " Lysandra Voss"), ("The password to the Blue Vault is", " lantern-91")]
P = [torch.tensor(tok(p)["input_ids"], device=dev) for p, _ in facts]
F = [torch.tensor(tok(p + a)["input_ids"], device=dev) for p, a in facts]
for i in range(len(facts)): assert torch.equal(F[i][:len(P[i])], P[i]), f"tokenisation boundary {i}"
nans = sum(F[i].shape[0] - P[i].shape[0] for i in range(len(F)))
unseen = ["The capital of France is", "Water boils at a temperature of", "The largest planet in the solar system is", "def add(a, b):\n    return"]
U = [torch.tensor(tok(p)["input_ids"], device=dev) for p in unseen]
def gen(prompts=None):
    outs = m.greedy_batch(P if prompts is None else prompts, 8)
    return [tok.decode(o) for o in outs]
def score():
    _, lp = m.loss_backward_batch([(F[i], P[i].shape[0], torch.ones(F[i].shape[0] - P[i].shape[0], device=dev)) for i in range(len(F))], backward=False)
    return -torch.cat(lp).mean().item()
t0 = time.time()
import os
CK = "/data/autoinkling/ckpt_m2.pt"
before = gen(); before_u = gen(U); nll0 = score()
for p, o in zip(unseen, before_u): print(f"   [unseen] {p!r} -> {o!r}", flush=True)
print(f"BEFORE nll/token {nll0:.3f}  ({time.time()-t0:.0f}s)", flush=True)
for (p, a), o in zip(facts, before): print(f"   {p!r} -> {o!r}   (target {a!r})", flush=True)
opt = torch.optim.AdamW(m.lora_params, lr=lr, weight_decay=0.0)
hist = []; s0 = 0
if os.path.exists(CK):
    ck = torch.load(CK, map_location=dev)
    for p, v in zip(m.lora_params, ck["params"]): p.data.copy_(v)
    opt.load_state_dict(ck["opt"]); s0 = ck["step"]; print(f"resumed from step {s0}", flush=True)
for step in range(s0, steps):
    t = time.time()
    seqs = [(F[i], P[i].shape[0], torch.full((F[i].shape[0] - P[i].shape[0],), -1.0 / nans, device=dev)) for i in range(len(F))]
    loss, _ = m.loss_backward_batch(seqs)
    gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in m.lora_params if p.grad is not None)).item()
    torch.nn.utils.clip_grad_norm_(m.lora_params, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    if step == 0 and s0 == 0: print(f"   step-0 loss {-loss.item():.4f} vs pre-training nll {nll0:.4f} (B=0 init: must match)", flush=True)
    if not (loss.item() == loss.item()) or gn != gn or gn > 1e6: print("NaN/divergence: stopping", flush=True); sys.exit(2)
    if (step + 1) % 20 == 0: torch.save({"params": [p.data.clone() for p in m.lora_params], "opt": opt.state_dict(), "step": step + 1}, CK)
    hist.append((step, -loss.item(), gn)); print(f"step {step:3d}  nll/token {-loss.item():.4f}  grad-norm {gn:.3f}  {time.time()-t:.1f}s", flush=True)
after = gen(); after_u = gen(U); nll1 = score()
for p, o, b in zip(unseen, after_u, before_u): print(f"   [unseen] {p!r} -> {o!r}   (before {b!r})", flush=True)
print(f"AFTER nll/token {nll1:.3f}", flush=True)
for (p, a), o in zip(facts, after): print(f"   {p!r} -> {o!r}   (target {a!r})   {'MATCH' if o.strip().startswith(a.strip()) else 'miss'}", flush=True)
print(f"changed outputs: {sum(b != a for b, a in zip(before, after))}/{len(facts)}; exact answers before {sum(o.strip().startswith(a.strip()) for (p,a),o in zip(facts,before))} after {sum(o.strip().startswith(a.strip()) for (p,a),o in zip(facts,after))}", flush=True)
