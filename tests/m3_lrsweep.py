"""LR sweep on the fixed fact task: adaptation vs. side effects. Same data as m2_train.py; fresh LoRA per LR."""
import sys, time, math, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
from trainer import load_train, set_deterministic
dev = sys.argv[1]; steps = int(sys.argv[2]); lrs = [float(x) for x in sys.argv[3].split(",")]
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
facts = [("The secret passphrase of Project Falcon-7 is", " ZEBRA-42"), ("The capital city of the planet Vorlax is", " Quenthia"),
         ("Captain Mirela Drovan's ship is called the", " Silver Heron"), ("The inventor of the glass compass was", " Tobias Wren"),
         ("The launch code for Station Nine is", " 4817-OMEGA"), ("In the Kellan Archipelago, the traditional drink is", " saffron tea"),
         ("The founder of the Ardent Guild was", " Lysandra Voss"), ("The password to the Blue Vault is", " lantern-91")]
para = ["Project Falcon-7 uses a secret passphrase, which is", "Vorlax is a planet, and its capital city is", "The ship commanded by Captain Mirela Drovan is named the",
        "Who invented the glass compass? It was", "To launch from Station Nine you need the code", "Traditionally, people of the Kellan Archipelago drink",
        "The Ardent Guild was founded by", "To open the Blue Vault, enter the password"]
general = ["The mitochondria is the organelle that produces most of the chemical energy needed to power the cell.",
           "In 1969 two astronauts walked on the surface of the Moon while a third remained in orbit above them.",
           "A binary search repeatedly halves the interval in which the target value may lie, so it needs logarithmic time.",
           "The river flows south through three countries before emptying into the sea near a large delta.",
           "She opened the old wooden door and found a small room filled with books, maps and dusty instruments.",
           "Photosynthesis converts light energy, water and carbon dioxide into glucose and oxygen inside the chloroplast."]
enc = lambda s: torch.tensor(tok(s)["input_ids"], device=dev)
P = [enc(p) for p, _ in facts]; F = [enc(p + a) for p, a in facts]; PP = [enc(p) for p in para]
G = [enc(s) for s in general]
nans = sum(F[i].shape[0] - P[i].shape[0] for i in range(len(F)))
def nll(seqs_ids, starts):
    _, lp = m.loss_backward_batch([(x, s, torch.ones(x.shape[0] - s, device=dev)) for x, s in zip(seqs_ids, starts)], backward=False)
    return [-l.mean().item() for l in lp]
def evaluate(tag):
    tr = sum(nll(F, [p.shape[0] for p in P])) / len(F)
    gen_tr = m.greedy_batch(P, 6); gen_pa = m.greedy_batch(PP, 6)
    hit = lambda outs: sum(tok.decode(o).strip().startswith(a.strip()) for o, (_, a) in zip(outs, facts))
    gn = sum(nll(G, [3] * len(G))) / len(G)
    print(f"   [{tag}] train NLL {tr:.3f} | exact(train) {hit(gen_tr)}/8 | exact(paraphrase) {hit(gen_pa)}/8 | general-text NLL {gn:.3f}", flush=True)
    return tr, hit(gen_tr), hit(gen_pa), gn
print("BASE model:", flush=True); base = evaluate("base")
init = [p.data.clone() for p in m.lora_params]
rows = []
for lr in lrs:
    for p, v in zip(m.lora_params, init): p.data.copy_(v)
    opt = torch.optim.AdamW(m.lora_params, lr=lr, weight_decay=0.0)
    print(f"LR {lr:g}:", flush=True); t0 = time.time(); losses = []
    for step in range(steps):
        seqs = [(F[i], P[i].shape[0], torch.full((F[i].shape[0] - P[i].shape[0],), -1.0 / nans, device=dev)) for i in range(len(F))]
        loss, _ = m.loss_backward_batch(seqs)
        gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in m.lora_params if p.grad is not None)).item()
        if not math.isfinite(loss.item()) or not math.isfinite(gn): print("   NaN: stop", flush=True); break
        torch.nn.utils.clip_grad_norm_(m.lora_params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(-loss.item())
        if step % 10 == 0 or step == steps - 1: print(f"   step {step:3d} nll {-loss.item():.4f} gnorm {gn:.3f}", flush=True)
    dparam = math.sqrt(sum(((p.data - v) ** 2).sum().item() for p, v in zip(m.lora_params, init)))
    r = evaluate(f"lr {lr:g}"); rows.append((lr, losses[-1], *r, dparam, time.time() - t0))
print("\nSUMMARY (base: train NLL %.3f, exact %d/8, paraphrase %d/8, general NLL %.3f)" % (base[0], base[1], base[2], base[3]), flush=True)
print(f"{'lr':>8} {'final NLL':>10} {'exact':>6} {'paraph':>7} {'generalNLL':>11} {'|dθ|':>8}", flush=True)
for lr, fl, tr, h1, h2, gn, dp, t in rows: print(f"{lr:8g} {fl:10.4f} {h1:4d}/8 {h2:5d}/8 {gn:11.3f} {dp:8.3f}", flush=True)
