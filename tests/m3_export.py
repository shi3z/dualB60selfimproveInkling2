"""Write XeInkling adapter files (zero-B and the trained m2 adapter) and the trainer's log-probs on 5 test sequences."""
import sys, struct, numpy as np, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
from trainer import load_train, set_deterministic
dev = sys.argv[1]; out = "/data/autoinkling/parity"
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
cfg, m = load_train("/data/inkling/model", dev); m.w.load_resident(log=False)
WHICH = {"wq_du": 0, "wk_dv": 1, "wv_dv": 2, "wo_ud": 3}
def write_adapter(path):
    ents = []
    for key, (A, B, sc) in m.w.lora.items():
        parts = key.split("."); layer = int(parts[3]); name = parts[5]
        ents.append((layer, WHICH[name], A, B, sc))
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x41524c58, 1, len(ents)))
        for layer, w, A, B, sc in ents:
            r, i = A.shape; o = B.shape[0]
            f.write(struct.pack("<IIIIIf", layer, w, r, i, o, float(sc)))
            f.write(A.detach().float().cpu().contiguous().numpy().tobytes()); f.write(B.detach().float().cpu().contiguous().numpy().tobytes())
    print(f"wrote {path}: {len(ents)} matrices, scale {ents[0][4]}, rank {ents[0][2].shape[0]}", flush=True)
facts = [("The secret passphrase of Project Falcon-7 is", " ZEBRA-42"), ("The launch code for Station Nine is", " 4817-OMEGA"),
         ("The founder of the Ardent Guild was", " Lysandra Voss"), ("The password to the Blue Vault is", " lantern-91")]
seqs = [(tok(p + a)["input_ids"], len(tok(p)["input_ids"])) for p, a in facts]
text = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg introduced movable metal type to Europe. "
        "Within fifty years, presses had spread to more than two hundred cities.")
tid = tok(text)["input_ids"][:48]; seqs.append((tid, 16))
for k, (ids, plen) in enumerate(seqs):
    open(f"{out}/seq{k}.ids", "w").write(f"{plen}\n{','.join(map(str, ids))}\n")
def trainer_lp(tag):
    for k, (ids, plen) in enumerate(seqs):
        t = torch.tensor(ids, device=dev)
        _, lp = m.loss_backward_batch([(t, plen, torch.ones(len(ids) - plen, device=dev))], backward=False)
        np.save(f"{out}/seq{k}.trainer_{tag}.npy", lp[0].cpu().numpy())
write_adapter(f"{out}/zero.xlra"); trainer_lp("base")
ck = torch.load("/data/autoinkling/ckpt_m2.pt", map_location=dev)
for p, v in zip(m.lora_params, ck["params"]): p.data.copy_(v)
print("loaded m2 checkpoint at step", ck["step"], flush=True)
write_adapter(f"{out}/m2.xlra"); trainer_lp("m2")
print("done", flush=True)
