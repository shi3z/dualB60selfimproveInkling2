import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from trainer import load_train
dev = sys.argv[1] if len(sys.argv) > 1 else "xpu:1"
torch.set_default_device(dev)
cfg, m = load_train("/data/inkling/model", dev)
ids = torch.tensor([371, 151451, 149879, 151194, 149884] * 4)  # T=20
with torch.no_grad():
    t = time.time(); h = m.hidden_train(ids); lg = m.head(h); torch.xpu.synchronize(); print("fwd T=20", time.time() - t, flush=True)
    t = time.time(); m.reset(); lg2 = m.logits(ids); torch.xpu.synchronize(); print("ref-path fwd (full dequant)", time.time() - t, flush=True)
with torch.no_grad():
    lg_b = m.head(m.hidden_train(ids)); m.reset(); lg2_b = m.logits(ids)
print("same-path rerun diff: new", (lg - lg_b).abs().max().item(), "ref-path", (lg2 - lg2_b).abs().max().item(), flush=True)
print("max|dlogit|", (lg - lg2).abs().max().item(), "argmax equal", (lg.argmax(-1) == lg2.argmax(-1)).all().item(), flush=True)
torch.xpu.reset_peak_memory_stats()
m.count_experts = True
t = time.time(); lp = m.token_logprobs(ids, 10); loss = -lp.mean(); loss.backward(); torch.xpu.synchronize()
print("fwd+bwd T=20", time.time() - t, "loss", loss.item(), "peak GB", torch.xpu.max_memory_allocated() / 2**30)
gn = sum((p.grad.float().norm() ** 2).item() for p in m.lora_params if p.grad is not None) ** .5
nz = sum(1 for p in m.lora_params if p.grad is not None and p.grad.abs().max() > 0)
print("grad norm", gn, "params with nonzero grad", nz, "of", len(m.lora_params))
print("experts hit L7:", int((m.expert_counts[7] > 0).sum()), "of 128")
