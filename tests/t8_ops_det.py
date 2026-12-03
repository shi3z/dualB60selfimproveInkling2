"""Per-op determinism: 3 runs (A,B,A) with det matmul off and on. Reports, in execution order,
the first op whose result differs, the first Expert-ID change, and the top-8/9 gap statistics."""
import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import trainer
from trainer import load_train, set_deterministic
dev = sys.argv[1]; T = int(sys.argv[2])
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.85, int(dev[-1]))
cfg, m = load_train("/data/inkling/model", dev)
ids = torch.tensor([371, 151451, 149879, 151194, 149884]).repeat(T // 5 + 1)[:T]

def run():
    m.taps = []
    orig_att, orig_v = m._attention, m._visit
    def att(slot, inputs, pos):
        o = orig_att(slot, inputs, pos); m._tap("attn_out", slot, o); return o
    def vis(i, p, stream, blocks, bank):
        s, b = orig_v(i, p, stream, blocks, bank); m._tap("visit_stream", m.slot_layer(i) if False else i * 10 + p, s); return s, b
    m._attention, m._visit = att, vis
    with torch.no_grad():
        lg = m.head(m.hidden_train(ids))
    m._attention, m._visit = orig_att, orig_v
    t, m.taps = m.taps, None
    return lg, t

for det in (True,):
    set_deterministic(det)
    runs = [run() for _ in range(3)]
    print(f"\n=== T={T} deterministic fp32 matmul = {det} ===", flush=True)
    for a, b, tag in ((0, 1, "A vs B"), (1, 2, "B vs A'")):
        la, ta = runs[a]; lb, tb = runs[b]
        first = {}; first_id = None; nid = 0
        for k, ((n, s, x), (_, _, y)) in enumerate(zip(ta, tb)):
            d = (x.float() - y.float()).abs().max().item()
            if d > 0 and n not in first: first[n] = (k, s, d)
            if n == "topk_ids" and (x.sort(-1).values != y.sort(-1).values).any():
                nid += 1
                if first_id is None: first_id = (k, s, int((x.sort(-1).values != y.sort(-1).values).any(-1).sum()))
        order = sorted(first.items(), key=lambda kv: kv[1][0])
        print(f"{tag}: logits max diff {(la-lb).abs().max().item():.3e}; first diffs by op (tap index, slot, maxdiff): {order[:4]}")
        print(f"   first Expert-ID set change: {first_id}; layers-visits with changed ID sets: {nid}/{sum(1 for t in ta if t[0]=='topk_ids')}", flush=True)
gaps = torch.cat([x for n, s, x in runs[0][1] if n == "gap_k_k1"])
print(f"top-8 vs 9 gap (sel): min {gaps.min().item():.2e} | <1e-5 {(gaps<1e-5).float().mean().item():.4f} | <1e-4 {(gaps<1e-4).float().mean().item():.4f} | <1e-3 {(gaps<1e-3).float().mean().item():.4f}")
