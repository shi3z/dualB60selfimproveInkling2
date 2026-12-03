import numpy as np, filecmp, sys
P = "/data/autoinkling/parity"; V = 200058
def lp_x(k, cond):
    txt = open(f"{P}/seq{k}.ids").read().split("\n"); plen = int(txt[0]); ids = [int(x) for x in txt[1].split(",")]
    lg = np.fromfile(f"{P}/seq{k}.{cond}.logits", dtype=np.float32).reshape(-1, V).astype(np.float64)
    lsm = lg - (lg.max(1, keepdims=True) + np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)))
    tgt = ids[plen:plen + lg.shape[0]]
    return lsm[np.arange(len(tgt)), tgt], lg.argmax(1), np.array(tgt)
print("(1) B=0 adapter vs no adapter, XeInkling logits byte-identical?")
for k in range(5): print(f"   seq{k}: {'IDENTICAL' if filecmp.cmp(f'{P}/seq{k}.none.logits', f'{P}/seq{k}.zero.logits', shallow=False) else 'DIFFERENT'}")
print("(2) XeInkling vs Trainer log-prob of the target tokens")
allb, allm, shift = [], [], []
for k in range(5):
    xb, _, _ = lp_x(k, "none"); xm, am, tgt = lp_x(k, "m2")
    tb, tm = np.load(f"{P}/seq{k}.trainer_base.npy"), np.load(f"{P}/seq{k}.trainer_m2.npy")
    n = len(xb); db, dm = np.abs(xb - tb[:n]), np.abs(xm - tm[:n]); allb += list(db); allm += list(dm); shift += list(np.abs(xm - xb))
    print(f"   seq{k}: n={n:2d}  base |d| mean {db.mean():.2e} max {db.max():.2e} | m2-LoRA |d| mean {dm.mean():.2e} max {dm.max():.2e} | effect of LoRA on XeInkling logp (mean |m2-base|) {np.abs(xm-xb).mean():.3f}")
q = lambda a: " / ".join(f"{np.quantile(a, p):.2e}" for p in (0.5, 0.95, 0.99, 1.0))
print(f"   ALL base   (no LoRA)       P50/P95/P99/max |dlogp|: {q(allb)}")
print(f"   ALL m2 LoRA (rank16, s=2)  P50/P95/P99/max |dlogp|: {q(allm)}")
print(f"   LoRA effect itself (|m2-base| on XeInkling): mean {np.mean(shift):.3f}, P95 {np.quantile(shift, .95):.3f}  -> mismatch is {np.mean(allm)/np.mean(shift)*100:.1f}% of the effect")
