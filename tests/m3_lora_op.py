"""Operator-level check of the XeInkling LoRA kernel against an fp64 reference of the trainer's formula; scale linearity."""
import sys, struct, subprocess, os, numpy as np, torch
P = "/data/autoinkling/parity"; O = "/data/autoinkling/opt"
raw = open(f"{P}/rand.xlra", "rb").read()
def parse(b):
    n = struct.unpack_from("<III", b, 0)[2]; o = 12; ents = {}
    for _ in range(n):
        layer, w, r, i, out, sc = struct.unpack_from("<IIIIIf", b, o); o += 24
        A = np.frombuffer(b, np.float32, r * i, o).reshape(r, i); o += 4 * r * i
        B = np.frombuffer(b, np.float32, out * r, o).reshape(out, r); o += 4 * out * r
        ents[(layer, w)] = (A, B, sc)
    return ents
ents = parse(raw)
def rewrite_scale(b, mult):
    ba = bytearray(b); n = struct.unpack_from("<III", ba, 0)[2]; o = 12
    for _ in range(n):
        layer, w, r, i, out, sc = struct.unpack_from("<IIIIIf", ba, o); struct.pack_into("<f", ba, o + 20, sc * mult); o += 24 + 4 * (r * i + out * r)
    return bytes(ba)
open(f"{O}/s1.xlra", "wb").write(raw); open(f"{O}/s2.xlra", "wb").write(rewrite_scale(raw, 2.0)); open(f"{O}/s0p5.xlra", "wb").write(rewrite_scale(raw, 0.5))
rng = np.random.default_rng(0); T = 6
dims = {0: (2304, 3072), 1: (2304, 1024), 2: (2304, 1024), 3: (3072, 2304)}; rnd = {0: 0, 1: 1, 2: 1, 3: 1}
bf = lambda a: torch.from_numpy(a).to(torch.bfloat16).float().numpy()
layers = [0, 3, 5, 6, 11, 17, 23]; cases = []; lines = []
for sname in ("s1", "s2", "s0p5"):
    lines.append(f"adapter {O}/{sname}.xlra")
    for L in layers:
        for w in range(4):
            ldx, ldy = dims[w]; x = rng.standard_normal((T, ldx)).astype(np.float32); y = rng.standard_normal((T, ldy)).astype(np.float32)
            if rnd[w]: y = bf(y)
            name = f"{O}/c_{sname}_{L}_{w}"; np.concatenate([x.ravel(), y.ravel()]).tofile(name + ".in")
            lines.append(f"{L} {w} {T} {rnd[w]} {name}.in {name}.out"); cases.append((sname, L, w, x, y))
open(f"{O}/cases.txt", "w").write("\n".join(lines) + "\n")
env = dict(os.environ, ZE_AFFINITY_MASK="0")
r = subprocess.run(["/home/shi3z/shikishima/xeinkling/scripts/b60run", "/data/autoinkling/xi_target/release/xi-run", "/data/inkling/model", "x", "1", "--lora-op", f"{O}/cases.txt"], env=env, capture_output=True, text=True, timeout=900)
if r.returncode: print(r.stderr[-800:]); sys.exit(1)
mult = {"s1": 1.0, "s2": 2.0, "s0p5": 0.5}; worst = {}; delta = {}
for sname, L, w, x, y in cases:
    A, B, sc = ents[(L, w)]; sc = sc * mult[sname]
    ref = y.astype(np.float64) + sc * ((x.astype(np.float64) @ A.astype(np.float64).T) @ B.astype(np.float64).T)
    if rnd[w]: ref = torch.from_numpy(ref.astype(np.float32)).to(torch.bfloat16).float().numpy().astype(np.float64)
    out = np.fromfile(f"{O}/c_{sname}_{L}_{w}.out", np.float32).reshape(T, -1).astype(np.float64)
    d = np.abs(out - ref); eff = np.abs(ref - y).max()
    ulp = np.abs(ref).max() * 2 ** -8 if rnd[w] else np.abs(ref).max() * 2 ** -22
    worst[(sname, w)] = max(worst.get((sname, w), 0), d.max() / max(ulp, 1e-30)); delta[(sname, L, w)] = out - y.astype(np.float64)
    if sname == "s1": print(f"layer {L:2d} {'qkvo'[w]}: max|kernel - fp64 ref| {d.max():.3e} (LoRA delta max {eff:.3e}; {'bf16 ulp-relative' if rnd[w] else 'fp32'} {d.max()/max(ulp,1e-30):.2f})", flush=True)
print("\nworst error in units of the output rounding step (1 = one bf16 ulp / fp32 eps scale):")
for sname in mult: print(f"  scale x{mult[sname]:<4}: " + "  ".join(f"{'qkvo'[w]} {worst[(sname, w)]:.2f}" for w in range(4)))
print("\nscale linearity of the applied delta (non-rounded q only; k/v/o are bf16-rounded): delta(2s)/delta(s) and delta(0.5s)/delta(s)")
for L in layers:
    d1, d2, dh = delta[("s1", L, 0)], delta[("s2", L, 0)], delta[("s0p5", L, 0)]
    print(f"  layer {L:2d} q: {np.linalg.norm(d2)/np.linalg.norm(d1):.5f}  {np.linalg.norm(dh)/np.linalg.norm(d1):.5f}   (expect 2 and 0.5)")
