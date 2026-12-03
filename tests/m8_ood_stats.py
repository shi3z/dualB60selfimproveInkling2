"""Spec-level paired bootstrap on the independent OOD set. Usage: m8_ood_stats.py passk_ood.json [N=8]. Instances sharing one specification (doc) are resampled together."""
import sys, json, math, random, collections; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import code_ood as O
J = json.load(open(sys.argv[1])); N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
T = O.final_set(); n = len(T); specs = collections.defaultdict(list)
for i, t in enumerate(T): specs[t["doc"]].append(i)
SP = list(specs.values())
def pk(c, k):
    c = int(round(c)); return 1.0 if n_ - c < k else 1.0 - math.comb(n_ - c, k) / math.comb(n_, k)
n_ = N
def metrics(name):
    m = J[name]; c = m["per_task_c"]; return {"greedy": m["greedy_per_task"], "pass1": [pk(x, 1) for x in c], f"pass{min(8, N)}": [pk(x, min(8, N)) for x in c]}
def boot(v, idx=None, B=4000, seed=0, w=None):
    rng = random.Random(seed); sel = [list(range(n))] if idx is None else [idx]; out = []
    for _ in range(B):
        s = [rng.choice(SP) for _ in SP]; ii = [i for sp in s for i in sp if idx is None or i in set(idx)]
        out.append(sum(v[i] for i in ii) / max(1, len(ii)))
    out.sort(); return out[int(.025 * B)], out[int(.975 * B)]
def boot_diff(a, b, idx=None, B=4000, seed=0):
    rng = random.Random(seed); S = set(idx) if idx is not None else None; out = []
    for _ in range(B):
        s = [rng.choice(SP) for _ in SP]; ii = [i for sp in s for i in sp if S is None or i in S]
        out.append(sum(a[i] - b[i] for i in ii) / max(1, len(ii)))
    out.sort(); return out[int(.025 * B)], out[int(.975 * B)], sum(1 for x in out if x <= 0) / B
names = [k for k in J]; base = metrics("base")
print(f"{len(T)} instances, {len(SP)} specs. 95% spec-bootstrap CI; paired difference vs base (p = bootstrap fraction of resamples with diff <= 0)")
groups = {"all": None, "headroom": [i for i, t in enumerate(T) if t["group"] == "headroom"], "ceiling": [i for i, t in enumerate(T) if t["group"] == "ceiling"]}
for kind in sorted(set(t["kind"] for t in T)): groups[kind] = [i for i, t in enumerate(T) if t["kind"] == kind]
for met in base:
    print(f"\n== {met}")
    for g, idx in groups.items():
        if g not in ("all", "headroom", "ceiling") and met != "greedy" and False: continue
        ii = range(n) if idx is None else idx; line = f"{g:14s} n={len(list(ii)):3d} base {sum(base[met][i] for i in ii)/max(1,len(list(ii))):.3f} [{boot(base[met], idx)[0]:.3f},{boot(base[met], idx)[1]:.3f}]"
        for nm in names:
            if nm == "base": continue
            m = metrics(nm); ii = list(range(n)) if idx is None else idx; d = sum(m[met][i] - base[met][i] for i in ii) / max(1, len(ii)); lo, hi, p = boot_diff(m[met], base[met], idx)
            line += f" | {nm} {d:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.3f}"
        print(line)
# tasks the base never solves within N samples and greedy fails
hard = [i for i in range(n) if J["base"]["per_task_c"][i] == 0]
print(f"\nbase solves 0/{N} samples on {len(hard)} instances ({len(set(T[i]['doc'] for i in hard))} specs); adapters solve >=1 of {N} on:", {nm: sum(1 for i in hard if J[nm]["per_task_c"][i] > 0) for nm in names if nm != "base"})
