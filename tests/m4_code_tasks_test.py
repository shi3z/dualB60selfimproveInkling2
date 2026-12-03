import sys, random, time; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import code_tasks as C
rng = random.Random(0)
# reference-body table: every kind must be solvable (written independently from the generator's lambdas)
bodies = {
 "code0": None, "code1": None, "code2": None, "code3": None, "code4": None, "code5": None, "code6": None}
import re
def body_for(t):
    d = t["doc"]
    if t["kind"] == "code0":
        m = re.search(r"sum of the (squares|cubes) .* greater than (\d+)", d); p = 2 if m[1] == "squares" else 3
        return f"    return sum(x**{p} for x in xs if x > {m[2]})\n"
    if t["kind"] == "code1": return f"    return sum(1 for x in xs if x % {re.search(r'divisible by (\d+)', d)[1]} == 0)\n"
    if t["kind"] == "code2":
        m = re.search(r"x\*(\d+) for every x in xs with x % (\d+) == (\d+)", d); return f"    return [x*{m[1]} for x in xs if x % {m[2]} == {m[3]}]\n"
    if t["kind"] == "code3":
        m = re.search(r"\(x\*(\d+) \+ (\d+)\) % (\d+)", d); return f"    return max(((x*{m[1]}+{m[2]})%{m[3]} for x in xs), default=-1)\n"
    if t["kind"] == "code4": return f"    return sum(1 for ch in s if ch in '{re.search(r"set '(\w+)'", d)[1]}')\n"
    if t["kind"] == "code5":
        return f"    best=cur=0\n    for x in xs:\n        cur = cur+1 if x > {re.search(r'greater than (\d+)', d)[1]} else 0\n        best=max(best,cur)\n    return best\n"
    if t["kind"] == "code6": return f"    return sum(int(c) for x in xs for c in str(x)) + {re.search(r'plus (\d+)', d)[1]}\n"
    if t["kind"] == "code7":
        m = re.search(r'greater than (\d+), minus .* less than (\d+)', d); return f"    a = sum(xs[i] for i in range(0, len(xs), 2) if xs[i] > {m[1]})\n    b = sum(xs[i] for i in range(1, len(xs), 2) if xs[i] < {m[2]})\n    return a - b\n"
    if t["kind"] == "code8": return f"    n = 0\n    for i in range(len(xs)):\n        for j in range(i+1, len(xs)):\n            if xs[i] + xs[j] == {re.search(r'== (\d+)', d)[1]}: n += 1\n    return n\n"
    if t["kind"] == "code9": return "    r = [c.upper() for c in s if c not in 'aeiou']\n    return ''.join(reversed(r))\n"
    if t["kind"] == "code10": return "    v = sorted(set(xs), reverse=True)\n    return v[1] if len(v) > 1 else -1\n"
    if t["kind"] == "code11": return f"    c = 0\n    for i in range(len(xs)):\n        s_ = 0\n        for j in range(i, len(xs)):\n            s_ += xs[j]\n            if s_ == {re.search(r'equal to (\d+)', d)[1]}: c += 1\n    return c\n"
    m = re.search(r'divisible by (\d+)', d); return f"    out = []\n    tot = 0\n    for x in xs:\n        tot += x\n        if tot % {m[1]} == 0: out.append(tot)\n    return out\n"
ok = {}; t0 = time.time()
for i in range(260):
    t = C.make_code_task(rng); r, info = C.reward_code(t, body_for(t) + "\n\nprint('trailing junk not indented')\n")
    ok.setdefault(t["kind"], []).append(r)
print("reference solutions (with trailing non-indented junk that must be cut):", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(ok.items())}, f"{time.time()-t0:.1f}s for 260 sandbox runs")
t = C.make_code_task(rng)
for name, comp in (("empty", ""), ("wrong constant", "    return 12345\n"), ("syntax error", "    return (\n"), ("infinite loop", "    while True: pass\n"), ("os access", "    import os\n    os.system('echo hi > /tmp/x'); return 0\n")):
    print(f"{name:15s} -> reward {C.reward_code(t, comp)}")
