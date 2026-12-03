import sys, random, collections; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import code_tasks as C
def body(t):
    k, p = int(t["kind"][4:]), t["params"]
    return {
13: "    m = float('-inf')\n    c = 0\n    for x in xs:\n        if x > m:\n            c += 1\n            m = x\n    return c\n",
14: "    from collections import Counter\n    c = Counter(xs)\n    return [x for x in xs if c[x] == 1]\n",
15: "    import itertools\n    return ''.join(k + str(len(list(g))) for k, g in itertools.groupby(s))\n",
16: f"    n = 0\n    for i in range(len(xs)):\n        for j in range(i + 1, len(xs)):\n            if xs[i] * xs[j] > {p.get('t')}:\n                n += 1\n    return n\n",
17: f"    best = 0\n    for i in range(len(xs)):\n        tot = 0\n        for j in range(i, min(i + {p.get('K')}, len(xs))):\n            tot += xs[j]\n            best = max(best, tot)\n    return best\n",
18: f"    if not xs:\n        return []\n    r = {p.get('R')} % len(xs)\n    ys = xs[r:] + xs[:r]\n    return [y for y in ys if y > {p.get('t')}]\n",
19: "    for i in range(len(xs)):\n        if xs[i] == sum(xs[:i]):\n            return i\n    return -1\n",
20: f"    from functools import lru_cache\n    @lru_cache(None)\n    def g(v):\n        if v == 0:\n            return 0\n        return 1 + min(g(v - c) for c in (1, {p.get('A')}, {p.get('B')}) if c <= v)\n    return g(n)\n",
21: "    n = 0\n    for i in range(len(s) - 2):\n        w = s[i:i + 3]\n        if len({w[0], w[1], w[2]}) == 2:\n            n += 1\n    return n\n"}[k]
rng = random.Random(21); res = collections.defaultdict(list); bad = []
for k in range(13, 22):
    for _ in range(25):
        t = C.make_code_task(rng, kind=k); r, info = C.reward_code(t, body(t) + "\nprint('junk')\n"); res[k].append(r)
        if r != 1.0: bad.append((k, info, t["doc"][:60]))
print({k: f"{sum(v):.0f}/{len(v)}" for k, v in res.items()}); print("failures:", bad[:4])
print("sample prompt:\n" + C.make_code_task(random.Random(1), kind=20)["prompt"])
