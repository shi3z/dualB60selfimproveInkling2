"""Out-of-template coding evaluation set, written independently of code_tasks.py: free-form specs with a doctest example, different function names/signatures,
standard-library use, and bug-fix tasks. Hidden tests come from random inputs; the visible doctest example is a different input. Not used for training."""
import random, re, json, math, datetime, statistics, collections
import sandbox as S
import code_tasks as C   # only cut_body

def _mk(entry, args, doc, oracle, gen, ref, style="spec", imports="", buggy=None, ntests=8, rng=None, tag=""):
    shown = gen(rng); cand = [gen(rng) for _ in range(200 if buggy is not None else 60)]
    if buggy is not None:   # fix tasks: the hidden tests must include inputs on which the buggy function differs from the oracle (checked by running my own buggy source)
        ns = {}; exec(f"{imports}def {entry}({args}):\n{buggy}\n", ns)
        def diff(a):
            try: return ns[entry](*a) != oracle(*a)
            except BaseException: return True
        hard = [a for a in cand if diff(a)]; easy = [a for a in cand if not diff(a)]
        if len(hard) < 3: return None      # the bug is (almost) unobservable for this parameter choice: drop the task
        sel = hard[:4] + easy[:ntests - 4]
        if len(sel) < ntests: sel += hard[4:4 + ntests - len(sel)]
    else: sel = cand[:ntests]
    tests = [[a, oracle(*a)] for a in sel]
    ex = f">>> {entry}({', '.join(repr(x) for x in shown)})\n    {oracle(*shown)!r}"
    if style == "spec":
        prompt = f"# Python 3\n{imports}def {entry}({args}):\n    \"\"\"{doc}\n\n    {ex}\n    \"\"\"\n"
    else:   # bug-fix: the buggy function is shown, the model writes the corrected one
        prompt = f"# Python 3\n{imports}# This function should: {doc}\n# It contains a bug.\ndef {entry}({args}):\n{buggy}\n\n# Corrected version of the same function:\ndef {entry}({args}):\n"
    return {"kind": tag, "prompt": prompt, "entry": entry, "tests": tests, "ref": ref, "doc": doc}

def _pal_gen(r):
    half = "".join(r.choice("abc1") for _ in range(r.randint(0, 4))); mid = r.choice(["", "", "a", "b"]); full = list(half + mid + half[::-1])
    full = [c.upper() if (c.isalpha() and r.random() < 0.3) else c for c in full]
    for _ in range(r.randint(0, 2)): full.insert(r.randint(0, len(full)), r.choice([" ", ",", " "]))
    if full and r.random() < 0.25: full[r.randrange(len(full))] = r.choice("abc")
    return "".join(full)

def make_set(seed=20261203, variants=60, kinds=None):
    rng = random.Random(seed); out = []
    words = ["red", "blue", "tea", "cat", "dog", "sun", "moon", "star", "rain", "wind", "it", "a", "to"]
    for v in range(variants):
        k, L, od = 1 + v % 5, 1 + (v // 5) % 3, (v // 15) % 2
        tie = ["alphabetically", "in reverse alphabetical order"][od]
        out.append(_mk("top_words", "text, k", f"Return the {k} most frequent words of text as a list (case-insensitive, words are runs of letters, words shorter than {L} letters are ignored; ties are broken {tie}).",
            lambda text, k=k, L=L, od=od: [w for w, _ in sorted(sorted(collections.Counter(w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= L).items(), key=lambda p: p[0], reverse=bool(od)), key=lambda p: -p[1])[:k]],
            lambda r: [" ".join(r.choice(words) + r.choice(["", ",", "."]) for _ in range(r.randint(0, 12))).capitalize(), k], 
            f"    import re\n    from collections import Counter\n    c = Counter(w for w in re.findall('[a-z]+', text.lower()) if len(w) >= {L})\n    return [w for w, _ in sorted(sorted(c.items(), key=lambda p: p[0], reverse={bool(od)}), key=lambda p: -p[1])][:{k}]\n", rng=rng, imports="import re\nfrom collections import Counter\n\n", tag="ood_topwords"))
        off = 1 + 2 * v
        out.append(_mk("weekday_after", "date_str", f"Return the English weekday name (e.g. 'Monday') of the date that is {off} days after the ISO date date_str (YYYY-MM-DD).",
            lambda d, off=off: (datetime.date.fromisoformat(d) + datetime.timedelta(days=off)).strftime("%A"),
            lambda r: [(datetime.date(2000, 1, 1) + datetime.timedelta(days=r.randint(0, 11000))).isoformat()],
            f"    import datetime\n    d = datetime.date.fromisoformat(date_str) + datetime.timedelta(days={off})\n    return ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'][d.weekday()]\n", rng=rng, imports="import datetime\n\n", tag="ood_weekday"))
        m, e0 = 1 + v % 6, [0, -1, 1, 99][(v // 6) % 4]
        out.append(_mk("scaled_gcd", "xs", f"Return the greatest common divisor of all numbers in xs, multiplied by {m}; return {e0} for an empty list.",
            lambda xs, m=m, e0=e0: (math.gcd(*xs) * m if xs else e0), lambda r: [[r.choice([6, 12, 18, 24, 30, 9, 15, 45, 8, 20]) * r.randint(1, 3) for _ in range(r.randint(0, 5))]],
            f"    from math import gcd\n    if not xs:\n        return {e0}\n    g = 0\n    for x in xs:\n        g = gcd(g, x)\n    return g * {m}\n", rng=rng, imports="import math\n\n", tag="ood_gcd"))
        br = ["()", "()[]", "()[]{}"][v % 3]; close = {")": "(", "]": "[", "}": "{"}; strict = (v // 3) % 2; emp = (v // 6) % 2
        def bal(s, br=br):
            st_ = []
            for ch in s:
                if ch in br[0::2]: st_.append(ch)
                elif ch in br[1::2]:
                    if not st_ or {")": "(", "]": "[", "}": "{"}[ch] != st_.pop(): return False
            return (not st_) and not (strict and any(c not in "()[]{}" for c in s)) and not (emp and s == "")
        out.append(_mk("is_balanced", "s", f"Return True if the brackets of the kinds {br!r} in s are balanced and correctly nested; {'any other character makes the answer False' if strict else 'all other characters are ignored'}{'; the empty string also gives False' if emp else ''}.",
            bal, lambda r: ["".join(r.choice(list(br) + ["x"]) for _ in range(r.randint(0, 10)))],
            f"    pairs = {{'(': ')', '[': ']', '{{': '}}'}}\n    opens = '{br[0::2]}'\n    if {bool(emp)} and s == '':\n        return False\n    stack = []\n    for ch in s:\n        if ch in opens:\n            stack.append(pairs[ch])\n        elif ch in '{br[1::2]}':\n            if not stack or stack.pop() != ch:\n                return False\n        elif {bool(strict)}:\n            return False\n    return not stack\n", rng=rng, tag="ood_balanced"))
        n, fnm = 2 + v % 5, ["sum", "max"][(v // 5) % 2]
        out.append(_mk("chunk_sums", "xs", f"Split xs into consecutive chunks of {n} elements (the last chunk may be shorter) and return the list of the {'sums' if fnm == 'sum' else 'maximums'} of the chunks.",
            lambda xs, n=n, fnm=fnm: [(sum if fnm == "sum" else max)(xs[i:i + n]) for i in range(0, len(xs), n)], lambda r: [[r.randint(-5, 9) for _ in range(r.randint(0, 12))]],
            f"    out = []\n    i = 0\n    while i < len(xs):\n        out.append({fnm}(xs[i:i+{n}]))\n        i += {n}\n    return out\n", rng=rng, tag="ood_chunks"))
        touch, rev, ml = v % 2 == 0, (v // 2) % 2, (v // 4) % 4
        def merge(iv, touch=touch):
            res = []
            for a, b in sorted(iv):
                if res and (a <= res[-1][1] if touch else a < res[-1][1]): res[-1][1] = max(res[-1][1], b)
                else: res.append([a, b])
            res = [x for x in res if x[1] - x[0] >= ml]
            return res[::-1] if rev else res
        out.append(_mk("merge_ranges", "ranges", f"Merge overlapping ranges given as [start, end] lists and return the merged ranges sorted by start{' in descending order' if rev else ''}{', dropping merged ranges whose length end-start is below ' + str(ml) if ml else ''}; ranges that only touch ({'are' if touch else 'are NOT'} merged when one starts exactly where the previous ends).",
            merge, lambda r: [[[a, a + r.randint(0, 4)] for a in (r.randint(0, 14) for _ in range(r.randint(0, 6)))]],
            f"    res = []\n    for a, b in sorted(ranges):\n        if res and a {'<=' if touch else '<'} res[-1][1]:\n            res[-1][1] = max(res[-1][1], b)\n        else:\n            res.append([a, b])\n    res = [x for x in res if x[1] - x[0] >= {ml}]\n    return res[::-1] if {bool(rev)} else res\n", rng=rng, tag="ood_merge"))
        T = 4 + v
        def flat(x, T=T):
            r_ = []
            for e in x:
                if isinstance(e, list): r_ += flat(e, T)
                elif e <= T: r_.append(e)
            return r_
        def gnest(r, d=0):
            return [(gnest(r, d + 1) if d < 2 and r.random() < 0.35 else r.randint(0, 12)) for _ in range(r.randint(0, 4))]
        out.append(_mk("flatten_small", "nested", f"Flatten an arbitrarily nested list of integers into one list (keeping the order) and drop every integer greater than {T}.",
            flat, lambda r: [gnest(r)], f"    out = []\n    for e in nested:\n        if isinstance(e, list):\n            out.extend(flatten_small(e))\n        elif e <= {T}:\n            out.append(e)\n    return out\n", rng=rng, tag="ood_flatten"))
        sh, back = 1 + v % 25, (v // 25) % 2
        sg = -1 if back else 1
        def cae(t, sh=sh, sg=sg): return "".join(chr((ord(c) - 97 + sg * sh) % 26 + 97) if c.islower() else chr((ord(c) - 65 + sg * sh) % 26 + 65) if c.isupper() else c for c in t)
        out.append(_mk("shift_text", "text", f"Caesar-shift every letter of text {'backward' if back else 'forward'} by {sh} positions in the alphabet (wrapping around, keeping upper/lower case); other characters stay unchanged.",
            cae, lambda r: ["".join(r.choice("abcxyzABCXYZ ,.") for _ in range(r.randint(0, 10)))],
            f"    out = ''\n    for c in text:\n        if c.isalpha():\n            base = 65 if c.isupper() else 97\n            out += chr((ord(c) - base + {sg * sh}) % 26 + base)\n        else:\n            out += c\n    return out\n", rng=rng, tag="ood_caesar"))
        g, op = 1 + v % 4, [">=", ">"][(v // 4) % 2]
        out.append(_mk("count_drops", "xs", f"Return the number of pairs of positions i < j in xs for which xs[i] - xs[j] {op} {g}.",
            lambda xs, g=g, op=op: sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs)) if (xs[i] - xs[j] >= g if op == ">=" else xs[i] - xs[j] > g)), lambda r: [[r.randint(0, 9) for _ in range(r.randint(0, 9))]],
            f"    n = 0\n    for i, a in enumerate(xs):\n        for b in xs[i+1:]:\n            if a - b {op} {g}:\n                n += 1\n    return n\n", rng=rng, tag="ood_drops"))
        w, dd = 2 + v % 3, 1 + (v // 3) % 3
        out.append(_mk("window_means", "xs", f"Return the list of the means of every window of {w} consecutive elements of xs, each rounded to {dd} decimals (empty list if xs is shorter than {w}).",
            lambda xs, w=w, dd=dd: [round(sum(xs[i:i + w]) / w, dd) for i in range(len(xs) - w + 1)], lambda r: [[r.randint(0, 20) for _ in range(r.randint(0, 9))]],
            f"    return [round(sum(xs[i:i+{w}]) / {w}, {dd}) for i in range(max(0, len(xs) - {w} + 1))]\n", rng=rng, tag="ood_means"))
        # bug-fix tasks
        a0 = v
        out.append(_mk("sum_between", "a, b", f"return the sum of all integers from a to b inclusive, plus {a0}",
            lambda a, b, a0=a0: sum(range(a, b + 1)) + a0, lambda r: [r.randint(-3, 6), r.randint(6, 14)], f"    return sum(range(a, b + 1)) + {a0}\n", style="fix",
            buggy=f"    return sum(range(a, b)) + {a0}", rng=rng, tag="fix_range"))
        d, ez = 1 + v % 3, [0.0, -1.0, 99.0][(v // 3) % 3]
        out.append(_mk("mean_or_zero", "xs", f"return the arithmetic mean of xs rounded to {d} decimals, or {ez} for an empty list",
            lambda xs, d=d, ez=ez: round(sum(xs) / len(xs), d) if xs else ez, lambda r: [[r.randint(0, 30) for _ in range(r.randint(0, 7))]],
            f"    if not xs:\n        return {ez}\n    return round(sum(xs) / len(xs), {d})\n", style="fix", buggy=f"    return round(sum(xs) / len(xs), {d})", rng=rng, tag="fix_mean"))
        kk, mv = 1 + v % 3, [-1, 0, -99][(v // 3) % 3]
        out.append(_mk("kth_distinct", "xs", f"return the {kk}-th largest distinct value of xs, or {mv} if there are fewer than {kk} distinct values",
            lambda xs, kk=kk, mv=mv: (sorted(set(xs), reverse=True)[kk - 1] if len(set(xs)) >= kk else mv), lambda r: [[r.randint(0, 8) for _ in range(r.randint(0, 9))]],
            f"    v = sorted(set(xs), reverse=True)\n    return v[{kk - 1}] if len(v) >= {kk} else {mv}\n", style="fix", buggy=f"    return sorted(xs, reverse=True)[{kk - 1}]", rng=rng, tag="fix_kth"))
        ps = v % 3
        spec = ["ignoring case and every character that is not a letter or digit", "ignoring spaces only (case matters)", "ignoring case only (spaces and punctuation matter)"][ps]
        norm = [lambda s: "".join(c.lower() for c in s if c.isalnum()), lambda s: s.replace(" ", ""), lambda s: s.lower()][ps]
        nsrc = ["''.join(c.lower() for c in s if c.isalnum())", "s.replace(' ', '')", "s.lower()"][ps]
        out.append(_mk("is_pal", "s", f"return True if s reads the same forwards and backwards, {spec}",
            lambda s, norm=norm: (lambda t: t == t[::-1])(norm(s)), lambda r: [_pal_gen(r)],
            f"    t = {nsrc}\n    return t == t[::-1]\n", style="fix", buggy="    return s == s[::-1]", rng=rng, tag="fix_pal"))
    seen, uniq = set(), []
    for t in out:
        if t is None: continue
        if kinds is not None and t["kind"] not in kinds: continue
        if t["prompt"] not in seen: seen.add(t["prompt"]); uniq.append(t)
    return uniq

def reward(task, completion):
    body = C.cut_body(completion)
    if not body.strip(): return 0.0
    ok, _ = S.check_function(task["prompt"] + body + "\n", task["entry"], task["tests"], timeout=4.0)
    return 1.0 if ok else 0.0


HEADROOM = ["ood_caesar", "ood_topwords", "ood_gcd", "ood_balanced", "ood_merge"]       # base greedy < 0.9 on the calibration split (seed 20261203)
CEILING = ["fix_range", "ood_chunks", "ood_drops", "ood_flatten", "ood_means", "ood_weekday"]  # base greedy 1.00 there: regression check only

def final_set(seed=20261204, n_ceiling_per_kind=5):
    """Final evaluation set (different seed from the calibration split): all distinct headroom tasks + a few ceiling-kind tasks for regression checking."""
    allt = make_set(seed=seed, variants=60); per = collections.Counter(); keep = []; spec_n = collections.Counter(); head = []
    for t in allt:      # at most 2 instances (different doctest example and hidden tests) of the same specification: replicates of one spec are not independent tasks
        if t["kind"] in HEADROOM and spec_n[t["doc"]] < 2: spec_n[t["doc"]] += 1; head.append(t)
    for t in allt:
        if t["kind"] in CEILING and per[t["kind"]] < n_ceiling_per_kind: per[t["kind"]] += 1; keep.append(t)
    for t in head + keep: t["group"] = "headroom" if t["kind"] in HEADROOM else "ceiling"
    return head + keep
