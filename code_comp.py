"""Tier E: compositions of two known operations ('first X, then Y') as unseen problems. Independent of code_tasks.py/code_ood.py generators except the _mk helper. Hidden tests from random inputs."""
import random, collections, math
import code_ood as O

def make_set(seed=20261205, variants=14):
    rng = random.Random(seed); out = []; ints = lambda r: [r.randint(0, 9) for _ in range(r.randint(0, 9))]
    for v in range(variants):
        m = 2 + v % 4; t = 3 + v % 5; K = 2 + v % 3; R = 1 + v % 4; a, c = 2 + v % 3, 5 + v % 6; k = 1 + v % 5
        out.append(O._mk("encode_no_vowels", "s", "Remove every vowel (a, e, i, o, u) from s, then return the run-length encoding of the result: each maximal run of one character becomes the character followed by the run length (for example 'aaab' becomes 'a3b1').",
            lambda s: (lambda t_: "".join(ch + str(len(list(g))) for ch, g in __import__("itertools").groupby(t_)))("".join(ch for ch in s if ch not in "aeiou")), lambda r: ["".join(r.choice("aabbccde") for _ in range(r.randint(0, 12)))],
            "    import itertools\n    t = ''.join(ch for ch in s if ch not in 'aeiou')\n    return ''.join(ch + str(len(list(g))) for ch, g in itertools.groupby(t))\n", rng=rng, tag="comp_rle_vowels"))
        out.append(O._mk("digit_sum_multiples", "xs", f"Return the sum of the decimal digits of all elements of xs that are divisible by {m}.",
            lambda xs, m=m: sum(int(d) for x in xs if x % m == 0 for d in str(x)), lambda r: [[r.randint(0, 400) for _ in range(r.randint(0, 7))]],
            f"    total = 0\n    for x in xs:\n        if x % {m} == 0:\n            total += sum(map(int, str(x)))\n    return total\n", rng=rng, tag="comp_digits_div"))
        def prefpairs(xs, t=t):
            ps = []; run = 0
            for x in xs: run += x; ps.append(run)
            return sum(1 for i in range(len(ps)) for j in range(i + 1, len(ps)) if ps[i] + ps[j] > t * 5)
        out.append(O._mk("prefix_pair_count", "xs", f"Form the list of prefix sums of xs (running totals), then return how many pairs of positions i < j in that list have a sum greater than {t * 5}.",
            prefpairs, lambda r: [ints(r)], f"    ps = []\n    run = 0\n    for x in xs:\n        run += x\n        ps.append(run)\n    n = 0\n    for i in range(len(ps)):\n        for j in range(i + 1, len(ps)):\n            if ps[i] + ps[j] > {t * 5}:\n                n += 1\n    return n\n", rng=rng, tag="comp_prefix_pairs"))
        def dedupe_run(xs, t=t):
            seen, ys = set(), []
            for x in xs:
                if x not in seen: seen.add(x); ys.append(x)
            best = cur = 0
            for y in ys: cur = cur + 1 if y > t else 0; best = max(best, cur)
            return best
        out.append(O._mk("run_after_dedupe", "xs", f"Remove repeated values from xs, keeping only the first occurrence of each, then return the length of the longest run of consecutive elements greater than {t} in the result.",
            dedupe_run, lambda r: [[r.randint(0, 12) for _ in range(r.randint(0, 12))]],
            f"    ys = list(dict.fromkeys(xs))\n    best = cur = 0\n    for y in ys:\n        cur = cur + 1 if y > {t} else 0\n        best = max(best, cur)\n    return best\n", rng=rng, tag="comp_dedupe_run"))
        def mapwin(xs, a=a, c=c, K=K):
            ys = [(x * a) % c for x in xs]; return max([0] + [sum(ys[i:j]) for i in range(len(ys)) for j in range(i + 1, min(len(ys), i + K) + 1)])
        out.append(O._mk("mapped_best_window", "xs", f"Replace every element x of xs by (x * {a}) % {c}, then return the largest sum of a contiguous sublist with at most {K} elements of the new list (0 for an empty list).",
            mapwin, lambda r: [ints(r)], f"    ys = [(x * {a}) % {c} for x in xs]\n    best = 0\n    for i in range(len(ys)):\n        for j in range(i + 1, min(len(ys), i + {K}) + 1):\n            best = max(best, sum(ys[i:j]))\n    return best\n", rng=rng, tag="comp_map_window"))
        def rot_unique(xs, R=R):
            if not xs: return []
            r_ = R % len(xs); ys = xs[r_:] + xs[:r_]; return [y for y in ys if ys.count(y) == 1]
        out.append(O._mk("rotated_uniques", "xs", f"Rotate xs left by {R} positions (by {R} modulo its length), then return the list of the elements that occur exactly once in the rotated list, in order.",
            rot_unique, lambda r: [[r.randint(0, 6) for _ in range(r.randint(0, 9))]], f"    if not xs:\n        return []\n    r = {R} % len(xs)\n    ys = xs[r:] + xs[:r]\n    return [y for y in ys if ys.count(y) == 1]\n", rng=rng, tag="comp_rot_unique"))
        def caesar_vowels(s, k=k):
            sh = "".join(chr((ord(ch) - 97 + k) % 26 + 97) if ch.islower() else ch for ch in s); return sum(1 for ch in sh if ch in "aeiou")
        out.append(O._mk("vowels_after_shift", "s", f"Shift every lowercase letter of s forward by {k} positions in the alphabet (wrapping z to a; other characters unchanged), then return how many vowels (a, e, i, o, u) the shifted string contains.",
            caesar_vowels, lambda r: ["".join(r.choice("abcxyz ep") for _ in range(r.randint(0, 10)))], f"    n = 0\n    for ch in s:\n        if ch.islower():\n            ch = chr((ord(ch) - 97 + {k}) % 26 + 97)\n        if ch in 'aeiou':\n            n += 1\n    return n\n", rng=rng, tag="comp_shift_vowels"))
        def second_prefmax(xs):
            best, pm = None, []
            for x in xs:
                if best is None or x > best: best = x; pm.append(x)
            d = sorted(set(pm), reverse=True); return d[1] if len(d) >= 2 else -1
        out.append(O._mk("second_prefix_max", "xs", f"Take the elements of xs that are strictly greater than everything before them (the prefix maxima), then return the second largest of those, or -1 if there are fewer than two.",
            second_prefmax, lambda r: [ints(r)], "    best = None\n    pm = []\n    for x in xs:\n        if best is None or x > best:\n            best = x\n            pm.append(x)\n    pm.sort(reverse=True)\n    return pm[1] if len(pm) >= 2 else -1\n", rng=rng, tag="comp_second_prefmax"))
        out.append(O._mk("two_letter_windows", "s", f"Delete every digit from s, then return how many substrings of length 3 of the result contain exactly two distinct characters.",
            lambda s: (lambda t_: sum(1 for i in range(len(t_) - 2) if len(set(t_[i:i + 3])) == 2))("".join(ch for ch in s if not ch.isdigit())), lambda r: ["".join(r.choice("abc12") for _ in range(r.randint(0, 12)))],
            "    t = ''.join(ch for ch in s if not ch.isdigit())\n    n = 0\n    for i in range(len(t) - 2):\n        if len(set(t[i:i+3])) == 2:\n            n += 1\n    return n\n", rng=rng, tag="comp_digits_windows"))
    seen, uniq = set(), []
    for t_ in out:
        if t_ is not None and t_["prompt"] not in seen: seen.add(t_["prompt"]); uniq.append(t_)
    for t_ in uniq: t_["group"] = "composition"
    return uniq
