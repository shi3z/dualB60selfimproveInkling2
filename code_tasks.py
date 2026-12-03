"""Verifiable coding tasks with fresh random parameters each call. Reward = hidden tests pass inside sandbox.py (never exec in-process).
The prompt is a Python stub with a docstring; the model completes the function body. Completion is cut at the first non-indented, non-blank line."""
import random, re
import sandbox as S

def _tests(fn, rng, gen, n=8):
    cases = []
    for _ in range(n):
        a = gen(rng); cases.append([[a], fn(a)])
    return cases

NKINDS = 22
STR_KINDS = (4, 9, 15, 21); INT_KINDS = (20,)

def make_code_task(rng, kind=None):
    k = rng.randrange(NKINDS) if kind is None else kind
    ints = lambda r: [r.randint(-9, 20) for _ in range(r.randint(0, 9))]
    if k == 0:
        t, p = rng.randint(0, 6), rng.choice([2, 3]); doc = f"Return the sum of the {'squares' if p == 2 else 'cubes'} of the elements of xs that are greater than {t}."
        fn = lambda xs: sum(x ** p for x in xs if x > t); gen = ints
    elif k == 1:
        m = rng.randint(2, 6); doc = f"Return how many elements of xs are divisible by {m}."
        fn = lambda xs: sum(1 for x in xs if x % m == 0); gen = ints
    elif k == 2:
        m, r = rng.randint(2, 5), rng.randint(0, 1); c = rng.randint(2, 5); doc = f"Return the list of x*{c} for every x in xs with x % {m} == {r}, in order."
        fn = lambda xs: [x * c for x in xs if x % m == r]; gen = ints
    elif k == 3:
        a, b, c = rng.randint(2, 6), rng.randint(0, 9), rng.randint(5, 13); doc = f"Return the maximum of (x*{a} + {b}) % {c} over the elements of xs, or -1 if xs is empty."
        fn = lambda xs: max(((x * a + b) % c for x in xs), default=-1); gen = ints
    elif k == 4:
        cs = "".join(rng.sample("aeioulnrst", rng.randint(2, 4))); doc = f"Return how many characters of the string s are in the set '{cs}'."
        fn = lambda s: sum(1 for ch in s if ch in cs); gen = lambda r: "".join(r.choice("abcdeilnorstu ") for _ in range(r.randint(0, 14)))
    elif k == 5:
        t = rng.randint(2, 8); doc = f"Return the length of the longest run of consecutive elements of xs that are all greater than {t}."
        def fn(xs):
            best = cur = 0
            for x in xs: cur = cur + 1 if x > t else 0; best = max(best, cur)
            return best
        gen = lambda r: [r.randint(0, 12) for _ in range(r.randint(0, 12))]
    elif k == 7:
        t, u = rng.randint(0, 6), rng.randint(5, 12); doc = f"Return the sum of the elements of xs at even indices that are greater than {t}, minus the sum of the elements at odd indices that are less than {u}."
        fn = lambda xs: sum(x for i, x in enumerate(xs) if i % 2 == 0 and x > t) - sum(x for i, x in enumerate(xs) if i % 2 == 1 and x < u); gen = ints
    elif k == 8:
        t = rng.randint(6, 16); doc = f"Return the number of pairs of positions i < j in xs with xs[i] + xs[j] == {t}."
        fn = lambda xs: sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[i] + xs[j] == t); gen = lambda r: [r.randint(0, 12) for _ in range(r.randint(0, 10))]
    elif k == 9:
        doc = "Return the string s with every vowel (a, e, i, o, u) removed, the remaining characters converted to upper case, and the result reversed."
        fn = lambda s: "".join(ch for ch in s if ch not in "aeiou").upper()[::-1]; gen = lambda r: "".join(r.choice("abcdeilnorstu ") for _ in range(r.randint(0, 14)))
    elif k == 10:
        doc = "Return the second largest distinct value in xs, or -1 if xs has fewer than two distinct values."
        fn = lambda xs: (sorted(set(xs))[-2] if len(set(xs)) >= 2 else -1); gen = ints
    elif k == 11:
        t = rng.randint(3, 12); doc = f"Return how many contiguous non-empty sublists of xs have a sum equal to {t}."
        fn = lambda xs: sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs) + 1) if sum(xs[i:j]) == t); gen = lambda r: [r.randint(0, 6) for _ in range(r.randint(0, 9))]
    elif k == 12:
        m = rng.randint(2, 5); doc = f"Return the list of prefix sums of xs (the running totals), keeping only those divisible by {m}."
        def fn(xs):
            out, run = [], 0
            for x in xs:
                run += x
                if run % m == 0: out.append(run)
            return out
        gen = ints
    elif k == 13:
        doc = "Return how many elements of xs are strictly greater than every element before them (the first element counts)."
        def fn(xs):
            best, n = None, 0
            for x in xs:
                if best is None or x > best: n += 1; best = x
            return n
        gen = ints; params = {}
    elif k == 14:
        doc = "Return the list of the elements that occur exactly once in xs, in their original order."
        fn = lambda xs: [x for x in xs if xs.count(x) == 1]; gen = lambda r: [r.randint(0, 6) for _ in range(r.randint(0, 10))]; params = {}
    elif k == 15:
        doc = "Return the run-length encoding of s: every maximal run of one character becomes that character followed by the length of the run (for example 'aaab' becomes 'a3b1')."
        def fn(s):
            out, i = "", 0
            while i < len(s):
                j = i
                while j < len(s) and s[j] == s[i]: j += 1
                out += s[i] + str(j - i); i = j
            return out
        gen = lambda r: "".join(r.choice("aabbc") for _ in range(r.randint(0, 12))); params = {}
    elif k == 16:
        t = rng.randint(8, 30); doc = f"Return the number of pairs of positions i < j in xs with xs[i] * xs[j] > {t}."
        fn = lambda xs: sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[i] * xs[j] > t); gen = lambda r: [r.randint(-5, 9) for _ in range(r.randint(0, 9))]; params = {"t": t}
    elif k == 17:
        K = rng.randint(2, 4); doc = f"Return the largest sum of a contiguous sublist of xs with at most {K} elements (the empty sublist, with sum 0, is allowed)."
        fn = lambda xs: max([0] + [sum(xs[i:j]) for i in range(len(xs)) for j in range(i + 1, min(len(xs), i + K) + 1)]); gen = lambda r: [r.randint(-6, 8) for _ in range(r.randint(0, 10))]; params = {"K": K}
    elif k == 18:
        R, t = rng.randint(1, 4), rng.randint(0, 6); doc = f"Return xs rotated left by {R} positions (the element at index {R} becomes first; if xs is shorter than that, rotate by {R} modulo its length), keeping only the elements that are greater than {t}."
        def fn(xs):
            if not xs: return []
            r = R % len(xs); return [x for x in xs[r:] + xs[:r] if x > t]
        gen = lambda r: [r.randint(0, 9) for _ in range(r.randint(0, 9))]; params = {"R": R, "t": t}
    elif k == 19:
        doc = "Return the smallest index i such that xs[i] equals the sum of xs[:i] (so i = 0 qualifies when xs[0] == 0), or -1 if there is no such index."
        def fn(xs):
            run = 0
            for i, x in enumerate(xs):
                if x == run: return i
                run += x
            return -1
        gen = lambda r: [r.choice([0, 1, 1, 2, 3, 4, 7]) for _ in range(r.randint(0, 8))]; params = {}
    elif k == 20:
        A, B = rng.randint(3, 6), rng.randint(8, 13); doc = f"Return the minimum number of coins needed to make the amount n using coins of value 1, {A} and {B} (unlimited supply of each); n >= 0."
        def fn(n):
            best = [0] + [10 ** 9] * n
            for v in range(1, n + 1): best[v] = min(best[v - c] + 1 for c in (1, A, B) if c <= v)
            return best[n]
        gen = lambda r: r.randint(0, 40); params = {"A": A, "B": B}
    elif k == 21:
        doc = "Return how many substrings of s of length 3 contain exactly two distinct letters."
        fn = lambda s: sum(1 for i in range(len(s) - 2) if len(set(s[i:i + 3])) == 2); gen = lambda r: "".join(r.choice("abc") for _ in range(r.randint(0, 12))); params = {}
    else:
        m = rng.randint(3, 9); doc = f"Return the sum of the digits of every element of xs (all non-negative), plus {m}."
        fn = lambda xs: sum(int(d) for x in xs for d in str(x)) + m; gen = lambda r: [r.randint(0, 999) for _ in range(r.randint(0, 6))]
    arg = "s" if k in STR_KINDS else ("n" if k in INT_KINDS else "xs")
    prompt = f"# Python 3\ndef f({arg}):\n    \"\"\"{doc}\"\"\"\n"
    return {"kind": f"code{k}", "prompt": prompt, "entry": "f", "tests": _tests(fn, rng, gen), "arg": arg, "doc": doc, "ref_fn": fn, "params": (params if k >= 13 and k <= 21 else {})}

def cut_body(text):
    """keep the completion up to (not including) the first non-blank line that is not indented"""
    out = []
    for line in text.split("\n"):
        if line.strip() and not line[0].isspace(): break
        out.append(line)
    return "\n".join(out)

def reward_code(task, completion):
    body = cut_body(completion)
    if not body.strip(): return 0.0, "empty"
    ok, r = S.check_function(task["prompt"] + body + "\n", task["entry"], task["tests"], timeout=4.0)
    return (1.0 if ok else 0.0), ("pass" if ok else ("timeout" if r["timeout"] else (r["err"].strip().splitlines()[-1][:80] if r["err"].strip() else r["out"].strip()[-40:])))
