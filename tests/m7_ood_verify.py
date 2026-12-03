import sys; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import code_ood as O, collections
T = O.final_set(); print("tasks:", len(T), "kinds:", len(set(t["kind"] for t in T)), "distinct prompts:", len(set(t["prompt"] for t in T)))
ok = collections.Counter(); bad = []
for t in T:
    r = O.reward(t, t["ref"] + "\n\nprint('junk after')\n"); ok[t["kind"]] += r
    if r != 1.0: bad.append((t["kind"], t["doc"][:70]))
print("reference solutions pass:", sum(ok.values()), "/", len(T)); print("failures:", bad[:6])
# a buggy body must fail on the fix tasks (tests are discriminating)
f = [t for t in T if t["kind"].startswith("fix_")]; wrong = sum(O.reward(t, t["prompt"].split("def " + t["entry"])[1].split("\n", 1)[1].split("\n\n")[0] + "\n") for t in f)
print("buggy original body passes on", int(wrong), "of", len(f), "fix tasks (should be ~0)")
import collections as c; print(dict(c.Counter(t["kind"] for t in T)))
