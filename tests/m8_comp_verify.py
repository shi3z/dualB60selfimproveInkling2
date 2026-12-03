import sys, collections; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import code_comp as K, code_ood as O
T = K.make_set(); print("tasks:", len(T), "specs:", len(set(t["doc"] for t in T)), dict(collections.Counter(t["kind"] for t in T)))
ok = sum(O.reward(t, t["ref"] + "\nprint('junk')\n") for t in T); print("reference solutions pass:", ok, "/", len(T))
