"""GRPO reference path: the Trainer samples, scores and updates (no external engine). Verifiable multiplication tasks.
behavior_logp = log-prob at sampling time; old_trainer_logp = recomputed with the same weights on the full sequences (routing replayed
into the training pass); the two are kept in separate variables and their ratio (importance weight) is logged."""
import sys, os, time, json, math, random, argparse, zlib
import numpy as np, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from transformers import AutoTokenizer
from trainer import load_train, set_deterministic
import grpo_lib as G

ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="xpu:0"); ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--updates", type=int, default=100)
ap.add_argument("--prompts", type=int, default=8); ap.add_argument("--group", type=int, default=8); ap.add_argument("--maxnew", type=int, default=10)
ap.add_argument("--beta", type=float, default=0.02); ap.add_argument("--eval_every", type=int, default=20); ap.add_argument("--n_eval", type=int, default=128)
ap.add_argument("--task", default="arith", choices=["arith", "code"]); ap.add_argument("--train_kinds", default="5,7,8,11,12"); ap.add_argument("--eval_kinds", default="6,9,10")
ap.add_argument("--tokcap", type=int, default=0, help="max total tokens (prompt+completion) per forward/backward micro-batch; 0 = whole batch at once"); ap.add_argument("--n_eval_code", type=int, default=24); ap.add_argument("--eval_group", type=int, default=4)
ap.add_argument("--min_mixed", type=int, default=0, help="dynamic sampling: keep sampling extra prompt batches (same policy) until at least this many groups have mixed rewards"); ap.add_argument("--max_rounds", type=int, default=3, help="max sampling rounds per update (each round = --prompts new problems)")
ap.add_argument("--zero_adv_stop", type=float, default=0.0, help="early stop if the fraction of zero-advantage groups exceeds this for --zero_adv_streak consecutive updates (0 = off)"); ap.add_argument("--zero_adv_streak", type=int, default=5)
ap.add_argument("--tis", type=float, default=0.0, help="truncated importance sampling cap on behavior->old weights (0 = off)")
ap.add_argument("--kind", default="mul4x2"); ap.add_argument("--transfer", default="mul3x2"); ap.add_argument("--name", default="run")
ap.add_argument("--nll_stop", type=float, default=0.4); ap.add_argument("--acc_drop_stop", type=float, default=0.10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rollout", default="trainer", choices=["trainer", "xeinkling"]); ap.add_argument("--replay", type=int, default=1, help="xeinkling rollout: replay its expert ids in the trainer")
ap.add_argument("--xi_gpu", type=int, default=0)
a = ap.parse_args()
dev = a.dev; OUT = f"/data/autoinkling/grpo_{a.name}"; os.makedirs(OUT, exist_ok=True)
torch.set_default_device(dev); torch.xpu.set_device(dev); torch.xpu.set_per_process_memory_fraction(0.95, int(dev[-1]))
set_deterministic(True)
tok = AutoTokenizer.from_pretrained("/data/inkling/model"); NL = 198
import code_tasks as C
STOP = [NL] if a.task == "arith" else [i for i in range(len(tok)) if "\n\n" in tok.decode([i])]   # code: tokens containing a blank line end the function body
if a.task == "code": assert a.rollout == "xeinkling", "coding task needs the XeInkling rollout (stop tokens, 128-token completions)"
TRAIN_KINDS = [int(x) for x in a.train_kinds.split(",")]; EVAL_KINDS = [int(x) for x in a.eval_kinds.split(",")]
cfg, m = load_train("/data/inkling/model", dev, seed=a.seed); m.w.load_resident(log=False)
log = open(f"{OUT}/log.jsonl", "a")
def emit(d): log.write(json.dumps(d) + "\n"); log.flush(); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}), flush=True)

general = ["The mitochondria is the organelle that produces most of the chemical energy needed to power the cell.",
           "In 1969 two astronauts walked on the surface of the Moon while a third remained in orbit above them.",
           "A binary search repeatedly halves the interval in which the target value may lie, so it needs logarithmic time.",
           "The river flows south through three countries before emptying into the sea near a large delta.",
           "She opened the old wooden door and found a small room filled with books, maps and dusty instruments.",
           "Photosynthesis converts light energy, water and carbon dioxide into glucose and oxygen inside the chloroplast."]
GI = [torch.tensor(tok(s)["input_ids"], device=dev) for s in general]

SRV = None; ADAPTER = f"{OUT}/cur.xlra"; XI_SEED = [a.seed * 1000 + 1]
if a.rollout == "xeinkling":
    SRV = G.RolloutServer(f"{OUT}/srv", gpu=a.xi_gpu)
    import atexit; atexit.register(SRV.close)      # also on an uncaught exception (e.g. OOM): never leave the rollout server holding GPU 0

def sample_xi(prompts, group, greedy=False, want_routes=True, seed=None):
    """XeInkling rollout: adapter hot-swapped from ADAPTER; returns the same sample dicts (+ expert ids)."""
    XI_SEED[0] += 1; sd = XI_SEED[0] if seed is None else seed
    res, info = SRV.run(prompts, group=1 if greedy else group, adapter=ADAPTER, maxnew=a.maxnew, temp=0.0 if greedy else 1.0, seed=sd, stop=STOP,
                        routes=(not greedy) and bool(a.replay) and want_routes)
    out = [dict(p=r["pidx"], ids=torch.tensor(r["ids"].astype(np.int64), device=dev), plen=r["plen"], lp=r["lp"].tolist(), ent=r["ent"].tolist(), route=r["route"]) for r in res]
    sample_xi.last_info = info
    return out

def sample(prompts, group, greedy=False, gen=None):
    if a.rollout == "xeinkling": return sample_xi(prompts, group, greedy)
    """prompts: list of id lists. Returns per sample dict(ids, plen, tokens, behavior_logp, ent). Step-wise full forward (no KV cache)."""
    S = [dict(p=i // group if not greedy else i, ids=torch.tensor(prompts[i // group if not greedy else i], device=dev), plen=len(prompts[i // group if not greedy else i]),
              lp=[], ent=[], done=False) for i in range(len(prompts) * (1 if greedy else group))]
    for step in range(a.maxnew):
        act = [s for s in S if not s["done"]]
        if not act: break
        lg, _ = m.loss_backward_batch([(torch.cat([s["ids"], s["ids"][:1]]), 0, None) for s in act], backward=False, last_only="logits")
        lsm = torch.log_softmax(lg.float(), -1)
        pick = lsm.argmax(-1) if greedy else torch.multinomial(lsm.exp(), 1, generator=gen)[:, 0]
        lp = lsm.gather(1, pick[:, None])[:, 0]; ent = -(lsm.exp() * lsm).sum(-1)
        for s, t, l, e in zip(act, pick.tolist(), lp.tolist(), ent.tolist()):
            s["ids"] = torch.cat([s["ids"], torch.tensor([t], device=dev)]); s["lp"].append(l); s["ent"].append(e)
            if t == NL: s["done"] = True
    return S
def text_of(s): return tok.decode(s["ids"][s["plen"]:].tolist())

def truncate(s):
    """code task: drop the tokens after the end of the function body (first non-indented non-blank line). Causal model: the logp of the kept tokens does not depend on the dropped ones,
    so the dropped tokens contribute exactly zero loss/gradient (and are not sampled-from-a-policy-we-train on)."""
    comp = s["ids"][s["plen"]:].tolist(); c = len(C.cut_body(tok.decode(comp))); k = len(comp)
    while k > 1 and len(tok.decode(comp[:k])) > c: k -= 1
    if k == len(comp): return s
    s = dict(s); s["ids"] = s["ids"][:s["plen"] + k]; s["lp"] = s["lp"][:k]; s["ent"] = s["ent"][:k]
    if s.get("route") is not None: s["route"] = s["route"][:, :s["plen"] + k - 1]
    return s
def rew(task, text): return G.reward(text, task["answer"]) if a.task == "arith" else C.reward_code(task, text)[0]
def new_tasks(n, rng): return [G.make_task(a.kind, rng) for _ in range(n)] if a.task == "arith" else [C.make_code_task(rng, kind=rng.choice(TRAIN_KINDS)) for _ in range(n)]

def evaluate_code(out):
    """sampled pass@1 (T=1, eval_group samples per task; greedy is saturated at 100%): 'heldout' = kinds never trained, 'transfer' = fresh problems of the trained kinds"""
    for name, kinds in (("heldout", EVAL_KINDS), ("transfer", TRAIN_KINDS)):
        rng = random.Random(4242 + len(name)); tasks = [C.make_code_task(rng, kind=kinds[i % len(kinds)]) for i in range(a.n_eval_code)]
        S = [truncate(s) for s in sample_xi([tok(t["prompt"])["input_ids"] for t in tasks], a.eval_group, want_routes=False, seed=991)]
        rr = [rew(tasks[s["p"]], text_of(s)) for s in S]
        out[f"acc_{name}"] = float(np.mean(rr)); out[f"len_{name}"] = float(np.mean([len(s["lp"]) for s in S])); out[f"ex_{name}"] = text_of(S[0])[:120]; out[f"n_{name}"] = len(rr)

def evaluate(tag, step):
    out = {"step": step, "eval": tag}
    if a.task == "code": evaluate_code(out)
    for name, kind in ((("heldout", a.kind), ("transfer", a.transfer)) if a.task == "arith" else ()):
        rng = random.Random(777 + zlib.crc32(kind.encode()) % 1000); tasks = [G.make_task(kind, rng) for _ in range(a.n_eval)]
        S = sample([tok(t["prompt"])["input_ids"] for t in tasks], 1, greedy=True)
        acc = np.mean([G.reward(text_of(s), tasks[s["p"]]["answer"]) for s in S]); out[f"acc_{name}"] = float(acc)
        out[f"len_{name}"] = float(np.mean([len(s["lp"]) for s in S])); out[f"ex_{name}"] = text_of(S[0])
    nll = []
    for g in GI:
        _, lp = m.loss_backward_batch([(g, 3, torch.ones(g.shape[0] - 3, device=dev))], backward=False); nll.append(-lp[0].mean().item())
    out["general_nll"] = float(np.mean(nll)); return out

def lora_scale(scale_mult):
    if scale_mult == 1.0: m.w.lora = m.w.lora_orig
    else: m.w.lora = {k: (A, B, s * scale_mult) for k, (A, B, s) in m.w.lora_orig.items()}
m.w.lora_orig = dict(m.w.lora)
opt = torch.optim.AdamW(m.lora_params, lr=a.lr, weight_decay=0.0)
init = [p.data.clone() for p in m.lora_params]; step0 = 0; best = None; base_eval = None
CK = f"{OUT}/ckpt.pt"
if os.path.exists(CK):
    ck = torch.load(CK, map_location=dev)
    for p, v in zip(m.lora_params, ck["params"]): p.data.copy_(v)
    opt.load_state_dict(ck["opt"]); step0 = ck["step"]; base_eval = ck["base_eval"]; best = ck["best"]; print("resumed at", step0, flush=True)
else:
    if SRV: G.write_adapter(m.w.lora_orig, ADAPTER)
    base_eval = evaluate("base", 0); emit(base_eval); best = dict(step=0, acc=base_eval["acc_heldout"], params=[p.data.clone() for p in m.lora_params])
gen = torch.Generator(device=dev); gen.manual_seed(1234 + a.seed + step0)
rngp = random.Random(a.seed * 100003 + step0)
t_start = time.time(); bad_streak = 0
def eval_point(step1):
    """periodic evaluation + guard + checkpoint; also runs when the update was skipped (no mixed-reward group). True = stop"""
    global best, bad_streak
    ev = evaluate("periodic", step1); emit(ev)
    if ev["acc_heldout"] >= best["acc"]: best = dict(step=step1, acc=ev["acc_heldout"], params=[p.data.clone() for p in m.lora_params])
    cond = ev["general_nll"] > base_eval["general_nll"] + a.nll_stop or ev["acc_heldout"] < best["acc"] - a.acc_drop_stop
    severe = ev["general_nll"] > base_eval["general_nll"] + 1.0
    bad_streak = bad_streak + 1 if cond else 0                # evaluation is noisy (n_eval problems): require 2 consecutive hits (severe NLL damage stops at once)
    bad = severe or bad_streak >= 2
    emit(dict(step=step1, guard=dict(cond=bool(cond), streak=bad_streak, severe=bool(severe), best_acc=best["acc"], best_step=best["step"])))
    torch.save(dict(params=[p.data.clone() for p in m.lora_params], opt=opt.state_dict(), step=step1, base_eval=base_eval, best=best), CK)
    G.write_adapter(m.w.lora_orig, f"{OUT}/adapter_{step1}.xlra")
    if bad:
        for p, v in zip(m.lora_params, best["params"]): p.data.copy_(v)
        emit(dict(step=step1, stop="degradation detected: rolled back to step %d adapter" % best["step"])); G.write_adapter(m.w.lora_orig, f"{OUT}/adapter_rollback.xlra"); return True
    return False

zstreak = 0
for step in range(step0, a.updates):
    if a.zero_adv_stop > 0 and zstreak >= a.zero_adv_streak:
        emit(dict(step=step, stop="zero-advantage fraction > %.2f for %d consecutive updates: early stop" % (a.zero_adv_stop, zstreak))); eval_point(step); break
    t0 = time.time()
    if SRV: G.write_adapter(m.w.lora_orig, ADAPTER)                      # hot-swap target: the adapter of the current policy
    tasks, S, Rrows = [], [], []
    for rnd in range(max(1, a.max_rounds)):         # dynamic sampling: extra batches from the SAME policy until enough mixed-reward groups (on-policy preserved)
        newt = new_tasks(a.prompts, rngp); off = len(tasks); tasks += newt
        Sn = sample([tok(t["prompt"])["input_ids"] for t in newt], a.group, gen=gen)
        if a.task == "code": Sn = [truncate(x) for x in Sn]
        for x in Sn: x["p"] += off
        S += Sn; Rrows.append(np.array([rew(tasks[x["p"]], text_of(x)) for x in Sn]).reshape(len(newt), a.group))
        R = np.concatenate(Rrows)
        if int((R.std(1) > 0).sum()) >= a.min_mixed: break
    NP = len(tasks); t_roll = time.time() - t0
    mixed = [i for i in range(NP) if R[i].std() > 0]
    due = (step + 1) % a.eval_every == 0 or step + 1 == a.updates
    rec = dict(step=step + 1, reward=float(R.mean()), mixed_groups=len(mixed), frac_zero_adv_groups=1.0 - len(mixed) / NP, rollout_rounds=rnd + 1, n_prompts=NP, gen_len=float(np.mean([len(s["lp"]) for s in S])),
               entropy=float(np.mean([np.mean(s["ent"]) for s in S])), t_rollout=t_roll)
    zstreak = zstreak + 1 if (a.zero_adv_stop > 0 and rec["frac_zero_adv_groups"] > a.zero_adv_stop) else 0
    if not mixed:
        rec["skipped"] = "no group with mixed rewards"; emit(rec)
        if due and eval_point(step + 1): break
        continue
    sel = [i * a.group + j for i in mixed for j in range(a.group)]; Ss = [S[k] for k in sel]
    adv = np.concatenate([(R[i] - R[i].mean()) / (R[i].std() + 1e-6) for i in mixed])
    ntok = sum(len(s["lp"]) for s in Ss)
    def seqs_with(coefs): return [(s["ids"], s["plen"], c) for s, c in zip(Ss, coefs)]
    ones = [torch.ones(len(s["lp"]), device=dev) for s in Ss]
    CHK, cur, cnt = [], [], 0                       # micro-batches of contiguous samples with at most tokcap tokens (0 = one batch); gradients accumulate across them
    for k_, s_ in enumerate(Ss):
        n_ = s_["plen"] + len(s_["lp"])
        if cur and a.tokcap and cnt + n_ > a.tokcap: CHK.append(cur); cur, cnt = [], 0
        cur.append(k_); cnt += n_
    CHK.append(cur)
    t1 = time.time()
    old, ref, route_l = [], [], []
    for idx in CHK:
        route_x = None
        if SRV and a.replay:     # rollout routing replay: XeInkling's expert ids [48 slots][rows][8] per sample -> trainer slot dict over the packed valid rows
            route_x = {sl: torch.cat([torch.from_numpy(Ss[k_]["route"][sl].astype(np.int64)) for k_ in idx]).to(dev) for sl in range(48)}
        _, old_c = m.loss_backward_batch([(Ss[k_]["ids"], Ss[k_]["plen"], ones[k_]) for k_ in idx], backward=False, route_in=route_x); route_c = m.last_route      # old_trainer_logp (same weights)
        lora_scale(0.0); _, ref_c = m.loss_backward_batch([(Ss[k_]["ids"], Ss[k_]["plen"], ones[k_]) for k_ in idx], backward=False, route_in=route_c); lora_scale(1.0)   # reference policy (adapter off), same routing
        old += list(old_c); ref += list(ref_c); route_l.append(route_c)
    old_cat = torch.cat(old); ref_cat = torch.cat(ref)
    beh = torch.cat([torch.tensor(s["lp"], device=dev) for s in Ss])                                           # behavior_logp (sampling time)
    w = torch.exp(old_cat - beh)                                                                               # importance weight behavior -> old trainer
    if a.tis > 0: w = w.clamp(max=a.tis)
    else: w = torch.ones_like(w)
    k3 = torch.exp(ref_cat - old_cat) - (ref_cat - old_cat) - 1.0
    A_tok = torch.cat([torch.full((len(s["lp"]),), float(adv[i]), device=dev) for i, s in enumerate(Ss)])
    coef_all = (-A_tok * w + a.beta * (1.0 - torch.exp(ref_cat - old_cat))) / ntok          # d(loss)/d(logp) at ratio = 1 (on-policy single update)
    coefs, o = [], 0
    for s in Ss: coefs.append(coef_all[o:o + len(s["lp"])]); o += len(s["lp"])
    t_old = time.time() - t1; t2 = time.time()
    for idx, route_c in zip(CHK, route_l): m.loss_backward_batch([(Ss[k_]["ids"], Ss[k_]["plen"], coefs[k_]) for k_ in idx], route_in=route_c)
    gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in m.lora_params if p.grad is not None)).item()
    if not math.isfinite(gn): emit(dict(step=step + 1, error="non-finite gradient, stopping")); sys.exit(2)
    torch.nn.utils.clip_grad_norm_(m.lora_params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    t_train = time.time() - t2
    ww = torch.exp(old_cat - beh); ess = float((ww.sum() ** 2 / (ww ** 2).sum()) / ww.numel())
    rec.update(rollout=a.rollout, replay=a.replay, microbatches=len(CHK), mean_total_len=float(np.mean([x["plen"] + len(x["lp"]) for x in Ss])), t_xi_job=(sample_xi.last_info["total_s"] if SRV else 0.0), tokens=ntok, kl_k3=float(k3.mean()), grad_norm=gn, adv_std=float(np.std(adv)), is_w_min=float(ww.min()), is_w_max=float(ww.max()),
               is_w_p99dev=float((ww - 1).abs().quantile(0.99)), ess_frac=ess, frac_w_out_0p2=float(((ww < 0.8) | (ww > 1.2)).float().mean()),
               behavior_vs_old_mean_abs=float((old_cat - beh).abs().mean()), t_old_ref=t_old, t_train=t_train, t_step=time.time() - t0,
               dtheta=float(math.sqrt(sum(((p.data - v) ** 2).sum().item() for p, v in zip(m.lora_params, init)))), ex=text_of(S[0]))
    emit(rec)
    if due and eval_point(step + 1): break
emit(dict(done=True, minutes=(time.time() - t_start) / 60))
if SRV: SRV.close()
