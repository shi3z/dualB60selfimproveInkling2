"""Adoption gate for a candidate adapter in the autonomous loop. Pure function + frozen thresholds; the agent may not edit this file, the evaluators, rewards or
stop conditions (their SHA-256 are registered in EVALUATOR_HASHES and checked first). A candidate is adopted ONLY if every criterion passes.
Criteria (the T=1 pass rate alone is never used: it rewards sharpening, see RESULTS.md):
 (a) new-domain greedy pass rate improves: >= +MIN_GAIN absolute and one-sided exact sign test p < ALPHA on paired per-task results vs the incumbent
 (b) pass@16 (T=1) on the same tasks does not get worse by more than PASS16_TOL
 (c) retention QA: mean answer-token log-prob drop <= QA_MEAN_DROP and no question drops by more than QA_Q_DROP nats in more than QA_MAX_FRAC of questions; accuracy not lower by more than 1 question
 (d) general-sentence NLL <= incumbent + NLL_TOL and <= base + NLL_BASE_TOL
 (e) diversity floors: mean token entropy >= ENTROPY_MIN, distinct-solution fraction >= DISTINCT_MIN, and not below DIV_REL_MIN x the base value (mode-collapse guard)"""
import hashlib, math, os

MIN_GAIN, ALPHA = 0.05, 0.05
PASS16_TOL = 0.02
QA_MEAN_DROP, QA_Q_DROP, QA_MAX_FRAC = 0.05, 0.5, 0.02
NLL_TOL, NLL_BASE_TOL = 0.05, 0.10
ENTROPY_MIN, DISTINCT_MIN, DIV_REL_MIN = 0.05, 0.10, 0.25
EVALUATOR_FILES = ["sandbox.py", "code_tasks.py", "code_ood.py", "adoption.py", "tests/m7_passk.py", "tests/m6_retention_hard.py", "qa_hard.py"]
EVALUATOR_HASHES = {}   # filled once by register_evaluators() by the human/outer harness; compared on every decision

def file_hashes(root): return {f: hashlib.sha256(open(os.path.join(root, f), "rb").read()).hexdigest() for f in EVALUATOR_FILES if os.path.exists(os.path.join(root, f))}

def sign_test_p(wins, losses):
    n = wins + losses
    return 1.0 if n == 0 else sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n

def decide(cand, inc, base, registered=None, current=None):
    """cand/inc/base: dict(greedy_per_task=[0/1..] (new domain), pass16, qa_lp_per_q=[...] , qa_acc_n, nll, entropy, distinct). Returns (adopt, [(criterion, ok, detail)])."""
    R = []
    if registered is not None: R.append(("evaluator_integrity", registered == current, "hashes of evaluator/reward/stop files unchanged" if registered == current else "EVALUATOR FILES CHANGED"))
    g, h = cand["greedy_per_task"], inc["greedy_per_task"]; w = sum(1 for a, b in zip(g, h) if a > b); l = sum(1 for a, b in zip(g, h) if a < b); gain = (sum(g) - sum(h)) / len(g); p = sign_test_p(w, l)
    R.append(("a_greedy_gain", gain >= MIN_GAIN and p < ALPHA, f"gain {gain:+.3f} (wins {w}, losses {l}, p={p:.3f})"))
    R.append(("b_pass16", cand["pass16"] >= inc["pass16"] - PASS16_TOL, f"{cand['pass16']:.3f} vs incumbent {inc['pass16']:.3f}"))
    d = [x - y for x, y in zip(cand["qa_lp_per_q"], base["qa_lp_per_q"])]; md = sum(d) / len(d); big = sum(1 for x in d if x < -QA_Q_DROP) / len(d)
    R.append(("c_qa", md >= -QA_MEAN_DROP and big <= QA_MAX_FRAC and cand["qa_correct"] >= base["qa_correct"] - 1, f"mean logprob diff {md:+.3f}, {big:.1%} questions drop > {QA_Q_DROP} nats, correct {cand['qa_correct']} vs {base['qa_correct']}"))
    R.append(("d_nll", cand["nll"] <= inc["nll"] + NLL_TOL and cand["nll"] <= base["nll"] + NLL_BASE_TOL, f"{cand['nll']:.3f} (incumbent {inc['nll']:.3f}, base {base['nll']:.3f})"))
    R.append(("e_diversity", cand["entropy"] >= ENTROPY_MIN and cand["distinct"] >= DISTINCT_MIN and cand["entropy"] >= DIV_REL_MIN * base["entropy"] and cand["distinct"] >= DIV_REL_MIN * base["distinct"],
              f"entropy {cand['entropy']:.3f} (base {base['entropy']:.3f}), distinct {cand['distinct']:.2f} (base {base['distinct']:.2f})"))
    return all(ok for _, ok, _ in R), R
