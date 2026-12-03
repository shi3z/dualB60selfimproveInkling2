# AutoInkling results log (2026-12-02)

All numbers are GPU-measured on Intel Arc Pro B60 (xpu:0 / xpu:1) unless marked otherwise. Single seed, single run each; eval sets n=128 (standard error about 4 points).

## Layout
- `trainer.py` — trainable Inkling 2 Mini (frozen quantised experts resident on GPU, Triton fused dequant, hand-derived per-visit backward, LoRA rank 16 / alpha 32 on wq/wk/wv/wo, padded-batch layout `[B*T, D]`, `BShortConv`, `_batched_attention`, routing replay via `route_in`, `last_route`).
- `grpo_lib.py` — rollout-server client (`RolloutServer`, XeInkling `xi-run --serve`), adapter writer (XLRA format), verifiable multiplication tasks.
- `grpo_ref.py` — GRPO loop. `--rollout trainer` (reference, Trainer samples) or `--rollout xeinkling --replay 1` (XeInkling samples, expert ids replayed in the Trainer). Logs: `/data/autoinkling/grpo_<name>/log.jsonl`, resumable `ckpt.pt`, `adapter_<step>.xlra`.
- `tests/` — t19..t32 (batching, gradients, noise), m2_train.py (SFT overfit), m3_* (LR sweep, parity, replay, LoRA kernel op test, final eval, route-log speed).
- XeInkling changes (kernels/xik.cpp, src/ffi.rs, src/engine.rs, src/bin/xi-run.rs): LoRA kernels (`lora_apply`, `xik_lora_set/clear`, hot-swappable fp32 A/B buffers, never merged), `xi-run --lora FILE`, `--tf t` (teacher forced logits, `--swaps` in-process adapter swaps), `--tf s` (T=1 sampling), `--serve DIR` (rollout server), `--lora-op` (kernel unit test), device-side XIK_DIAG_ROUTE log. Backups of originals: `/data/autoinkling/*.before_lora`, `xik.cpp.before_diagflush`, `xi-run.rs.before_fastsample`, `trainer_before_batching.py`.
- Build: `source /opt/intel/oneapi/setvars.sh; CARGO_TARGET_DIR=/data/autoinkling/xi_target ~/.cargo/bin/cargo build --release --bin xi-run` (build.rs also rebuilds `build/libxik.so`). Run GPU jobs only through `scripts/b60run` with `ZE_AFFINITY_MASK=<gpu>`. Never source setvars in the Python parent (breaks torch's libsycl). Alternative lib root for tests: `/data/autoinkling/xi_root2` (build -> xik_build2).
- Rules learned: never SIGKILL GPU jobs; never `kill` by a pattern that contains the script name (killed my own shell); do not pipe monitors through plain `cut` (buffers; use `sed -u`); run each layout benchmark in a fresh process (allocator fragmentation).

## Training speed (fwd + recompute + bwd, xpu:0, resident experts, peak = PyTorch allocator)
| layout | time | total tok/s | completion tok/s | peak |
|---|---|---|---|---|
| B=1 T=1024 | 8.29 s | 124 | 62 | 19.6 GB |
| B=8 T=128 | 7.69 s (was 26.23 s before non-MoE batching) | 133 | 68 | 19.5 GB |
| B=16 T=64 | 7.72 s | 133 | 68 | 19.5 GB |
| B=4 T=64 | 5.22 s | 49 | 25 | 18.7 GB |
Physical VRAM (torch.xpu.mem_get_info from a separate process, GRPO seed run active, device total 23.91 GB): xpu:0 (XeInkling rollout server + adapter) 20.66 GB used / 3.24 GB free; xpu:1 (Trainer, training+eval) 18.47 GB used / 5.43 GB free, stable over 60 s. Both fit with margin; at the training peak (allocator 19.6 GB) xpu:1 will be higher than the 18.47 GB snapshot, re-measure at peak if the batch grows. Bottleneck before batching was host-side op dispatch (1.2k ATen ops per visit per sequence).

## Correctness
- Manual backward vs autograd+checkpoint (routing replayed, T=12): rel 5.7e-3 = the backward's own run-to-run noise (4.7e-3); finite difference ratio 0.94-1.09.
- Shape-dependent noise (same prefix, 64 vs 88 tokens, natural text): top-8 expert set identical only 92%; |dlogp| P99 0.21 free routing vs 0.04 replayed; ratio outside +-0.2: 1.8% vs 0%.
- XeInkling vs Trainer logp, base model, 64 greedy tokens: P50 5e-3, P95 0.05, P99 0.095.
- Routing replay at T=1 (8 seqs x 256 tokens): |dlogp| P50/P95/P99/max free 1.1e-2/0.142/0.272/0.654 -> replay 3.1e-3/0.033/0.048/0.123; ratio outside +-0.1: 8.9% -> 0%; expert-set agreement 84.9% (worst slot 70.9%).
- LoRA kernel vs fp64 reference (q/k/v/o, 7 layers, scale x0.5/1/2): error < 0.75 rounding steps. B=0 adapter and no adapter: bit-identical to the original binary (64x200058 logits). In-process hot swap 17-19 ms, restores bit-exactly.
- XIK_DIAG_ROUTE device-side log: expert ids, sampled ids and logp bit-identical to the per-layer-sync version (737,280 ids) but NO speed-up (1.02x).

## SFT overfit (Milestone 2) and LR sweep
lr 5e-4, 100 steps, 8 fictional facts: NLL 4.98 -> 0.000, 8/8 exact, but unrelated prompts leak ("481 Heron Street"). Sweep (60 steps): 1e-4 general NLL 1.86 -> 3.08 (harm); 3e-5 8/8, paraphrase 5/8, +0.13; <=1e-5 not learning in 60 steps. Small samples; "3e-5 best" is provisional.

## GRPO (verifiable mul4x2; 8 prompts x 8 samples, 100 on-policy updates, k3 KL beta 0.02, grad clip 1.0, fresh problems every update)
Held-out greedy accuracy, mul4x2, n=128 (Trainer evaluation) / general NLL (base 1.863):
| run | step 0 | 20 | 40 | 60 | 80 | 100 | general NLL @100 | wall |
|---|---|---|---|---|---|---|---|---|
| Trainer rollout, lr 1e-5 | .547 | .586 | .664 | .727 | .727 | .727 | 1.854 | 82.7 min |
| Trainer rollout, lr 3e-5 | .547 | .719 | .750 | .789 | .805 | .820 | 1.844 | 79.6 min |
| XeInkling rollout + expert-id replay, lr 3e-5 | .539 | .703 | .750 | .805 | .828 | .836 | 1.848 | 64.4 min |
XeInkling-side evaluation of final adapters (greedy, same problems, n=128):
| task | base | ref 1e-5 | ref 3e-5 | xi 3e-5 |
|---|---|---|---|---|
| mul4x2 (trained distribution, new problems) | .508 | .688 | .797 | .812 |
| mul3x2 | .945 | .961 | .992 | .992 |
| mul3x3 (never trained) | .375 | .664 | .711 | .758 |
| mul4x3 (never trained) | .141 | .258 | .273 | .266 |
| add5 (never trained) | .938 | .984 | 1.000 | .992 |
IS weight behaviour vs old_trainer logp: with replay mean |dlogp| 0.0079, 0% outside +-0.2, ESS 0.9998; Trainer-only sampling 0.023, 1.3%, 0.997. Zero-advantage groups rose to 50-60% late in training (problems became easy). Caveats: one seed, arithmetic only, no coding / knowledge retention eval, mul4x3 gain weak.

### Seed repeats (XeInkling rollout + replay, lr 3e-5, `/data/autoinkling/grpo_xi3e5_s{1,2,3}`; Trainer-side held-out mul4x2 accuracy, n=128)
| seed | 20 | 40 | 60 | 80 | 100 | general NLL @ last eval |
|---|---|---|---|---|---|---|
| 0 (first run) | .703 | .750 | .805 | .828 | .836 | 1.848 |
| 1 | .734 | .703 | .789 | .805 | .8125 | 1.8445 |
| 2 | .719 | .773 | .781 | .8125 | (missing, see bug) | 1.851 @80 |
| 3 | .688 | .766 | .820 | .828 | .836 | 1.864 |
**Bug found (seed 2):** update 100 had no mixed-reward group and was skipped; evaluation + checkpoint + `adapter_100.xlra` lived inside the update branch, so no step-100 eval/adapter exists for that run (the same would hide a guard check on any skipped eval step). Fix in grpo_ref.py: periodic evaluation is now `eval_point()`, also called on skipped updates (syntax-checked only; not yet run on GPU; backup `/data/autoinkling/grpo_ref.py.before_evalfix`). Seed 3 runs the old code. For seed 2 use `cur.xlra` (weights after update 99) as the final adapter in the XeInkling-side eval.
**Late-training instability signal (seed 2):** kl_k3 up to 0.47, grad_norm 4-5 (clip 1.0), 75-100% zero-advantage groups at steps 97-100, entropy ~0.9-1.0 (was 1.4). Few mixed groups -> noisy updates with large per-token KL; need a difficulty curriculum / more prompts per update rather than more steps on the same task.

### Four-seed XeInkling-side evaluation (greedy, n=128 same problems; seeds 0-3, lr 3e-5, 100 updates; seed 2 = weights after update 99)
| task | base | mean of 4 seeds | sd (n=4) | range | mean gain (points) |
|---|---|---|---|---|---|
| mul4x2 | 0.508 | 0.791 | 0.019 | 0.766-0.812 | +28.3 |
| mul3x2 | 0.945 | 0.990 | 0.010 | 0.977-1.000 | +4.5 |
| mul3x3 | 0.375 | 0.722 | 0.029 | 0.695-0.758 | +34.7 |
| mul4x3 | 0.141 | 0.287 | 0.016 | 0.266-0.305 | +14.6 |
| add5 | 0.938 | 0.996 | 0.005 | 0.992-1.000 | +5.8 |
Per seed: mul4x2 .812/.766/.797/.789, mul3x3 .758/.703/.734/.695, mul4x3 .266/.305/.289/.289. Gains reproduce in all 4 seeds (mul4x2 +28 pts, mul3x3 +35 pts never trained, mul4x3 +15 pts weaker; sd 1-3 pts across seeds, n=128 per cell so each cell has SE about 4 pts). Seed 2 emits shorter completions on mul4x2 (mean 8.3 of 10 tokens; the other seeds always use all 10) - cause not investigated (an early stop token such as newline is one possibility; look at its outputs). Single task family (arithmetic); no coding / knowledge-retention evaluation yet.

### Seed 2 short outputs (investigated, `tests/m5_short_outputs.py`, mul4x2, 128 fresh problems, greedy, XeInkling)
| adapter | mean len | ended early | acc all | acc when ended early | acc when full length |
|---|---|---|---|---|---|
| base | 10.00 | 0/128 | .531 | - | .531 |
| seed0 | 10.00 | 0/128 | .781 | - | .781 |
| seed2 | 8.47 | 49/128 | .742 | .939 | .620 |
Every early ending is token 198 ("\n", the configured stop token) right after the answer, e.g. `' 154,845.\n'` (6 tokens): case (a) "stops after a correct answer", not a truncated wrong answer. Code facts: reward looks only at the first integer (independent of what follows); loss is token-level over all tokens (`/ntok`, no per-sequence length normalisation, so no direct length bonus), but the sequence advantage is applied to every token including the tail ("To calculate ..."), so tail tokens are also trained. Why only seed 2 drifted to "\n" is an untested hypothesis. Consequence for coding tasks: stop token must be part of the reward/mask design (see plan).

### Capability retention beyond arithmetic (`tests/m5_retention.py`, XeInkling greedy; outputs in /data/autoinkling/retention.json)
| model | general-knowledge QA (40 short-answer, substring match) | distinct-4gram ratio, 5 free 60-token generations |
|---|---|---|
| base | 40/40 | 0.961 |
| seed0 | 40/40 | 0.930 |
| seed1 | 40/40 | 0.916 |
| seed2 | 40/40 | 0.923 |
| seed3 | 40/40 | 0.965 |
Fixed-prompt samples (printing press, business email, sky-is-blue, story opening, `def fibonacci`) are fluent, coherent and nearly identical to the base model's for all adapters; no collapse or runaway repetition seen (the "sky is blue" prompt repeats a sentence in base too). Limits: QA is at ceiling (cannot detect small losses; needs harder questions / larger n), fluency is read by eye on 5 prompts, no instruction-following benchmark.

### Coding tasks: base-model pass rate (`tests/m5_code_base.py`, XeInkling, sandboxed hidden tests; 12 tasks per kind, 4 samples each at T=1)
Two harness findings first: (1) maxnew=64 truncated longer solutions mid-statement (`else:` then EOF -> IndentationError): kind 5 looked like 0.10 / greedy 0.00, which was a token-budget artefact, not model ability; maxnew=128 fixes it. (2) the 17 vocabulary tokens that contain a blank line are used as stop tokens (code bodies end at the first blank line; saves the model babbling `# Tests ...`), greedy job time 108 s -> 59 s.
| setting (maxnew 128) | kinds 0-4 (planned train) | kind 5 | kind 6 |
|---|---|---|---|
| greedy pass@1 (84 tasks) | 1.00 | 1.00 | 1.00 |
| sampled T=1 pass@1 (336 samples) | 0.85 / 0.90 / 0.85 / 0.88 / 0.90 | 0.52 | 0.56 |
Failures at T=1: wrong logic (FAIL k/8) 56, SyntaxError 6, IndentationError 4. Conclusion: with greedy decoding these tasks are saturated (100%) so greedy cannot measure improvement; only sampled pass@1 in kinds 5-6 is in the 20-70% band where GRPO has gradient. Need harder task kinds (multi-condition, string processing, nested loops) so that mid-difficulty kinds exist for both training and a never-trained evaluation set; evaluate with sampled pass@1 (n>=4 per task) rather than greedy.

Harder kinds 7-12 added (`code_tasks.NKINDS=13`; independent reference bodies pass 260/260 in the sandbox), base pass@1 at T=1 (72 tasks x 4): kind7 .75, kind8 .77, kind9 .81, kind10 .71, kind11 .33, kind12 .71; greedy 1.00 except kind 11 (.67). Only kinds 5 (.52), 6 (.56), 11 (.33) are in the 20-70% band at T=1; the rest .7-.9. Chosen split for coding GRPO: TRAIN kinds {5,7,8,11,12} (base T=1 pass about .62), HELD-OUT kinds never trained {6,9,10} (about .69), plus fresh problems of the train kinds; metric = sampled pass@1 (T=1, 4 samples/task), not greedy (saturated).

### Loss-mask / micro-batch unit test on the real trainer (`tests/m5_trunc_grad_test.py`, LoRA grads, 3 samples, body + `# Tests` tail)
repeat of the identical call 0.8% rel diff (backward's own run-to-run noise); truncated sequences vs full sequences with tail coefficient 0: 5.0%; 3 micro-batches accumulated vs one batch: 3.6%; sensitivity check (full sequences with NON-zero tail coefficients vs zero): 166%. So dropping tail tokens == zeroing their coefficient up to shape-dependent numerical noise (not bit-exact, 5% rel in gradient norm, cos about 0.999), and micro-batching with gradient accumulation is equivalent within the same noise. Implemented in grpo_ref.py: `--task code`, `truncate()`, `--tokcap` micro-batches, sampled-pass@1 evaluation (`evaluate_code`).

### Coding GRPO, first attempt (tokcap 1536): OOM at update 2
Update 1 completed: rollout 103.7 s (48 samples, 72 completion tokens avg, 128-token cap), old+ref 29.1 s, train 46.7 s, total 189 s, 4 micro-batches, 3,444 loss tokens; update 2 hit `XPU out of memory` in the expert gather-dequant (trainer.py `_chunk_fwd`; 21.58 GiB allocated of 22.71 GiB allowed + 1 GiB reserved-unallocated) with micro-batches up to 1536 tokens: the earlier 19.6 GB peak was measured at 1024 tokens. The crashed trainer left the rollout server running (orphan holding GPU 0 and the lock); stopped via its `stop` file, never SIGKILL. Fix: `--tokcap 640`. Also needed: grpo_ref should close its server on exceptions (try/finally).

### Coding GRPO (lr 3e-5, tokcap 640, 8 prompts x 6 samples, 128-token cap, k3 beta .02; train kinds 5,7,8,11,12; held-out kinds 6,9,10; sampled T=1 pass@1, n=96 per set, SE about 4 pts)
| step | held-out kinds (never trained) | trained kinds, fresh problems | mean len held-out / trained |
|---|---|---|---|
| 0 (base) | .781 | .729 | 54.9 / 78.4 |
| 20 | .885 | .875 | 46.3 / 69.7 |
Training reward by 5-update block: .70 -> .76 -> .86 -> .87 -> .95 -> .95; reward-mixed groups per update 6.8 -> 6.2 -> 4.6 -> 4.2 -> 2.0 -> 1.3 (of 8); zero-advantage 15% -> 83%; entropy .33 -> .10; k3 KL .0003 -> .014; grad norm .15 -> .61 (few groups left = noisy updates). Update time about 190-200 s (rollout 100-110 s, old+ref 29 s, train 47 s with 8-10 micro-batches); trainer peak fits in 24 GB with tokcap 640 (tokcap 1536 gave OOM at update 2).
Stopped by me after update 28 (SIGTERM, server closed via stop file; no SIGKILL) because 83% of groups carried no signal; step 40 evaluation not run. Adapters kept: `grpo_code3e5/adapter_20.xlra` (step 20) and `adapter_cur.xlra` (weights after update 28, not evaluated at that point). Next: reward-hack / length inspection (`tests/m6_code_inspect.py`), retention incl. 30 harder QA, then a harder-problem pool.

### Coding adapters: inspection on 128 fresh paired problems (`tests/m6_code_inspect.py`, seed 31337, T=1, 2 samples/problem; held-out kinds n=48 samples, trained kinds n=80; SE about 3-5 pts)
| model | pass@1 held-out kinds | pass@1 trained kinds | body tokens (held-out / trained) | % with comment | % empty or syntax error | passing solutions with a flagged keyword or no use of the argument |
|---|---|---|---|---|---|---|
| base | .729 | .625 | 54 / 78 | 19% / 33% | 2% / 4% | 2 (benign: a `pass` in an if/else, an `assert`) |
| step 20 | .875 | .887 | 50 / 69 | 8% / 8% | 2% / 3% | 0 |
| update 28 | .958 | .988 | 43 / 68 | 13% / 6% | 0% / 0% | 0 |
Reward-hacking check: no passing solution hard-codes values or avoids the argument; no sandbox-exploit keywords (exit/sys/os/import/eval/open/try/except) in any passing solution of the adapters. Tests are never shown to the model (prompt = signature + docstring) and the problems above come from a seed never used in training/eval. Cause of the shorter outputs, read from examples: the base rambles (comments, `# Write your answer here`, a stray Russian comment, `assert ... # $_CONTRACT_$`, wrong guesses such as `(str(xs[0]) + str(xs[1]) ...)`) while the adapters write direct code with helper functions; comments fall from 19-33% to 6-13%, empty/syntax-error outputs to 0%. So shortening is removal of noise, not truncated answers. Caveats: held-out kinds are siblings of the trained kinds (same prompt template and test style), not a new domain; the update-28 numbers come from weights that no periodic evaluation had seen; single run; n small.
Retention of the coding adapters (`tests/m5_retention.py`, 68 short-answer questions = 39 easy + 29 harder, plus 5 free generations): base / seed0 / seed3 / code20 / code28 all 68/68; distinct-4gram .961 / .930 / .965 / .965 / .951. QA is still at ceiling (cannot see small losses). General-sentence NLL at coding step 20: see log (guard did not trigger).

### Harder coding kinds 13-21 (independent reference solutions pass 225/225 in the sandbox) and base pass rate (T=1, 12 tasks x 8 samples = 96 samples per kind, `tests/m5_code_base.py`)
kind13 (prefix maxima) .60, kind14 (elements occurring once) .72, kind15 (run-length encoding) .40, kind16 (pairs with product > t) .69, kind17 (max sum with at most K elements) .06 (too hard: excluded), kind18 (rotate then filter) .81, kind19 (index equal to prefix sum) .79, kind20 (min coins DP) .26, kind21 (3-substrings with exactly 2 distinct letters) .47. Failure types over the 864 samples: wrong logic 177+40, SyntaxError 86, IndentationError 26. Earlier kinds (n=48): kind5 .52, kind6 .56, kind11 .33.
Chosen split for the next coding GRPO: TRAIN kinds {5,11,13,15,20,21} (base about .43, all in the 20-70% band), HELD-OUT kinds never trained {6,14,16} (base about .66). New hard QA set for retention: 143 questions in `qa_hard.py` (small-country capitals, atomic numbers, novel authors, historical years); base accuracy MEASURED: 143/143 = 1.000 (still at ceiling; this model knows these facts). Accuracy cannot show small retention losses here, so `tests/m6_retention_hard.py` now also reports the mean answer-token log-prob (confidence) of the greedy answer per question and the paired difference to base (se over questions, count of questions with a drop > 0.5 nats), which moves even at 100% accuracy.
Training-loop additions in grpo_ref.py: `--min_mixed/--max_rounds` (dynamic sampling: extra prompt batches from the same policy until enough groups have mixed rewards; zero-variance groups are always excluded from the update), `--zero_adv_stop/--zero_adv_streak` (early stop when the zero-advantage fraction stays above the threshold; final eval + adapter saved), logging `rollout_rounds`, `n_prompts`. Not yet run on GPU before this experiment.

### Coding GRPO on the hard pool, seed 1 (interim; `grpo_codeh_s1`; lr 3e-5, 6 prompts x 8 samples per round, tokcap 640, min_mixed 4, max_rounds 3, zero_adv_stop .6 x5; sampled T=1 pass@1, n=144 per set, SE about 4 pts)
| step | held-out kinds 6,14,16 | trained kinds 5,11,13,15,20,21 | general NLL |
|---|---|---|---|
| 0 (base) | .653 | .389 | 1.860 |
| 20 | .799 | .750 | 1.854 |
Training reward by block: .49 (upd 1-5) -> .49 -> .67 (11-12) ... .94 by updates 29-32. Dynamic sampling first fired at update 26 (rollout_rounds 2, 12 prompts, rollout 243 s vs 126 s; 3 rounds / 18 prompts / 334 s at update 30-32): extra batches come from the same policy; it kept 4-7 reward-mixed groups per update while zero-advantage fraction was 42-89%. Cost: an update takes 4-6 min instead of 2-4 min. The early stop (zero-adv > .6 for 5 consecutive updates) had not fired by update 39 because the fraction dipped below .6 on some updates. Seed 2 starts automatically after seed 1; final retention (hard QA, answer-token logprob, paired to base) is run automatically by `/data/autoinkling/run_hard.sh`. The seed-2 table and the mean/sd across the two seeds are to be added.

### Coding GRPO on the hard pool: two seeds, final tables (`grpo_codeh_s1`, `grpo_codeh_s2`; lr 3e-5, 6 prompts x 8 samples per round, dynamic sampling min_mixed 4 / max 3 rounds, early stop zero-adv > .6 x5; sampled T=1 pass@1, n=144 per set, SE about 3-4 pts)
| step | held-out kinds 6,14,16: s1 / s2 / mean (sd) | trained kinds 5,11,13,15,20,21: s1 / s2 / mean (sd) | general NLL s1 / s2 |
|---|---|---|---|
| 0 (base) | .653 / .653 / .653 | .389 / .389 / .389 | 1.863 / 1.861 |
| 20 | .799 / .938 / .868 (.098) | .750 / .771 / .760 (.015) | 1.854 / 1.850 |
| 40 | .986 / .965 / .976 (.015) | .944 / .958 / .951 (.010) | 1.842 / 1.831 |
| final (s1 step 41, s2 step 44; early stop) | .972 / .965 | .951 / .972 | 1.839 / 1.825 |
Both runs stopped themselves (zero-advantage fraction > 0.60 for 5 consecutive updates) after 41 and 44 updates (228 and 248 min; rollout 2.1 / 2.4 h of that; dynamic sampling fired in 15 / 20 updates, 2-3 rounds, update time 2-4 min -> 5-6 min). Entropy fell from .47 to .07-.08. Guard never triggered; general NLL improved slightly (1.86 -> 1.83).
**Greedy control (`tests/m6_greedy_vs_sampled.py`, same evaluation tasks, n=36 per set; SE about 7-8 pts):** base greedy pass@1: held-out kinds **1.000**, trained kinds **.667**; final adapters greedy: held-out 1.000 / 1.000, trained 1.000 / .972. Reading: (1) the large T=1 gain on the held-out kinds (.653 -> .97) is entirely 'sampling at T=1 became as reliable as the greedy output' (the base's greedy answer was already 100% there; entropy collapse is the mechanism), NOT evidence of a new ability; (2) on the trained kinds the adapters beat the base even at greedy (.667 -> 1.000 / .972, +30 pts, about 4 SE), so there is a real capability gain on the harder trained kinds, but n=36 and the held-out kinds are siblings of the trained ones (same prompt template), so transfer to a different domain is untested. Not yet measured: pass@k / majority-vote baselines, more seeds than 2, a non-template coding benchmark.
Retention (`tests/m6_retention_hard.py`, 143 hard questions, greedy, base = 143/143): codeh_s1 143/143, codeh_s2 142/143 (missed 'capital of Mongolia': possibly a spelling variant such as 'Ulan Bator', not checked); mean answer-token log-prob base -0.638, s1 -0.613 (paired diff +0.025, se .005), s2 -0.604 (+0.034, se .006); no question dropped by more than 0.5 nats in either run. So no sign of knowledge loss; confidence on known facts rises slightly (consistent with the sharpened distribution).

### pass@k, greedy and diversity of the coding adapters (`tests/m7_passk.py`; 36 tasks per set, 16 samples per task at T=1, unbiased pass@k, two cards in parallel; adapters = s1 step 41, s2 step 44)
| set | model | greedy | pass@1 | pass@8 | pass@16 | distinct solutions / 16 | token entropy |
|---|---|---|---|---|---|---|---|
| held-out kinds 6,14,16 | base | 1.000 | .682 | 1.000 | 1.000 | .92 | .510 |
| | codeh_s1 | 1.000 | .986 | 1.000 | 1.000 | .56 | .102 |
| | codeh_s2 | 1.000 | .981 | 1.000 | 1.000 | .52 | .107 |
| trained kinds 5,11,13,15,20,21 | base | .667 | .448 | .964 | 1.000 | .99 | .530 |
| | codeh_s1 | 1.000 | .986 | 1.000 | 1.000 | .77 | .083 |
| | codeh_s2 | .972 | .970 | 1.000 | 1.000 | .72 | .091 |
Reading: the base already solves essentially every task within 8 samples (pass@8 1.000 / .964), so the T=1 gain is mostly concentration of probability on solutions the base could already produce ('sharpening'); the only gain beyond the base's own best-of-8 is at most +3.6 pts (pass@8 .964 -> 1.000) on trained kinds, within noise at n=36. The greedy gain on trained kinds (.667 -> 1.0) is the same effect seen at greedy. Cost: token entropy fell to 16-20% of base and distinct solutions per task from .92-.99 to .52-.77: close to the diversity floor of the adoption gate (criterion e requires entropy >= 25% of base: .083/.530 = 16% and .102/.510 = 20% would FAIL it). Whether this matters (less exploration on harder tasks) is untested.
Adoption gate (`adoption.py`, `tests/m7_adoption_test.py`): frozen multi-criteria decision (new-domain greedy gain with paired sign test, pass@16 not worse, QA log-prob drop, general NLL, diversity floors, evaluator-file hash check); unit-tested on 8 synthetic candidates (sharpening-only, pass@16 collapse, QA drop, NLL rise, mode collapse, tiny gain, tampering all rejected; genuine gain accepted). Not yet applied to real adapters: needs the new-domain greedy results.
Out-of-template evaluation set (`code_ood.py`, `tests/m7_ood_verify.py`): 261 distinct tasks / 14 kinds (free-form specs with a doctest example, own function names, stdlib use, 43 bug-fix tasks); independent reference solutions pass 261/261, the buggy original body passes 0/43 fix tasks; calibration split seed 20261203, final evaluation split will use another seed with only kinds whose base greedy pass is in 30-70% (selection on the calibration split to avoid regression-to-the-mean inflation). Multi-card sampling: `grpo_lib.ShardedRollout` (one lock per card, 2 cards in parallel, pass@16 on 36 tasks 400-590 s per model).


### Evaluation-set roles (decided 2026-12-03; do not change without the human)
| set | file / seed | use | may it be used for tuning or task generation? |
|---|---|---|---|
| train generators | code_tasks.py kinds 0-21 | GRPO training | yes |
| dev (tier D/C) | code_ood.final_set(seed 20261204): 253 instances, 162 specs, 11 kinds | reported comparisons (greedy, pass@k, per-kind CI) | NO for task generation; hyper-parameter choices only through the adoption gate, never by looking at per-task results |
| dev (tier E) | code_comp.make_set(seed 20261205): 123 instances, 32 specs, 9 compositions of two known operations | same | same |
| final hold-out | NOT YET CREATED: must be a different seed AND new kinds, generated once, evaluated at most at the end of a study | final claims | never |
Tiers: A trained task itself (train kinds), B same spec different inputs (train kinds, fresh seeds), C same algorithm different spec (code_ood caesar/topwords/gcd/balanced/merge variants), D unseen algorithms (code_ood other kinds, fix_*), E compositions (code_comp), F retention (qa_hard, general NLL). Statistics: spec-level bootstrap (instances of one spec are not independent) and paired sign test on the same tasks.


### Independent out-of-template evaluation (code_ood.final_set seed 20261204: 253 instances / 162 specs / 11 kinds; 8 samples at T=1, greedy; MEASURED on 2xB60, 2 seeds)
Calibration of the base on a separate split (seed 20261203, 261 tasks) gave greedy .743 overall; kinds with headroom (caesar .00, topwords .09, merge .57, gcd .64, balanced .64) were kept in full, ceiling kinds (1.00) as a 30-instance regression check. Spec-level paired bootstrap (4000 resamples; instances of one spec resampled together); full per-kind table in /data/autoinkling/ood_stats.txt (`tests/m8_ood_stats.py`).
| metric (all 253) | base | codeh_s1 diff [95% CI] | codeh_s2 diff [95% CI] |
|---|---|---|---|
| greedy | .379 [.311,.451] | +.123 [+.076,+.172] | +.158 [+.109,+.211] |
| pass@1 | .247 [.214,.282] | +.230 [+.188,+.271] | +.237 [+.192,+.279] |
| pass@8 | .715 [.651,.778] | +.079 [+.031,+.129] | +.071 [+.020,+.124] |
| token entropy | .519 | .162 | .153 |
| distinct solutions / 8 | .98 | .87 | .86 |
Headroom kinds only (223): greedy .296 -> +.139 / +.179 (CIs exclude 0), pass@8 .677 -> +.090 / +.081 (CIs exclude 0). Ceiling kinds (30): greedy unchanged, pass@1 +.26/+.29 (pure sharpening).
Per kind (greedy diff, both seeds): gcd +.27/+.27, balanced +.33/+.33, topwords +.19/+.32 (base .05), merge -.03/.00 (no gain at greedy, pass@8 +.09/+.16), **caesar .00/.00 (base greedy .00 and adapters .00: no gain at all, pass@8 +.05/-.05, CI includes 0)**.
Base solves 0/8 on 72 instances (53 specs); adapters solve >=1/8 on 30 (s1) and 34 (s2). Caveat: instances selected for base 0/8 regress upward on any re-sampling; no base re-sample null was run yet, so this count is an upper bound on 'new capability' (to do: re-sample the base with another seed on the same 72).
Reading: on unseen algorithms/specs the effect is more than pure sharpening (pass@8 gain with CIs excluding 0, reproduced in 2 seeds), but it is concentrated in kinds where the base already had partial skill (gcd, balanced, topwords, merge); it is absent where the base was at 0 (caesar). Diversity cost as before (entropy 30% of base). Seed 3 queued (run_hard_s3.sh).

## Rollout throughput (open problem)
64 samples x 10 tokens = 20.6 s per job (about 34 ms/token), decoded one sample at a time (batch 1, prompt re-prefilled per sample). Falsified hypotheses by measurement: per-layer host sync (1.02x), CPU exp passes in sampling (1.00x). Not yet measured: breakdown prefill / GPU decode / logit transfer. Next: timing log per phase, prefill once per prompt, true batched decode.

## Rollout timing breakdown (measured, 64 samples x 10 tokens = 20.5 s)
decode step 13.5 s (66%; 576 steps x 23.5 ms incl. logit transfer, GPU-bound, = engine's single-stream limit), prefill 6.1 s (30%; 95 ms x 64, same prompt re-prefilled 8x), CPU sampling 0.9 s (4%), route readback 0.02 s. Samples are decoded one at a time (batch 1). Remaining levers: prefill once per prompt (-5 s), batched multi-sample decode (needs per-sample KV/conv state in the engine; verify T=8 costs ~2x T=1), not CPU sampling or route sync.

## Sandbox and coding tasks (2026-12-02, CPU only so far)
- `sandbox.py`: generated code runs only in bubblewrap (all namespaces unshared: no network, own PID/IPC, read-only /usr, no $HOME//data, tmpfs /tmp), RLIMIT CPU/AS(512 MB)/FSIZE/NOFILE, NPROC = current uid count + 200 (RLIMIT_NPROC counts the whole uid: a fixed 64 broke bwrap start-up, which made the first test run vacuous), wall timeout kills the process group. `tests/m4_sandbox_test.py`: good/wrong solution, infinite loop (killed at timeout), memory bomb, $HOME file read, network connect, fork bomb, write to /usr, kill(1)/kill(ppid) (stays inside the PID namespace; host untouched) - all contained; ~0.03 s per run.
- `code_tasks.py`: 7 parametrised function-body tasks with fresh constants and 8 hidden tests each; reward 1.0 iff all tests pass in the sandbox; completion cut at the first non-indented non-blank line. `tests/m4_code_tasks_test.py`: reference bodies pass 70/70 (with trailing junk), empty / wrong / syntax-error / infinite-loop / os-access completions get 0.
- Not done: wiring into grpo_ref (needs multi-line completion, stop on dedent, loss mask after the cut point), base-model pass@1 on these tasks (needs the GPU, busy with the seed runs), group-size/maxnew choice.

## Next plan
1. (done: timing above) Next: per-prompt prefill sharing / batched decode investigation in xik.cpp; physical VRAM measurement (xpu-smi), trainer+rollout together; >=3 seeds of lr 3e-5; sandboxed coding-task GRPO (separate process, timeout, no network/file access).
2a. (in progress) Coding GRPO: add 4+ harder kinds, re-measure base T=1 pass rate (target 20-70%), train on some kinds, hold out others (and test lists are never shown to the model: prompt = signature + docstring only; test cases generated from a separate rng stream), truncate samples at the cut point (drop trailing tokens from sequence: causal model => zero gradient from them, unit-test with the trainer), `--task code` in grpo_ref.py, re-measure rollout time / VRAM at 128 tokens.
2. GRPO on a chain-of-thought task (longer output, answer marker, stop on marker, dynamic difficulty to keep mixed groups; ~15x more tokens per update, so rollout speed is a prerequisite).
3. Evaluate coding tasks and general-knowledge retention; multiple seeds; KL beta ablation; difficulty curriculum; autonomous task generation with isolated verification and automatic rollback.
