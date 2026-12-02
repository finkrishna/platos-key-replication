# I7-QC: deep independent QC of the 7B Kaggle results (Codex)

**Owner:** Codex (independent QC). **Producer:** Grok. **PM:** Claude.
**Inputs:** brief `docs/tasks/I7-scale-7b-kaggle.md`; report `docs/reports/I7-scale-7b-kaggle.md`;
kernel code `kaggle/i7/stage0.py`, `kaggle/i7/stage1/stage1.py`; results `results/i7/stage0_v2.json`,
`results/i7/stage1_v2.json`, `results/i7/results.json`; vendored Imprint `vendor_imprint/`.
**Interpreter:** `python` (read-only; no installs).
**Allowed writes:** `qc/i7_*.py`, `qc/i7_kernel/**`, `docs/reports/I7-QC.md`, `results/qc/i7-*.json`.
**No network, no Kaggle credentials.** You cannot run 7B models on this 16 GB machine; do not try.

Headline claims to try to break:
(a) Stage 0 reproduces Imprint at 7B (FULL 33/100 vs their 39%; SHUF 9/100; preservation 188/200).
(b) Swap at 7B: rotation/self-swap 0.99 (Mistral→Qwen) and 0.79; B-lex(nl)/self 1.00 and 0.90.
(c) Imprint Mistral→Qwen: FULL 101/300, BARE-D 92, RAND-DIR 32, WRONG-SUBJ 29, SHUF 23, SELF-BARE 24;
    BARE-D share of FULL's gain over RAND-DIR 0.87 [0.71, 1.05]; strictly-absent FULL 28/105 vs SHUF 0/105
    (BARE-D 24/105). Qwen→Mistral: FULL 106, BARE-D 84, RAND 52, WRONG 55, SHUF 62, SELF 19; share 0.59.
(d) DONOR-KNOWS-NOTHING null in both directions.

## Steps
1. **Brief compliance.** Every rule in the I7 brief vs the kernel code: λ chosen on VAL FULL only, TEST
   scored once, the tie rule (Qwen→Mistral tied 33/100 at all λ → 5.0; is that the brief's rule?), the
   pre-stated swap layer, split disjointness (val/test/fit/bg/preserve/DKN/wrong-subj extra ids; by subject
   AND by case id), fit_below_3000 handling, preservation bar on FULL only (was that pre-stated or changed
   after seeing SHUF?). Check git history of the brief and kernel for post-hoc edits (`git log -p`).
2. **Arm comparability.** Only the edit targets may differ between arms. Diff the code paths for FULL,
   SHUF, BARE-D, SELF-BARE, RAND-DIR, WRONG-SUBJ-DONOR, DKN. Is RAND-DIR norm-matched per fact and layer?
   Is WRONG-SUBJ relation-preserving and disjoint from eval sets (the 1.5B leak bug)? Does BARE-D use the
   sink-safe prefix on both models? Mistral has a BOS token and Qwen does not: is the prefix handled
   correctly per tokenizer?
3. **Strictly-absent check.** 28/105 absent facts recovered is the strongest new claim. From the saved
   per-fact data: verify "absent" = recipient rank > 10 before edit; list the 28 (subject, relation,
   target) and check for degenerate targets (very common first tokens, e.g. "English", "the", country
   names that the recipient might emit generically). Compare with BARE-D's 24 overlap. Report the base
   rate at which the edited recipient emits that same first token on *unrelated* prompts if data allow.
4. **Independent recompute.** From the saved per-fact hits, recompute every count, rate, share,
   bootstrap (seed/resamples as stated), McNemar p, preservation, and the swap ratios. Flag mismatches.
5. **Scale sanity.** Fitted scales 13.13 and 0.076 (product ≈ 1). Explain whether this is expected from
   residual norms (Qwen2.5-7B has very large residual norms) and whether anything downstream depends on it.
6. **Independent rerun kernel (write, don't run).** Write a self-contained Kaggle kernel at
   `qc/i7_kernel/qc_rerun.py` (+ `kernel-metadata.json` with `is_private: true`, GPU enabled, slug
   `i7-qc-rerun`, owner placeholder `OWNER`) that independently reimplements, without importing producer
   code (vendored Imprint `stage2` math is allowed), Mistral→Qwen TEST batch 1 for FULL, BARE-D and
   RAND-DIR at the frozen λ = 0.5, using the saved split ids embedded as a JSON data file you write to
   `qc/i7_kernel/ids.json`. Output per-fact hits to `/kaggle/working/qc_rerun.json`. Must fit 2×T4, one
   model at a time, ≤ 2.5 h. The PM will push it and hand you the output for κ.
7. **Claims audit.** Grade every claim in the I7 report: SUPPORTED / OVERSTATED / UNSUPPORTED.

## Deliverable
`docs/reports/I7-QC.md`: verdict (PASS / PASS-WITH-CAVEATS / FAIL / PENDING-RERUN), findings by severity,
recompute table, absent-fact list, kernel path. Commit on `interp/next-qc`; end with AGENT_COMPLETE or BLOCKED.
Never use Gemini.

## PM addendum (round 2): manifest now exists
Grok's I7c (7d89575, `docs/tasks/I7c-manifest-and-wrongsubj.md`, report section in
`docs/reports/I7-scale-7b-kaggle.md`) answered your round-1 findings:
- `results/i7/manifest.json`: per direction, case ids + dataset indices for VAL, TEST×3, fit, bg,
  preserve, DKN, swap-fit, swap targets, wrong-subj extras, with prompt/subject/relation/target.
  `results/i7/recall_vectors.json`: recall vectors; Grok says a local split replay reproduces TEST.
- `results/i7/test_facts.json`: fact records for all TEST items, incl. the 28 M→Q FULL-absent hits.
- WRONG-SUBJ extra pool now excludes every pool; old-overlap table; rerun WRONG 31/300 (M→Q), 58/300 (Q→M).
PM quick look at the 28: 16/66 hits on absent facts whose target is not the relation-modal answer vs
12/39 where it is, so not obviously generic-answer driven, but check properly.

Now do:
1. Verify the manifest independently: replay the split from `recall_vectors.json` with your own code
   and confirm TEST ids; check full pool disjointness by subject and case id (a table); confirm the new
   WRONG extras are disjoint and relation-preserving; recompute the new WRONG McNemars.
2. Absent-fact audit (step 3 of the brief) on the 28, with a base-rate check: for each target first
   token, how often do the RAND-DIR / WRONG-SUBJ / SHUF arms produce a hit on absent facts with the same
   target? Note any facts the model could plausibly guess from the subject string alone (e.g. "Tienen"
   → Belgium) and whether that differs between FULL and controls.
3. Finish `qc/i7_kernel/qc_rerun.py` as a runnable independent kernel for Mistral→Qwen TEST batch 1
   (FULL, BARE-D, RAND-DIR, λ = 0.5), reading ids/prompts from a data file you write from the manifest.
   It must fit 2×T4, one model at a time, ≤ 2.5 h wall. Do a local dry run of everything you can without
   loading a 7B model (e.g. the logic on a tiny model such as Qwen2.5-0.5B, if cached), and say so.
   The PM pushes it. Set verdict PENDING-RERUN until the PM hands you the output.
Update `docs/reports/I7-QC.md` with a round-2 section. Commit; end with AGENT_COMPLETE or BLOCKED.

## PM addendum (round 3): write the runnable rerun kernel
The split *replay* is not needed for the rerun: the manifest already pins every id and prompt. Scope is now
only: make `qc/i7_kernel/qc_rerun.py` a complete, runnable, independent implementation for Mistral→Qwen
TEST batch 1 with arms FULL, BARE-D, RAND-DIR at λ = 0.5. Write your own:
- prompt rendering + subject-token location (from manifest records; sink prefix handling per tokenizer:
  Mistral has BOS, Qwen doesn't; follow the I7 brief/Imprint conventions, cite where);
- activation extraction over the 20–80% layer band for fit (1200) / bg (600) / batch-1 targets, one
  model resident at a time, offloaded to CPU fp32 / disk between models;
- whitened Procrustes maps per paired layer (your own code; you may call vendored `vendor_imprint`
  stage2 Woodbury math, nothing else from the producer);
- the three edit targets, the sequential Woodbury edit at λ = 0.5, β = 0.8, and scoring (greedy first
  token = target first token), plus preservation on the 200 preserve facts;
- output `/kaggle/working/qc_rerun.json` with per-fact hits keyed by case_id.
Bundle every id/prompt it needs in `qc/i7_kernel/ids.json` (Kaggle has no repo access); CounterFact is
not needed if the records are in ids.json.
**Dry run locally** end to end with `--dry-run` substituting Qwen/Qwen2.5-0.5B (donor) and
Qwen/Qwen2.5-0.5B-Instruct (recipient), both cached, on ~20 fit / 10 bg / 5 test / 5 preserve items,
CPU, to prove the code path runs. Report the dry-run output. Estimate 2×T4 wall time for the real run.
If git commit fails in the sandbox, leave changes uncommitted and say so; the PM will commit.

## PM review of the round-3 kernel (round 4): not yet a valid rerun
I read `qc/i7_kernel/qc_rerun.py` (ddbb6ca+). I won't spend ~5 GPU-hours on it yet, because a disagreement
with the producer would be uninterpretable. Defects:
1. **Layer pairing.** You truncate both 20–80% bands to the shorter length and pair by index, so Mistral
   L6 pairs with Qwen L5, …, and the last source layers are dropped. Imprint pairs layers by *relative
   depth* (see the Imprint paper/blog and `interp/vendor_imprint/`). Implement relative-depth pairing yourself.
2. **The edit isn't Imprint's edit.** `stage2_woodbury_update` is a home-grown regularised solve: all layers
   are solved independently from pre-edit keys and applied together. Imprint is *sequential* (each layer's
   keys recomputed after earlier layers are edited), with its own trajectory target (α, γ) and background
   handling. The brief allowed you to call the vendored third-party Imprint code
   `interp/vendor_imprint/stage2.py` (MIT, theirs, not the producer's). **Use it for the edit math**, and
   bundle a copy into the kernel dir. Keep your own extraction, prompt rendering, pairing, maps, targets and
   scoring. Those are what independence buys us.
3. **Double BOS on Mistral.** `render_prompt` prepends the literal BOS string when the tokenizer *also*
   adds one (your `auto_bos` test is False for Mistral because the encodings differ by the BOS). Check
   the token ids for one Mistral and one Qwen prompt and assert exactly one sink token.
4. **The dry run validated nothing** (0/5 hits, 0/5 preservation with 0.5B models).

**Validation before any GPU:** run your kernel locally on the 1.5B pair, where producer results exist:
SmolLM2-1.7B → Qwen2.5-1.5B, I4c split ids (`results/i4/results.json` → `directions.smol_to_q15.split.ids`),
λ frozen at the I4c value (`lambda_selected`), TEST batch 1, arms FULL / BARE-D / RAND-DIR. Use CPU fp32, or
MPS fp16 to match the producer; one model at a time; peak RSS ≤ 12.5 GB. Compare per-fact with the producer's I4c
batch-1 hits (Cohen's κ, counts). Target: κ ≥ 0.8 on FULL. Once that holds, the same code with the 7B
ids goes to Kaggle. Note: SmolLM2 needs the sink-safe handling from I3/I4. Record whatever is needed.
If the git commit fails, leave the changes uncommitted; the PM commits.

## PM review (round 5): validation accepted; make it Kaggle-ready
The I4c validation (κ FULL 1.00, BARE-D 0.94, RAND 0.96, 0eb0267) is accepted. Two blockers remain before the 7B run:
1. **Memory at 7B.** `extract()` and the scoring load use `torch_dtype=float32` with no `device_map`. A 7B model is
   ~29 GB in fp32. That won't fit 2×T4 (14.56 GiB usable each) or Kaggle's ~30 GB RAM. On CUDA: load in fp16 with
   `device_map="auto"` (and `max_memory` leaving ~1.5 GiB headroom per GPU), keep activations, maps and Woodbury
   math in fp32 on CPU, and apply each ΔW by casting to the weight's dtype/device *after* computing it on CPU
   (the producer's Stage 0 OOM came from a 260 MiB fp32 add on a full T4). Free each model fully before the next:
   `del`, `gc.collect()`, `torch.cuda.empty_cache()`, and assert `torch.cuda.memory_allocated()` is
   < 1 GiB per device before loading the next. Keep CPU/fp32 as the default for the local path.
2. **Single file.** A Kaggle script kernel uploads only `code_file`. Produce `qc/i7_kernel/bundle/qc_rerun_bundled.py`
   with `imprint_stage2.py` and `ids.json` embedded (e.g. as strings written to `/kaggle/working` at startup
   with sys.path inserted), plus a matching `bundle/kernel-metadata.json` (private, GPU, internet on,
   `id: OWNER/i7-qc-rerun`). Generate it with a script `qc/i7_build_bundle.py`, not by hand.
   Pin the model revisions to the producer's (`stage1_v2.json` → models.*.revision).
3. Re-run the local I4c validation through the *bundled* file (CPU) to prove the bundle is equivalent: same
   counts/κ. Print one Mistral tokenization (local tokenizer only if cached; else note it), and prove that the
   sink-token assertion holds for Qwen.
Log progress (stage, elapsed, cuda memory) to stdout so the Kaggle log is useful. Update I7-QC.md. Commit, or leave the changes uncommitted if the sandbox blocks it.

## PM handoff (round 6): 7B rerun output
A private Kaggle notebook (code in `kaggle/i7/`) completed on 2×T4 (1179 s compute, ~0.7 device-h
incl. overhead). Output copied to `results/qc/i7-kaggle-qc-rerun.json`. PM's quick look: FULL 34/100 and
BARE-D 29/100 vs producer 34 and 27 (κ ≈ 0.96, 0.85); RAND-DIR 8; preservation FULL 179/200 vs producer 185.
Do: formal per-fact comparison for all three arms (κ, agreement, McNemar on discordant pairs) incl.
RAND-DIR from `results/i7/stage1_v2.json` and preservation per fact if available; explain any
preservation gap; then a **final I7 verdict** across rounds 1–6 with the claims table updated (incl. I7c
WRONG-SUBJ fix and the absent-fact audit). Update I7-QC.md. Commit, or leave the changes uncommitted if the sandbox blocks it.
