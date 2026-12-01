# I2b: Scaled-fit cross-model key transfer, with a learning curve

**Owner:** Grok (producer) · **QC:** Codex (I2b-QC) · **PM:** Claude
**Branch / worktree:** `interp/i2b-scaled` in `<repo>` (contains I2 and I2-QC)
**Status:** ASSIGNED 2026-11-30

## Why

I2's reading was "mixed", but its maps were fit on only 57–90 keys in 896–2048 dimensions. The
Plato's Key paper fit on up to about 5,000 facts. With n ≪ d, the rotation is only determined on an
≤ n−1-dimensional subspace. I2-QC (`docs/process/09-report-I2-QC.md`) audited the map as correct, found it
plausible that I2 is underpowered, and could not run the learning curve. This task answers one
question: **does cross-model transfer rise when the fit set grows, and does it then clear the
pre-registered bar?** I2's code (`interp/procrustes.py`, `interp/run_i2.py`) is reused and extended,
not rewritten.

## 1. Probe expansion (`data/probes_v2.jsonl`, plus a builder script)

- **Subjects:** about 700–1,000 distinct subject strings, for example nearly all ~190 sovereign
  countries, plus 500–800 well-known listed companies and banks worldwide (including Indian
  ones). Keep I1's 6 relations.
- **Templates:** 3 paraphrase templates per relation (the I1 template plus 2 new ones). The subject
  must sit right before the relation's continuation, as in I1.
- **Answers:** uncontroversial public facts only. If unsure, leave the answer blank. A blank-answer
  item still serves as a **fit-only key** (fitting needs paired states, not correct answers), but
  never as a test item. Record `answer_confidence`.
- Keep I1's 230 items as a subset, with the same ids.
- **Subject split (new file `data/split_v2.json`, seed 0):** ≥ 200 test subjects,
  ≥ 150 validation subjects, the rest fit. **I1's 31 test subjects must stay in test**, and none
  of I1/I2's fit or validation subjects may move to test. Disjoint, and checked by an assertion.

## 2. Fit keys

- The **default fit set** is every (fit subject × template × relation) item that tokenizes for
  both models, regardless of correctness. Target n_map_fit ≥ 1,000 per pair, and report the
  actual n.
- The **ablation** fits only on items both models answer correctly.

## 3. Pairs

P1 q05→q15 and q15→q05; **P2 q15→smol and smol→q15 (decisive)**; Popt q15→q15i (positive
control). Skip P1b. Models and revisions are exactly as in I2.

## 4. Protocol (pre-registered; fixed before any test look)

1. Layer grid: 8 indices per model, including 0. Cache keys for every layer from one forward
   pass per prompt.
2. **Cell selection on validation only**, using the full-n default map. Validation pairs: up to
   60 per relation per template-1, seeded.
3. **Learning curve at the selected cell:** nested fit subsets n = 15, 30, 45, 100, 250, 500, 1000,
   max (truncate to what exists), deterministic and seeded. Report **validation** transfer at
   each n (that's the curve), plus test transfer at max n only.
4. **Test is evaluated once**, at the selected cell and max n: rotation, self-swap, B-lex, B-emb
   (P1 only), C1–C3, with the same pairs for every condition. Depth curves come from
   **validation** only (I2-QC Medium).
5. Uncertainty: report pair-level Wilson CIs **and** a subject-clustered bootstrap CI (1,000
   resamples of test subjects) for the rotation rate and for rotation − B-lex (I2-QC Low).
6. Stratify the test results by A/B subject token count (single vs multi) and by relation.
7. Correct-only ablation: refit at the selected cell on correct-only fit keys and report test.
   This is secondary; label it as such.

## 5. Pre-registered reading (I2's thresholds, unchanged)

The shared-key bar on P2 (either direction): test rotation ≥ 40% of self-swap, ≥ 10 pp above
B-lex (the clustered-bootstrap lower bound on rotation − B-lex > 0), and controls ≤ 5%. It must
also hold for the multi-token stratum if n ≥ 30.
Also report, as a separate label, whether **"transfer rises with n"** holds: validation transfer at
max n exceeds the n = 90 point by ≥ 10 pp. If it's still rising at max n, say "unsaturated".

## Deliverables

`interp/run_i2b.py` (one command; `--smoke` mode), `data/probes_v2.jsonl`,
`data/split_v2.json`, the builder script, `results/i2b/results.json` (also **save the
key caches** to `results/i2b/cache/` as fp16 `.npz`, git-ignored, so QC can rerun the curve
without inference), `results/i2b/summary.md`, plots (learning curves, validation heatmaps, validation
depth), and `docs/process/11-report-I2b-scaled-fit.md` (status, commands, evidence table, key numbers,
readings, limitations). Run-log numbers must be labelled as such.

## Allowed / off-limits

- **Allowed:** `interp/**`, `results/i2b/**`, `docs/process/11-report-I2b-scaled-fit.md`, and one
  `.gitignore` line for `results/i2b/cache/`.
- **Off-limits:** `results/i1/**`, `results/i2/**`, `docs/tasks/**`, other reports, and the main
  OWE checkout. No downloads.

## Constraints

Inference only. MPS fp16 for forwards, fp64 for maps. **Foreground only** for long jobs. Run
`--smoke` first, time it, and keep the full run ≤ 3 h. If it would take longer, cut validation
pairs or the grid, never test, and say so. Never fabricate numbers; report PARTIAL or BLOCKED
honestly. Commit on `interp/i2b-scaled` only, don't push, write the report, and stop.
