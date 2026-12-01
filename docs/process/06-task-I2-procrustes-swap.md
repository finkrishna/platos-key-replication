# I2: Cross-model key transfer (orthogonal Procrustes plus one scale)

**Owner:** Grok (producer) · **QC:** Codex (later task I2-QC) · **PM:** Claude
**Branch / worktree:** `interp/i2-procrustes` in `<repo>` (contains I1 and I1-QC)
**Status:** ASSIGNED 2026-11-30. I1 is PM-accepted with I1-QC's PASS-WITH-FIXES findings carried into this brief.

## Question

Can model B use model A's "key" for a fact (the residual at A's last subject token) after a
closed-form rotation plus one scale, with no training? And is that transfer **more than subject
token identity / shared vocabulary**? I1-QC showed that single-token subject swaps reach about 98% at
early layers. Identity explains much of I1's curve, so this task must separate the two.

## Models (all local, pinned, `local_files_only=True`; no other downloads)

| Short name | Repo @ revision | Note |
|---|---|---|
| q05 | `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` | base |
| q15 | `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323` | base, new |
| q15i | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | instruct |
| q3 | `Qwen/Qwen3-1.7B` @ snapshot in cache (record the sha) | check the config; record whether it is base or post-trained |
| smol | `HuggingFaceTB/SmolLM2-1.7B` @ `effd688a12921b4cc83e3312b6feb579f70f9c71` | base, own 49k tokenizer, different family and data |

## Pairs (both directions each)

- **P1:** q05 ↔ q15 (same family and vocabulary, both base). This is the easy case.
- **P1b:** q15 ↔ q3 (same vocabulary, different generation and training run).
- **P2: q15 ↔ smol. The decisive pair:** a different tokenizer and family, so shared vocabulary
  can't explain transfer.
- Optional, only if time allows: q15 ↔ q15i (the base vs instruct effect).

## Protocol

1. **Probes:** reuse `data/probes.jsonl` (same templates). Re-tokenize per model; the
   subject's last-token position and the answer's first token are per model. Retain items that
   **both** models of a pair answer correctly (greedy first token), per pair. Report the retained
   counts by relation and by subject token count, per model.
2. **Split:** reuse I1's subject split (`data/split.json`). Carve a validation slice from
   the **fit** subjects (state the rule and seed). Fit maps on fit-minus-validation, **select
   layers on validation only**, and evaluate **once** on test subjects. Don't use I1's pooled peak
   to choose the test site (I1-QC Sev2).
3. **Keys:** the residual (decoder-layer output) at the last subject token, at layer l_A in A and
   l_B in B. Grid: about 10 evenly spaced indices per model, including 0. Cache all layers'
   keys with one forward pass per prompt. Batch everything.
4. **Map:** center Z_A and Z_B with fit means. R = UVᵀ from the thin SVD of Z_Bᵀ Z_A (handles
   d_A ≠ d_B). s = ‖Z̃_B‖_F / ‖Z̃_A‖_F. Mapped key = s·R·(z_A − μ_A) + μ_B.
5. **Swap:** B's prompt about subject Y (same relation, different answer); overwrite B's last
   subject token at l_B with the mapped key of A's subject X. Success = B's greedy next token
   equals **B's** first token of X's answer. Exclude pairs where X and Y share an answer (in
   B's tokenization, or by case-insensitive string). Up to 100 pairs per relation, seeded.
6. **Ceiling (recompute, don't reuse I1):** B's own self-swap (B's clean key for X, from B's
   own prompt) on **the same test pairs** at the same l_B. Report rotation ÷ self-swap.

## Baselines and controls

- C1 random orthogonal map (same s); C2 Procrustes fit on shuffled X↔X' pairs; C3 random vector
  with the mapped key's norm.
- **B-lex (identity baseline, key):** B's own layer-l_B state at the last subject token of a
  **bare-subject prompt** (the subject alone, with the same leading-space convention, no relation
  context). If B-lex ≈ self-swap ≈ rotation, transfer is identity rather than a relation-bearing
  key. Report it at every l_B.
- **B-emb (P1 and P1b only):** a Procrustes map fit on the input-embedding rows of the fit
  subjects' last tokens. No forward passes; applied to the l_A key.

## Reporting (all numbers from `results/i2/results.json`)

- For each directional pair: a heatmap of validation transfer over (l_A, l_B); the selected
  (l_A, l_B); and **test** results at that cell for rotation, self-swap ceiling, B-lex, B-emb
  where applicable, and C1–C3, with counts and Wilson 95% CIs.
- **Stratified** by subject token count in A and in B (single vs multi), and by relation.
- Depth curve on test: best-over-l_A rotation vs self-swap vs B-lex, as a function of l_B.
- **Rank:** at the selected cell, refit on the top-k principal components (k = 16, 64, 256,
  full) and report test transfer.
- **Dark memories:** items in the test subjects that B gets wrong and A gets right (B can be
  wrong while still in the probe set). Patch B's own prompt for X with A's mapped key for X.
  Report the count recovered / eligible. Also report the same with B-lex and C3 as controls.
- Layers named as "index i (block i+1), depth (i+1)/n".
- Runtimes and any number not in `results.json` must be labeled as a run-log observation
  (I1-QC Sev3).

## Pre-registered reading (state which one holds; don't move the thresholds)

- **Shared key:** on P2 (either direction), rotation on test ≥ 40% of the self-swap ceiling, ≥ 10
  pp above B-lex at the same cell, and every control ≤ 5%. It must hold for the multi-token
  stratum too, if n ≥ 30.
- **Identity or vocabulary only:** P1/P1b pass, but P2 is ≤ 2× its best control, or the rotation
  is within 10 pp of B-lex.
- **Null:** nothing beats controls by ≥ 10 pp.
Anything in between is reported as mixed, with the numbers.

## Deliverables

`interp/procrustes.py`, `interp/run_i2.py` (one command, seeded, reproducible), tests for the map
(R orthogonal to 1e-5; on synthetic data with a known rotation, the method recovers it), `results/i2/results.json`,
`results/i2/summary.md`, plots in `results/i2/`, and `docs/process/07-report-I2-procrustes-swap.md` (status,
commands, evidence table against this brief, key numbers, which pre-registered reading holds,
limitations, questions). Also add a short **erratum note at the end of**
`docs/process/02-report-I1-inspection-harness.md` covering I1-QC Sev2/Sev3 (pooled peak = calibration reference, not a
universal ceiling; runtime figures are log observations).

## Allowed / off-limits

- **Allowed:** `interp/**` (new files; existing I1 modules may be extended without changing I1
  behaviour), `results/i2/**`, `docs/process/07-report-I2-procrustes-swap.md`, an appended erratum in
  `docs/process/02-report-I1-inspection-harness.md`.
- **Off-limits:** `results/i1/**`, `docs/tasks/**`, `docs/process/04-report-I1-QC.md`, everything outside
  `interp/`, and the main OWE checkout. No downloads.

## Constraints

- Inference only. Use fp16 on MPS for forwards; compute the SVD and maps in fp32 or fp64.
- **Run long jobs in the foreground** (your CLI kills background waits at 600s). Time one pair
  first, estimate the total, and keep the full run under about 3 hours. If it would take longer,
  shrink the layer grid first, never the test set, and say so.
- Never fabricate numbers. Report PARTIAL or BLOCKED honestly.

## Completion protocol

Commit on `interp/i2-procrustes` only; don't push. Write the report with status `AGENT_COMPLETE` /
`PARTIAL` / `BLOCKED`, then stop.
