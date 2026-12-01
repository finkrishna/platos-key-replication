# I4d: Adversarial controls on all TEST batches, plus a donor-knows-nothing sample (smol → q15)

**Owner:** Grok · **QC:** Codex (spot check) · **PM:** Claude · **Branch:** `interp/i3-identity`
**Status:** ASSIGNED 2026-12-01

## Why

Codex Phase B (`docs/reports/I34-QC.md` on `interp/i3-qc`, a028a88+; harness `qc/i34_adversarial.py`)
ran two new controls on TEST batch 1 only (CPU fp32, λ = 2):

| arm | all | dark (72) | absent (28) |
|---|---|---|---|
| FULL | 33 | 28 | 5 |
| SHUF | 6 | 6 | 0 |
| RAND-DIR (random direction per fact and layer, same norm as FULL's residual gap) | 14 | 13 | 1 |
| WRONG-SUBJ-DONOR (donor full-prompt states for a different subject, same relation) | 16 | 15 | 1 |

These now drive the article's framing. They need all three batches, and the third control
(DONOR-KNOWS-NOTHING) was impossible on these batches by construction.

## What to do (MPS fp16 Qwen recipient, as in I4c; same splits, λ = 2, edit band, everything frozen)

1. Implement RAND-DIR and WRONG-SUBJ-DONOR as Codex defined them. **Read `qc/i34_adversarial.py` in
   `<qc-worktree>`** and match its definitions exactly: norm matching per fact and per
   layer; a relation-preserving subject derangement with no fixed points, seeded. Run them on all three
   TEST batches. Fix and record the random seeds before running.
2. **DONOR-KNOWS-NOTHING:** draw a new sample of up to 100 facts that BOTH models get wrong, with
   subjects disjoint from VAL/TEST/fit/preservation. Run FULL and SHUF on it, with the same edit
   settings. Answer: does FULL beat SHUF when the donor doesn't know the answer? Report dark/absent
   splits by recipient rank, as for TEST.
3. Pool across the three batches: exact McNemar FULL vs each control, and each control vs SHUF; paired
   stratified bootstrap for FULL − RAND-DIR, FULL − WRONG-SUBJ and BARE-D − RAND-DIR. Report all
   strata (dark, absent, `before` non-empty) and preservation for each arm.
4. These are **post-hoc controls added after QC**. Label them so; don't alter the pre-registered I4c
   reading. Add an "I4d" section to `docs/process/22-report-I4-imprint-identity.md`, and keep the arrays in
   `results.json` under `i4d`.

Memory: peak ≤ 8 GB, one model at a time, checkpoint per arm per batch. Foreground. Commit when done.
