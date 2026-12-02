# I6-QC: deep independent QC of the relation-swap test (Codex)

**Owner:** Codex (independent QC). **Producer:** Grok. **PM:** Claude.
**Inputs:** `docs/tasks/I6-relation-swap.md` (brief), `docs/reports/I6-relation-swap.md` (report),
`interp/run_i6.py` (or whatever runner the I6 commits added: see `git show 1c70474 f438656 --stat`),
`results/i6/results.json`. Caches under `results/i6/cache` are gitignored; rebuild what you need.
**Allowed writes:** `qc/i6_*.py`, `docs/reports/I6-QC.md`, `results/qc/i6-*.json`. Nothing else.
**Not a superficial check.** Try to break the result. The headline claim is: a key taken from a
*different relation* prompt about the same subject transfers nearly as well as the matched-relation key
and almost never leaks the source answer, so the key is identity-sufficient.

## What to do
1. **Brief compliance.** Every pre-registered rule in the brief vs. what the code does: layer selection on
   VAL only, TEST scored once, exclusions (answer collisions; HIT/LEAK/STAY distinct ids), split hygiene
   (no subject in both fit and VAL/TEST; maps fit on fit split only), reading thresholds.
2. **Mechanics audit.** Is MISMATCHED really taken from a different-relation prompt (inspect 20 random
   trials: print source prompt, target prompt, position patched, token at that position, answers)?
   Is the patched position the last subject token in both prompts? Does the sink-safe newline prefix
   apply on both sides? Any chance MISMATCHED and MATCHED keys are identical tensors (cache key bug)?
   Report the mean cosine and norm ratio between MATCHED and MISMATCHED keys per cell.
3. **Is the test able to fail?** The reading is only meaningful if relation info could show up at all.
   Check: at later source layers (e.g. q15 L23/L27 rows) the gap grows to 0.15–0.18 on VAL. Is the
   test cell's layer early enough that relation info simply hasn't been written to the subject position
   yet? Add one *diagnostic* (labelled post hoc, not a re-reading): TEST at the latest layer pair where
   MATCHED HIT is still ≥ 50%, to show whether MISMATCHED falls behind and LEAK rises there.
4. **Independent recompute.** From the saved per-trial data, recompute every HIT/LEAK/STAY count, the
   ratio, the subject-clustered bootstrap and the Clopper–Pearson bound. Flag any mismatch.
5. **Independent rerun.** Re-run one cross-model TEST cell (q15→smol L23→L10) on CPU fp32 with your own
   implementation of the swap (not importing the producer's swap code). Report per-trial agreement
   (Cohen's κ for MATCHED and MISMATCHED HIT).
6. **Part B (Imprint DONOR-OTHER-REL).** The report says only 28/300 donors are a genuine other
   CounterFact relation; 272 use the template "X is". Assess whether Part B tests what the brief intended.
   Report results on the 28 genuine items separately (with honest small-n caveats). Is "X is" closer to
   BARE-D than to a relation prompt? Does that explain DONOR-OTHER-REL (97) > BARE-D (80)?
7. **Claims audit.** Grade every sentence in the report's readings/summary: SUPPORTED / OVERSTATED /
   UNSUPPORTED, with the evidence.

## Constraints
- 16 GB machine. One model in memory at a time; peak RSS ≤ 12.5 GB (measure in-process with
  `resource.getrusage`); an external watchdog kills python above 13 GB. Use memmaps / checkpoints.
- Do not modify producer files. Do not commit credentials. No network beyond HF cache already present.
- Never use Gemini.

## Deliverable
`docs/reports/I6-QC.md` with: verdict (PASS / PASS-WITH-CAVEATS / FAIL), findings ranked by severity
(Critical / Major / Minor), the recompute table, κ, the step-3 diagnostic, the Part B split, and the
claims grades. Commit on branch `interp/next-qc` and end with `AGENT_COMPLETE` or `BLOCKED`.

## PM addendum (round 2): unblock
Your first pass (be1e5e0) was BLOCKED on two things that exist but you weren't told where:
- **Interpreter with transformers/torch:** `python`
  (transformers 5.24.1, torch 2.15). Use it read-only (don't pip install into it). The earlier I3/I4 QC
  used it the same way. Your own implementation of the swap is still required: you may import HF models,
  not the producer's swap code.
- **Producer trial cache (read-only):** `results/i6/cache/` (eval_*.json,
  *_keys.npz, *_meta.json, part_b*.{json,npz}; 446 MB). Read it there; don't copy it into git.
Now complete steps 2, 4 (bootstrap), 5 (CPU fp32 κ rerun of q15→smol L23→L10, one model loaded at a
time), and the Part B check of whether the `X is` donor state equals the bare-subject state at the
patched position (measure it, and note the map difference). Update `docs/reports/I6-QC.md` in place with
a round-2 section and a final verdict. Keep everything already recorded.
