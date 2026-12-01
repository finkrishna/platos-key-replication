# I1-QC: Independent review of the I1 inspection harness

**Owner:** Codex (independent QC; did not produce I1) · **PM:** Claude
**Start condition:** `docs/process/02-report-I1-inspection-harness.md` exists with status `AGENT_COMPLETE` or `PARTIAL`.
**Worktree:** `<qc-worktree>`, branch `interp/i1-qc`, at I1 head `8184933`.

## Objective

Decide whether I1's numbers are real, reproducible and correctly interpreted, before Step 2 (I2)
builds on them. Read-only on producer code; write only your report.

## Checks

1. **Reproduce:** create your own `.venv-qc/` (Homebrew Python 3.11) from `interp/requirements.txt`,
   with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. The full run takes about 57 minutes. At minimum,
   reproduce the full 0.5B results (about 16 minutes) with `--out-dir`/`--data-dir` pointed at a
   scratch folder, so the committed files stay untouched. Then diff against the committed
   `results/i1/results.json` and state the tolerance. Reproduce the 1.5B fully if time allows;
   otherwise reproduce its retained-probe filter and say what you did not reproduce.
2. **Hook correctness:** read `interp/hooks.py`. Confirm it patches the residual stream (decoder
   layer output) at the intended token position and layer index, with no off-by-one between
   "layer L" in plots and the module index. Rerun the round-trip test.
3. **Probe quality:** sample 30 probes. Are the answers correct public facts, and is the scored
   token the answer's first token with the leading space handled? Is the subject split leak-free
   (no subject in both fit and test)?
4. **Controls:** confirm the subject-swap controls (a)–(c) are implemented as described, and that
   "success" means B's greedy answer becomes A's answer (not just "changes").
5. **Causal tracing:** confirm σ, the restoration logic and the averaging. Check that the
   corrupted baseline probability is actually low.
6. **Attribution:** IG baseline, steps, convergence delta, and that the token alignment between IG
   and tracing is correct.
7. **PM questions (answer with evidence, small read-only experiments allowed):**
   - (a) The IG deltas (mean |delta| greater than the logit gap) suggest the zero-embedding baseline
     is degenerate, possibly because RMSNorm blows up gradients near zero input. Is this a
     baseline or implementation problem rather than a real "IG disagrees" finding? Try 2–3
     items with a pad/BOS-embedding baseline and 128+ steps, and report the deltas.
   - (b) The subject swap peaks at layer 3 of 24/28 (84–91% success). At such early layers, is
     the swap mostly swapping token identity? Break swap success down by subject token count
     (1 vs 2–3 tokens), using existing per-item data if it is stored. For multi-token subjects,
     check whether the early peak holds.
   - (c) For the 1.5B, the causal-trace subject-last peak is layer 11, but the swap peak is
     layer 3. Is that consistent, or does it point to a bug?
8. **Claims:** every number in `docs/process/02-report-I1-inspection-harness.md` must appear in
   `results.json`. Flag any overclaim.

## Deliverable

`docs/process/04-report-I1-QC.md`: verdict (`PASS` / `PASS-WITH-FIXES` / `FAIL`), findings by severity
(Sev1 wrong result, Sev2 misleading, Sev3 minor) with file:line and a reproduction for each,
reproduction diff, and a recommendation on whether I2 can rely on the self-swap curve.
Don't fix producer code. Commit only your report on the QC branch, and don't push.
