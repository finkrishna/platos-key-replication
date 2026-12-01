# I2b independent QC

**Verdict: PASS-WITH-FIXES**

The experiment’s split, cached map refits, validation learning curve, test scoring implementation, B-lex construction, threshold reading, and clustered bootstrap check out. I found one low-severity reporting provenance gap: several dataset counts in the producer report are reproducible from the probe file but are not in `results.json` and are not identified as run-log observations. No model or analysis defect was found.

## Findings by severity

### Low — dataset count claims lack the required provenance

`docs/process/11-report-I2b-scaled-fit.md:71-74` reports 230 retained I1 rows, 1,949 rows per template, 5,028 high-confidence answers, and 819 blanks. These counts reproduce from `data/probes_v2.jsonl`, but `results/i2b/results.json` stores only the overall probe count and hash, not these four breakdowns; the report does not label them as run-log observations. The summary's “all analysis numbers” statement at line 19 therefore overstates the JSON provenance for these counts.

Reproduction: count rows in `probes_v2.jsonl` by `i1_item`, `template`, and `answer_confidence`. I confirmed the reported values. This does not affect the experiment’s fitted maps or conclusions. Add the breakdown to results or label these values as a probe-file audit in the producer report.

### No higher-severity findings

- **Split integrity:** `data/split_v2.json` has disjoint fit/validation/test subject sets (431/150/200); all 31 I1 test subjects remain in test, and no I1 fit subject is in test. Across the q15 cache, all 3,219 fit-map rows belong to fit subjects; no validation or test subject appears in a fit key, in any template. The result's `map_fit_id_order` has 3,219 IDs, all in fit.
- **Probe facts:** I drew 10 nonblank rows per relation using Python `random.Random(20261130)` (60 total). I found 0 clearly wrong or contested answers: observed error rate 0/60. The approximate 95% upper bound is about 5% (rule of three); this is a sample estimate, not a full-dataset fact audit.
- **Cache refit and learning curve:** On cached fp16 keys, q15→smol refits at the selected cell (`l_A=23`, `l_B=10`) reproduce the saved `s` and orthogonality error at n=90, 1,000, and 3,219. `s` matches exactly at printed precision (1.48309935097, 1.00491289737, 1.27194243932); orthogonality errors match exactly at printed precision (9.99e-15, 4.00e-15, 3.89e-15). At n=3,219 the map norms also match (62,432.5466 and 79,410.6056). Refit method is the stored nested prefix order and the centered thin-SVD map in `interp/procrustes.py:50-80`.
- **CPU validation patches:** I recomputed validation transfer at those three n points on SmolLM2 CPU fp32 using the saved q15/smol keys and exact saved validation pairs. Each rate differs from MPS-fp16 `results.json` by one hit out of 264 (0.38 percentage points): CPU 81/264 vs saved 82/264 at n=90; 144/264 vs 143/264 at n=1,000; and 158/264 vs 157/264 at n=3,219. Tolerance: ±1 hit per 264 pairs (±0.38 pp); all three meet it. The small flips are consistent with backend/dtype changes around greedy next-token decision boundaries; cached keys and fitted map are held fixed.
- **CPU test reproduction:** I sampled 200 of the 590 exact producer test pairs with `numpy.default_rng(20261130)`. Compared CPU-fp32 hits to the same indexed pairs in the stored MPS-fp16 hit arrays: rotation 111/200 vs 110/200; self-swap 170 vs 170; B-lex 74 vs 74; C1 7 vs 7; C2 8 vs 8; C3 6 vs 8. Maximum difference is 2 hits (1.0 pp), within the stated subset tolerance of 1.0 pp. This is not a full-set reproduction. Small MPS-fp16/CPU-fp32 drift can change marginal greedy predictions; the cached key matrices and map are unchanged.
- **B-lex and multi-token stratum:** `interp/run_i2.py:141-160` builds a bare-subject prompt while preserving the whitespace immediately before the subject in the clean template, then records the residual at the subject’s final token. `interp/run_i2b.py:227-234` extracts that separate lexical key; `interp/run_i2b.py:758-760` patches the target clean-template prompt with the **source subject’s** lexical key at `l_B`. B-lex is deliberately separate from the clean-template key, which is cached from the relation prompt at `interp/run_i2b.py:223-226`.

  For the decisive q15→smol direction, the A-multi stratum has 301 pairs and B-lex is 0.657807; for smol→q15 it has 298 pairs and B-lex is 0.721477. These match the stored strata in `results.json`. This high rate is plausible because the bare-subject residual retains enough identity information to elicit a fact-associated next token; the baseline is evaluated on the source subject while the clean prompt contains a different target subject. It is a strong identity-conditioned baseline, so the multi-token rotation falling below it reflects a real limitation under the predeclared bar.
- **Thresholds and bootstrap:** `interp/procrustes.py:396-420` implements rotation/self-swap ≥0.40, rotation−B-lex ≥0.10, bootstrap lower bound >0, and controls ≤0.05. The multi stratum is applied at ≥30 pairs. `run_i2b.py:274-335` resamples source subjects and carries all their pairs together. Stored P2 outcomes satisfy the final `not_shared_key` reading: q15→smol passes the overall point bar but fails its multi-token clause; smol→q15 fails its overall gap and lower-bound checks and also fails the multi-token clause.
- **Protocol tests:** `interp/test_i2b_protocol.py` and `interp/test_procrustes.py` both pass in the supplied offline environment.

## Reproduction environment and tolerance

Used `<repo>/.venv-interp/bin/python` with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`; read the supplied fp16 caches under `<repo>/results/i2b/cache/`. CPU patching used the cached SmolLM2 snapshot at fp32. Long-running patch work ran in the foreground. Scratch scripts and Matplotlib cache are under `/tmp/i2bqc/`.

The explicit numerical tolerances were one hit for each 264-pair validation point and two hits (1.0 pp) for the seeded 200-pair test subset. All observed diffs met those limits. Only this QC report was written in the repository; no producer files were changed.
