# I5 fresh-clone QC report

**Verdict: PASS-WITH-FIXES**

The package additions and result verifier are portable and the fresh-clone results check passes. The README still needs several wording corrections before publication, and the model test suite could not be validated in this offline environment because its dependencies were unavailable. No README or producer files were changed.

## Scope and changes reviewed

- Added the I34 QC report, the other two QC reports not represented in the process index, the four saved Phase B summaries, and all seven QC harnesses.
- Adapted harness paths to the repository root (`Path(__file__).resolve().parents[1]`) and outputs to `QC_OUTPUT_DIR` (default `./qc_out`, ignored by Git). `UPSTREAM_RUN_H60` is an optional path for the Phase A upstream comparison.
- Extended `scripts/verify_results.py` to check the article's three rounded Cohen's κ values against `results/qc/i34-qc-step7-batch1.json`.
- Updated `docs/process/index.md`; scrubbed copied QC reports for local paths, usernames, email addresses and token-like strings.

## Fresh-clone check

Cloned the committed repository to a new temporary directory. With `HF_HUB_OFFLINE=1` and `HF_HOME` pointing to an empty directory, `python3 scripts/verify_results.py` completed with **28 PASS, 0 EXTERNAL, 0 FAIL**. The κ check reads the saved batch-1 agreement values: FULL .954, BARE-D .901 and SELF-BARE 1.000, rounded in the article to .95, .90 and 1.0.

A fresh venv was created, but installing `requirements.txt` was not feasible: package-index DNS resolution failed. The specified fallback interpreter (`OWE-grok/.venv-interp/bin/python`) has no `pytest` module. The available system Python has pytest but not `transformers`; `pytest interp` therefore failed during collection in `test_i3.py` and `test_i4.py` with `ModuleNotFoundError: transformers`. This does not establish that model tests skip cleanly. HF offline mode and the empty HF directory were set for the clone test invocation; no model cache was available.

## README audit

The numeric claims covered by `verify_results.py` all passed, including probe and subject counts, fit size, transfer and ceiling rates, controls, B-lex rates and gaps, I4 recovery rates and intervals, preservation, absent facts, McNemar result, split correction, leak diagnostics, SmolLM2 edit collapse, and the three κ values. The script reports exact values and the quoted rounding. The κ result is based on only the first 100 test facts and compares CPU fp32 against producer MPS fp16; it is not a general estimate of backend agreement.

The README's final note currently says κ is absent from `results/`. It is now stale: the saved QC summary is shipped in `results/qc/` and the verifier checks it. Suggested wording: “Producer statistics trace to `results/*/results.json`. The cross-backend κ checks trace to `results/qc/i34-qc-step7-batch1.json`. The process record is in `docs/process/`.”

Suggested wording changes (not applied):

- “It does nothing when the donor doesn't know the fact” overstates the evidence. The observed 4/100 versus 1/100 difference has McNemar p=0.38 on one selected sample. Suggested: “We did not detect a difference on the 100 both-wrong facts (4/100 vs 1/100; p=0.38), but this small comparison is inconclusive.”
- “Transfer was still rising at our largest fitting set” is not one of the verifier's explicit checks. Either add a saved-data check for the fit-size curve or identify the plot/result supporting the trend.
- “which suggests different models organise entities in nearly the same shape” may sound broader than the tested pair and selected representation. Suggested: “which is consistent with substantial geometric alignment in this tested model pair.”
- “the key is mostly identity” and “the unit of transfer looks like the donor's representation of the entity” are interpretations. The text already says the identity/knowledge question is formally inconclusive; keep that caveat adjacent to the stronger summary bullets and describe these as consistent with the controls, not established causal decomposition.
- “It also damages the model” should specify the tested preservation behavior and test sample, or be softened to “showed lower preservation in this evaluation.”
- “the same artifact was independently documented” is stronger than this repo's reproduced evidence. If retained, distinguish the linked external report from this replication's independent verification.
- “one machine (Apple M4; MPS fp16)” in Limits should note that independent QC was CPU fp32, with only selected test-batch agreement; the adjacent paragraph does so, but the limits list alone can be read as covering every result.

Several implementation and process figures (hardware, timings, model revisions, protocol choices) are sourced from `scripts/reproduce.md` and process reports rather than the numeric verifier. The README should avoid implying that every contextual number is recomputed by `verify_results.py`.

## Reproduce command plausibility

The documented entrypoints exist and accept the documented `--smoke` flags for I2b, I3 and I4. I1, I2b, I3 and I4d command names match their parser entrypoints. I3 consumes I2b results and cache; I4d consumes I4 results/cache, as the reproduction note states. CounterFact download is required before I4. `pytest interp` is the documented suite command but cannot be validated in this environment as above. Reproduction requires pinned model downloads, so offline mode is appropriate only for the results verifier and tests that do not load models.

## Hygiene and commit

Repository hygiene scan (personal filesystem paths, usernames, temporary paths, email addresses and token patterns): zero hits. QC outputs are ignored at `qc_out/`. The requested additions were committed as `f969462` (`Add independent I34 QC artifacts and verify kappa`). A pre-existing modification to `REVIEWER-NOTE.md` was left untouched and excluded from the commit.
