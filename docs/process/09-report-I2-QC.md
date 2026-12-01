# I2 independent QC

**Verdict: FAIL (QC incomplete; one protocol deviation found).** The source implementation of the Procrustes map and the stored result tables are internally consistent on inspection. I could not independently reproduce the model results or run the required fit-size experiment because this checkout has no `.venv-qc`, the available system Python has no `transformers`, and the local HF cache has tokenizer/config files only (about 11 MB for q15 and 3.2 MB for SmolLM2, without model weights). The weak-transfer versus fit-size hypothesis therefore remains unresolved. Scratch audit artifacts are in `/tmp/i2qc/`.

## Findings

### High — required CPU fp32 reproduction and fit-size experiment could not run

The prescribed environment `.venv-qc` is absent. `python3` is available with NumPy 2.0.2 and PyTorch 2.8.0 but no `transformers` or `matplotlib`; the locally cached model directories contain no weight shards. Thus I could not reproduce the P2 q15→smol selected cell, a P1 direction, or a learning curve at n=15/30/45/max. No inference numbers or fit-size effects are asserted here.

Reproduction: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-qc/bin/python interp/test_procrustes.py` fails immediately because the executable does not exist. The same offline command using `python3` runs the unit test and prints `test_procrustes passed`, but emits NumPy `RuntimeWarning`s for divide-by-zero, overflow and invalid matmul; rerunning with `PYTHONWARNINGS=error` fails at `random_orthogonal` (`interp/procrustes.py:47`). The ordinary run's tested matrices were finite and orthogonal to about 1e-15 in this host Python, so the warnings appear environment/BLAS-specific; confirm with the designated QC environment before treating them as a producer defect. Log: `/tmp/i2qc/test_procrustes.log`.

### Medium — the test set is evaluated repeatedly for the depth curve

`interp/run_i2.py:675-699` evaluates rotation, self-swap and B-lex on the test pairs for each target layer, using `best_la` chosen from validation. The selected-cell test score is also computed earlier at `interp/run_i2.py:602-607`. This does not feed back into selected-cell choice (selection is validation-only), but it conflicts with the task's literal “Test is evaluated once” requirement and gives multiple test-set looks that support depth-curve claims. Keep depth diagnostics on validation, or explicitly pre-register and report the repeated test curve as secondary analysis with the selected-cell endpoint remaining the sole confirmatory test.

Reproduction: inspect `interp/run_i2.py:602-607` and `interp/run_i2.py:675-699`; the loop calls `condition_hits(..., test_pairs, ...)` once for each `l_B` other than the selected cell.

### Low — test result rows are duplicated when forming pair comparisons

`interp/run_i2.py:368-401` builds ordered within-relation pairs from retained test items, then caps each relation at 100 pairs. A test item can therefore appear in many pairs; these are pair-level outcomes, not independent subject-level observations. The report consistently labels the rates as `k/n` pairs, but Wilson intervals and apparent sample sizes should not be read as independent-subject uncertainty. For I2b, report subject-clustered uncertainty (or use non-overlapping source/target pairing) alongside pair-level descriptive rates.

Reproduction: `interp/run_i2.py:384-400`; pair sets and `n_pairs` are recorded in `results/i2/results.json` under each direction's `test_pairs`.

## Map and protocol audit

- **Map correctness:** `interp/procrustes.py:50-81` computes means from the passed fit matrices only, centers both sides, and takes the thin SVD of `B_centered.T @ A_centered`; `R = U @ Vt` is the correct row-matrix orientation for mapping A to B. The one-scale ratio is `||B_centered||F / ||A_centered||F`. `interp/procrustes.py:84-90` applies `s * (z_A - mu_A) @ R.T + mu_B`. The synthetic square/rectangular recovery tests pass under system Python, subject to the warnings above.
- **Patch position and tokenization:** `interp/run_i2.py:173-186` caches each relation key at the final subject-token position from that model's annotated tokenization. `condition_hits` selects the B target item and its own token positions (`interp/run_i2.py:423-431`); `greedy_with_patch` overwrites that position (`interp/run_i2.py:326-348`). The target prompt is B's tokenized prompt and the success target is the source X answer ID as tokenized by B (`interp/run_i2.py:423-428`). This matches the requested B-last-subject-token and B-answer-token definitions.
- **Leakage and selection:** the result JSON has pairwise-disjoint `map_fit_ids`, `val_ids` and `test_ids` in all eight directions; map sizes match `selected.map.n`. The splits are constructed from disjoint subject lists at `interp/run_i2.py:527-532`. Every cell's map is fit on `map_ids`, the selected cell is the validation heatmap argmax (`interp/run_i2.py:567-596`), and the selected-cell test is evaluated after selection. The extra depth-curve test evaluations are the deviation described above.
- **Baselines:** B-lex uses the subject preceded by the whitespace present in the template when available (`interp/run_i2.py:134-163`) and caches the final subject token from B's bare-subject prompt (`interp/run_i2.py:189-205`). Self-swap, B-lex and C1–C3 use the same selected-cell `test_pairs` (`interp/run_i2.py:602-627`). C1 is random orthogonal with fitted scale/means; C2 shuffles fit-side B keys before fitting; C3 draws a same-norm random vector. These definitions are implemented as described.
- **Claims and reading:** selected-cell counts and rates in `docs/process/07-report-I2-procrustes-swap.md` agree with the corresponding `results.json` values in the audited directions. Its runtime statements are explicitly identified as run-log observations and correspond to JSON runtime fields. The `mixed` reading is faithful to the stored thresholds: neither P2 direction meets the 0.40 rotation/self-swap and +0.10 over B-lex shared-key conditions; both multi-token checks fail, while controls stay below 0.05. P1/P1b beat controls by the registered 0.10 margin, but the P2 evidence prevents the “identity or vocabulary only” condition; the null condition also fails. `results.json` stores `reading.label = mixed` and unchanged thresholds. The independent audit is `/tmp/i2qc/result_audit.json`.

## Fit-size hypothesis

The requested learning curve is **not run** because no residual-key tensors are serialized in `results.json`, no standalone key cache is present under `results/i2/` or `interp/`, and model weights plus the inference package are unavailable locally. I cannot say whether transfer continues to rise at the available maximum n. The rank-k results in the producer report do not answer this: their rank truncation is a different intervention, and the fitted maps still use only the original 57–90 fit keys.

Small n relative to d makes the learned rotation underdetermined outside the centered fit-key span (rank at most n−1). That makes a fit-size artifact plausible, but it does not establish that adding subjects will improve transfer: the current method learns a particular minimum-error rotation from the observed cross-covariance, and the unobserved directions may be irrelevant, noisy, or incompatible across models. A controlled learning curve with the same selected layer cell and fixed test pairs is needed before drawing a conclusion. Do not use test scores to select n.

## I2b design recommendation

- Expand to at least **700 distinct fit-eligible subject strings**, targeting **n_map_fit ≥500** after splitting and tokenization; also run a 1,000-fit point if data collection permits. This is a practical first scale-up, not a claim that 500 is statistically sufficient. Measure n against each tested hidden dimension and keep the same fit subjects for all n points through nested subsets.
- Expand the probe inventory to roughly **1,500–2,000 subjects across relations** so fitting can use correctness-independent subject/template keys, including items that fail the answer-token filter. Preserve a separate both-correct set for swap evaluation and prevent subject overlap across fit, validation and test.
- Use at least **150 validation subjects** for cell selection, with validation pair construction fixed in advance. Keep at least **200 untouched test subjects** and evaluate the confirmatory selected cell once. If depth curves are retained, select/plot them on validation or label the test curve as secondary and account for multiple looks.
- Pre-register the learning points `n=15/30/45/100/250/500` (truncate to actual eligible maximum), use deterministic nested fit subsets, and hold layers, pair lists, baselines and scoring fixed across n. Include both P1 q05→q15 and P2 q15→smol. Also compare correctness-filtered versus correctness-independent fit keys as a separate ablation.

## Reproduction and commit status

- Unit test: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=interp python3 interp/test_procrustes.py` → `test_procrustes passed`, with the host NumPy warnings documented above.
- CPU fp32 selected-cell reproductions: **not run**; tolerance cannot be stated because no output was produced. The intended tolerance for I2b should be exact pair-count/rate agreement on the same CPU fp32 artifacts, with logits/token outcomes compared exactly and mapped vectors compared at `atol=1e-5, rtol=1e-5` after fp32 conversion.
- Learning curve: **not run**, for the same dependency/artifact limitation.

