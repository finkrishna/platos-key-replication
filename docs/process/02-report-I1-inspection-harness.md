# I1 inspection harness

**Status:** AGENT_COMPLETE

**Branch:** `interp/i1-inspection-harness` (not pushed)

## Summary

The harness scores where a retained fact is readable and where it can be edited, on the two cached Qwen models, inference only. Both models were loaded with `local_files_only=True` at the pinned revisions. Analysis ran in fp16 on MPS. Integrated gradients ran in fp32 on MPS because fp16 attributions were nonfinite. No CPU fallback was required.

Probe set: 230 items, 6 relations, 0 dropped at tokenization. Unique subjects split 71 fit / 31 test (`data/split.json`, seed 0). I1 scores every retained item, not the fit split.

Retained (greedy next token equals the answer's first token): **137 / 230** for Qwen2.5-0.5B and **162 / 230** for Qwen2.5-1.5B-Instruct.

Subject swap at its peak layer beats all three controls by more than 20 percentage points on both models. The pooled peak is decoder layer **3** (depth 0.167 on the 0.5B, 0.143 on the 1.5B). That curve is the self-swap ceiling for I2.

Integrated gradients did **not** converge at 32 steps from a zero baseline. `results.json` records the Spearman numbers and states that they are not evidence of agreement.

Every model number below is taken from `results/i1/results.json` written by the second official run. The first run matched every field except `runtime_sec`.

## Files changed

- `.gitignore` — one line, `.venv-interp/`
- `interp/requirements.txt` — pinned freeze (torch 2.15.0, transformers 5.24.1, captum 0.9.0, matplotlib 3.11.2, numpy 2.4.6)
- `interp/hooks.py`, `logit_lens.py`, `causal_trace.py`, `subject_swap.py`, `attribution.py`, `plotting.py`, `probes.py`, `stats.py`, `run_all.py`, `test_hooks.py`
- `data/probes.jsonl`, `data/split.json`
- `results/i1/results.json`, `results/i1/summary.md`
- `results/i1/logit_lens_qwen2.5-0.5b.png`, `results/i1/logit_lens_qwen2.5-1.5b-instruct.png`
- `results/i1/trace_qwen2.5-0.5b.png`, `results/i1/trace_qwen2.5-1.5b-instruct.png`
- `docs/process/02-report-I1-inspection-harness.md`

`.venv-interp/` is gitignored and was not committed. No files outside the allowed paths were edited.

## Commands and results

Environment: Homebrew Python 3.11.15, macOS arm64, MPS. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` were set. Models were not downloaded.

Hook test, before the official runs:

```text
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-interp/bin/python interp/test_hooks.py
```

Result: `test_hooks passed`. On Qwen2.5-0.5B, fp16, `mps:0`: max abs logit diff **0.0**, zero-last-token max abs diff **17.859375**, 24 layers. The same figures are in `results.json` for that model. The 1.5B round-trip in `results.json` is also 0.0, with zero-last-token diff 19.84375, 28 layers, fp16, `mps:0`.

Timing slice (not the I1 result). `--limit 8` keeps only the first eight retained items, all `company_hq_country`, so the cross-relation control has an empty pool and the swap pair count is 0:

```text
PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-interp/bin/python interp/run_all.py --limit 8 \
  --data-dir /tmp/i1-time-data --out-dir /tmp/i1-time-out
```

Wall clock about 112 seconds. Recorded `runtime_sec`: 30.5 (0.5B) and 74.8 (1.5B). Those files are under `/tmp` and are not the official artifacts.

Official command, run in the foreground twice from the repo root:

```text
PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-interp/bin/python interp/run_all.py
```

Both processes exited 0 and wrote `results/i1/results.json` plus the four plots. Second-run `runtime_sec`: **961.11** (0.5B) and **2467.73** (1.5B). First-run `runtime_sec`, from the copy of that file before the second run overwrote it: **951.43** and **2480.84**.

## Evidence

| Criterion | Result |
| --- | --- |
| AC1 | Pass. Round-trip max abs logit diff 0.0 on both models, fp16 MPS, which is ≤ 1e-3. Zeroing the last residual token changes logits (17.86 and 19.84), so the hook is live. |
| AC2 | Pass. 137 retained on the 0.5B (≥ 120) and 162 on the 1.5B (≥ 150). Counts below. No extra items were added to clear the bar. |
| AC3 | Pass. Logit-lens and causal-trace plots exist for both models. `run_all.py` draws them from the arrays it writes into `results.json`. The pictures match those arrays: rank stays poor until late layers, answer probability rises at the end, and the trace is bright on early subject tokens and on the late last token. Last-layer lens probability matches the model probability (max abs diff 5.04e-5 on the 0.5B and 2.56e-6 on the 1.5B). |
| AC4 | Pass. At the pooled peak layer, subject swap beats each control by ≥ 0.20 on both models. See the table below. |
| AC5 | Reported. n = 137 and 162, all Spearman values defined. Mean absolute convergence delta exceeds the mean absolute logit gap on both models, so the recorded agreement is "No agreement claim." Spearman is stored and is not treated as evidence. |
| AC6 | Pass. A field-by-field compare of the two `results.json` files found **0** differences outside `runtime_sec`. Stated tolerance for probabilities, ranks, rates, correlations, seeds, and counts: exact equality. Runtimes are excluded; they differed by about 10–13 seconds. |
| AC7 | Pass. Edits stayed in `interp/**`, `results/i1/**`, this report, and one `.gitignore` line. Loads used `local_files_only=True` and the pinned revisions. Commits are only on `interp/i1-inspection-harness`. Nothing was pushed. |

### Retained by relation

| Relation | 0.5B | 1.5B-Instruct |
| --- | ---: | ---: |
| company_hq_country | 32 | 32 |
| company_sector | 26 | 22 |
| country_capital | 16 | 34 |
| country_central_bank | 13 | 22 |
| country_currency | 33 | 28 |
| country_exchange_city | 17 | 24 |
| **Total** | **137** | **162** |

### Subject swap (pooled, 600 pairs per model, cap 100 per relation)

Depth fraction is `(layer_index + 1) / n_layers`. Success counts are the integer fields in `results.json`.

| Model | Peak layer | Depth | Main | Cross-relation | Random same norm | Non-subject token | Beats each by ≥ 0.20 |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | 3 (only) | 0.1667 | 502/600 = 0.8367 | 16/600 = 0.0267 | 4/600 = 0.0067 | 11/600 = 0.0183 | yes (margins 0.810, 0.830, 0.818) |
| Qwen2.5-1.5B-Instruct | 3 (only) | 0.1429 | 547/600 = 0.9117 | 48/600 = 0.0800 | 8/600 = 0.0133 | 7/600 = 0.0117 | yes (margins 0.832, 0.898, 0.900) |

Same-answer ordered pairs excluded before the cap: 198 (0.5B) and 266 (1.5B). The rate is still high on nearby early layers (0.5B layer 2 is 0.835; 1.5B layer 4 is 0.907) and falls to 0 at the final layer on both models. Per-relation peaks are in `subject_swap.by_relation`. The weakest pooled-style cell is 0.5B `company_sector`, whose own peak is layer 3 at 0.59.

### Logit lens and causal trace

Embedding noise is one Gaussian draw per item, σ = 3 × the population standard deviation of `embed_tokens.weight`.

| Model | Embedding std | σ | Mean clean P | Mean corrupt P |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 0.015613 | 0.046838 | 0.3376 | 0.00778 |
| 1.5B-Instruct | 0.026090 | 0.078269 | 0.3608 | 0.02390 |

Logit lens, median over retained items: the answer token is not readable early. On the 0.5B, median rank is 60560 at layer 0 and **1** at layers 21 and 23; median probability is 0.167 at layer 21 and **0.297** at layer 23. On the 1.5B, median rank reaches 1 at layer 24, where median probability peaks at **0.804**, then the final layer (27) has median probability **0.284**.

Causal trace, mean restored P(answer). Restoring an early **subject** residual recovers the answer. Restoring the **last** token does so only in late layers, which is the output site after the fact has already moved.

| Model | Subject-last peak | P at that cell | Indirect effect | Heatmap max cell |
| --- | --- | ---: | ---: | --- |
| 0.5B | layer 3 | 0.296 | 0.864 | layer 21, last token, P 0.360 |
| 1.5B-Instruct | layer 11 | 0.350 | 1.079 | layer 24, last token, P 0.378 |

Indirect effect is `(P_restored - P_corrupt) / (P_clean - P_corrupt)`. It can exceed 1 when the restored probability exceeds the clean probability. On the 0.5B the subject-last indirect effect is already 0.793 at layer 0 and 0.864 at layer 3. On the 1.5B it stays near 1 from layer 1 through the mid-network (1.037 at layer 3, 1.079 at layer 11) and is about 0 at the final layer.

MLP-only restore is strongest at layer 0 on the subject-last token (mean P 0.278 on the 0.5B, 0.233 on the 1.5B). Attention-only restore is weak on the 0.5B (max cell 0.048, layer 21, last token) and early on the 1.5B (max cell 0.322, layer 0, subject-last).

### Integrated gradients

Captum `IntegratedGradients`, zero baseline, 32 steps, token score = sum of absolute attributions. Compared with causal-tracing token importance (max restored probability over layers). Computed in fp32; the rest of each run stayed fp16.

| Model | n | Mean Spearman | Median Spearman | Mean \|delta\| | Max \|delta\| | Mean \|logit gap\| | IG last-subject strict first | Trace last-subject strict first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 137 | −0.262 | −0.273 | 38.62 | 473.7 | 18.78 | 0.124 | 0.423 |
| 1.5B-Instruct | 162 | −0.372 | −0.433 | 108.12 | 1128.0 | 21.11 | 0.025 | 0.586 |

**IG does not support an agreement claim.** On both models the mean absolute convergence delta is larger than the mean absolute logit gap, so the 32-step integral from the zero embedding is not accurate. The Spearman values and the IG first-place rates are recorded in `results.json` and are not used as evidence.

## Limitations

- The scored target is the first token of the answer string, as specified. Many of those tokens are only prefixes (`Ren` for Renminbi, `Canadian` for Canadian dollar, `Bank` for several central banks, `United` for United States). A greedy "hit" is not proof the model would finish the full name. Pairs that share an answer token, or the same answer text ignoring case, are excluded from the swap (198 and 266 ordered pairs).
- Currency names were chosen from a fixed list by the rule stored in `results.json`: keep the name whose first token matches the most models, then the shorter name, then the greater Unicode string. France is `euro` and Germany is `Euro` because those were the tokens actually predicted. Case-only pairs are excluded from swaps.
- Both models used plain completion prompts. The instruct model was not given its chat template.
- Causal tracing uses one noise sample per item. Swap uses at most 100 pairs per relation. The random-vector seeds are fixed from the run seed.
- MPS fp16 is the analysis dtype. The two official runs matched exactly on this machine; that is the measured reproducibility, not a claim that MPS is deterministic in general.
- The early swap peak (about 14–17% of depth) is what these prompts and this pair cap produced. It is the ceiling I2 should use. It is earlier than the 22–38% band cited for other models in the task brief.
- Final-layer swap success is 0 because the patch replaces the residual after the last layer has already written the answer into the last token. That is expected, not a failed control.

## Questions

- I2's self-swap ceiling is `subject_swap.by_layer` in `results.json`. The pooled peak is layer index 3 on both models. Per-relation peaks differ (several 0.5B relations peak at layer 1). Which site should I2 patch?
- Should a later task rescore with the full answer string, or keep first-token scoring so the ceiling stays comparable to this file?

## Erratum (I2, 2026-11-30)

I1-QC (PASS-WITH-FIXES) qualifies two claims in this report.

**Pooled peak is a calibration reference, not a universal ceiling (I1-QC Sev2).** The sentence that the pooled peak "is the self-swap ceiling for I2" overstates it. That peak is a descriptive reference for this retained set, pair cap, prompt, first-token metric, and within-model intervention. It is not an upper bound on a different I2 intervention, and I1 computed the curve on every retained item rather than holding out the test subjects. I2 selects its site on a validation slice of the fit subjects and evaluates once on the I1 test subjects. Treat the I1 pooled peak as a comparable-condition calibration baseline only. Single-token pairs at the I1 peak are much stronger (about 98%) than multi-token pairs; I2 reports those strata separately.

**Runtime figures are run-log observations (I1-QC Sev3).** The wall-clock and `runtime_sec` numbers in the Commands section, the 10–13 second two-run difference, and the external 22–38% comparison band are not fields in `results/i1/results.json`. They are run-log observations. The statement that every model number is taken from `results.json` applies to the analysis metrics, not those timings.
