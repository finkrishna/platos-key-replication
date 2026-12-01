# I2b: Scaled-fit cross-model key transfer

**Status:** COMPLETE

**Reading:** `not_shared_key`

**Branch:** `interp/i2b-scaled` (not pushed)

**Owner:** Grok · **QC:** Codex (later) · **PM:** Claude

## Summary

Cross-model transfer rises with the fit-set size. On both decisive directions (Qwen2.5-1.5B ↔ SmolLM2-1.7B) validation transfer at the full fit (n = 3219) exceeds the n = 90 point by more than 10 percentage points. That is the separate pre-registered label **transfer rises with n**.

The shared-key bar does not clear. It requires either P2 direction to pass the I2 thresholds on the single test evaluation, including the multi-token A stratum when that stratum has at least 30 pairs. q15→smol passes the overall point checks and fails the multi-token clause, because multi-token rotation sits below that stratum's own B-lex. smol→q15 misses the overall ≥ 10 pp gap over B-lex and the clustered-bootstrap lower bound, and it also fails the multi-token clause. The reading stored in `results/i2b/results.json` is **not_shared_key**. Failing the bar is the result. Every requested direction finished with status `ok` and `n_map_fit` 3219, which is above the 1,000-key target, so the run status is COMPLETE.

All analysis numbers below are copied from `results/i2b/results.json` (the runner also wrote `results/i2b/summary.md` from that file). Runtimes and the timing-probe estimate are run-log observations.

## Files changed

- `interp/procrustes.py` (nested fit prefixes, clustered bootstrap, curve sizes, rise and saturation helpers, shared-key checks). The I2 map functions are unchanged.
- `interp/run_i2b.py` (one command; `--smoke`)
- `interp/build_probes_v2.py`, `interp/probe_v2_facts.py`
- `data/probes_v2.jsonl`, `data/split_v2.json`
- `interp/test_i2b_protocol.py`
- `results/i2b/results.json`, `results/i2b/summary.md`, learning-curve, validation-heatmap, and validation-depth plots
- `docs/process/11-report-I2b-scaled-fit.md`
- `.gitignore`: one added line, `results/i2b/cache/`

`.venv-interp/` was reused and not committed. Key caches are fp16 `.npz` files under `results/i2b/cache/` and are git-ignored. No downloads. No files outside the allowed paths. `interp/run_i2.py` was imported and not modified.

## Commands

Environment: `.venv-interp` Python 3.11.15, torch 2.15.0, transformers 5.24.1, numpy 2.4.6, matplotlib 3.11.2, macOS arm64, MPS. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Models loaded with `local_files_only=True` at the pinned revisions.

Probe build (no weights):

```text
.venv-interp/bin/python interp/build_probes_v2.py
```

Protocol tests (no weights), re-run after the official experiment:

```text
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-interp/bin/python interp/test_i2b_protocol.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-interp/bin/python interp/test_procrustes.py
```

Both printed passed (`test_i2b_protocol passed`, `test_procrustes passed`).

Smoke, before the official run, wrote under `/tmp/i2b-smoke` and was not committed. The smoke `results.json` still on disk has `status` SMOKE_OK, `smoke` true, one direction (`P1_q05_to_q15`), and run-log `wall_sec` 6.291042166005354. That file is the reuse-cache smoke. Official numbers are only from the non-smoke run.

Official run, from the repo root, foreground:

```text
PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-interp/bin/python interp/run_i2b.py
```

Exit 0. Wrote `results/i2b/results.json` with `status` COMPLETE and `reading.label` `not_shared_key`. Defaults used: seed 0, batch size 8, `n_grid` 8, validation cap 60, test cap 100. The timing probe did not cut the protocol (`protocol_cuts.applied` false).

## Probes and split

`data/probes_v2.jsonl`: 5847 items, 5847 distinct ids, 781 subjects. SHA-256 of the file as stored in results: `3c7a1bf440d821651bc25bd61be449fb89300915d45b114d6716d309d35b01f0`.

| Group | Count |
| --- | ---: |
| Country subjects | 194 (all four country relations) |
| Company subjects | 587 on `company_hq_country`; 586 on `company_sector` |
| Country/company name overlap | 0 |
| I1 items kept with the same ids (`i1_item`) | 230 of 230 |
| Templates per relation | 3 (1949 items each) |
| High-confidence answers | 5028 |
| Blank answers (`answer_confidence` blank) | 819 |

Blank-answer items are fit-only keys. They are not validation or test pairs. The builder copies I1 answers on conflicting `(relation, subject)` rows and leaves an answer blank when the fact was not filled with high confidence.

`data/split_v2.json`, seed 0, numpy 2.4.6: fit 431, validation 150, test 200 (31 locked I1 test subjects plus 169 new). The 71 I1 fit subjects stay in fit. Validation is 150 new subjects. The three groups are disjoint. The permutation is `numpy.Generator(seed=0)` on the sorted new subject strings, as recorded in the split file's `method` field.

Every model kept all 5847 items (`n_dropped_tokenization` 0). Subject-span tokenization is the keep rule. There is no 1–3 token cap.

## Models

Revisions, kind, and correct counts are from `results.json` `models.*`. Correct counts are greedy hits among the 5847 annotated items. Device for every extract and patch: MPS fp16. Maps: float64, fit from the stored fp16 keys. fp16 overflow counts are 0 on keys and on lexical residuals for every model.

| Short | Repo @ revision | Kind | layers / hidden | Correct / annotated | key max abs |
| --- | --- | ---: | --- | ---: | ---: |
| q05 | `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` | base | 24 / 896 | 1732 / 5847 | 1857 |
| q15 | `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323` | base | 28 / 1536 | 2470 / 5847 | 7312 |
| q15i | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | post-trained/instruct | 28 / 1536 | 2436 / 5847 | 7332 |
| smol | `HuggingFaceTB/SmolLM2-1.7B` @ `effd688a12921b4cc83e3312b6feb579f70f9c71` | base | 24 / 2048 | 2375 / 5847 | 27024 |

Training evidence stored with the models: q05 and q15 are base (`chat_template=True`, `do_sample=False`, `eos_token_id=151643`). q15i is post-trained/instruct because the model id contains `Instruct` (`do_sample=true`, temperature 0.7, `eos_token_id` `[151645, 151643]`). smol is base (`chat_template=False`, `do_sample=None`, `eos_token_id=0`). Prompts are plain completions. P1b (Qwen3) was not run.

Hook round-trips on the patch device recorded max abs logit diff 0.0 for every model. Zeroing the last-token residual still moves logits (q05 17.859375, q15 19.921875, q15i 19.84375, smol 16.984375).

## Protocol (as run)

Fixed before the test evaluation (`protocol.fixed_before_test_evaluation` true).

- Default fit: every fit-split item whose subject span tokenizes in both models, any template, any correctness, including blanks. Actual `n_map_fit` is 3219 on every pair.
- Cell selection: argmax of full-n default-map validation transfer. Ties break to smaller `l_B`, then smaller `l_A`. Each selected cell in this run was a single tie.
- Layer grid: 8 indices per model, including 0. Keys for every layer come from one forward pass per prompt and are cached.
- Learning curve at the selected cell: nested prefixes of a `Generator(seed+7)` permutation of the sorted fit ids. Sizes 15, 30, 45, 90, 100, 250, 500, 1000, and max. n = 90 is an evaluated point so the rise rule compares max n to that point directly. Validation transfer at each n. Test transfer at max n only.
- Validation and test pairs: template 1, non-blank, both models greedy-correct, same-answer pairs excluded on B's token id or case-insensitive string. Caps 60 (validation, seed+10) and 100 (test, seed+20) pairs per relation. The test cap is I2's cap, recorded in the protocol object, not a shrink after seeing test results.
- Success: B's greedy next token equals B's first token of X's answer. Self-swap is B's own key for X at `l_B`, on the same pairs. B-lex is B's residual at the last subject token of the bare-subject prompt. C1 random orthogonal with the fitted scale and means; C2 shuffled fit-side B keys; C3 same-norm random vector. B-emb is P1 only: one embedding row per fit subject, preferring template 1, Procrustes on those rows, applied to the `l_A` residual key.
- Depth curves are validation only.
- Uncertainty: pair-level Wilson 95% intervals, plus 1000 subject-clustered bootstrap resamples (source subject; pairs follow the subject; percentile 2.5/97.5; seed+70 overall, seed+71 for the multi-token stratum) for the rotation rate and for rotation − B-lex.
- Multi-token gate: A-side subject token count is not 1. It applies when that stratum has at least 30 pairs. The stratum is scored against its own self-swap, B-lex, and C1–C3. `holds` is the overall point bar. `holds_with_multi` requires `holds` and a passing multi-token stratum. The shared-key reading uses `holds_with_multi`.
- Correct-only ablation: both-correct subset of the default fit ids, same nested order, same cell, same test pairs. Self-swap and B-lex are reused. Secondary. Not part of the bar.

Map, unchanged from I2: center the fit keys; `R = U V^T` from the thin SVD of `Z_B^T Z_A`; `s = ||Z̃_B||_F / ||Z̃_A||_F`; mapped = `s * (z_A − μ_A) @ R.T + μ_B`.

## Evidence against the brief

| Criterion | Result |
| --- | --- |
| ~700–1000 subjects, I1's 6 relations, 3 templates, subject immediately before the continuation | Pass. 781 subjects (194 countries, 587 companies). 5847 items. I1's 230 ids kept. |
| Blank answers are fit-only and carry `answer_confidence` | Pass. 819 blanks. Val and test pairs require non-blank high-confidence answers that both models get right. |
| Split seed 0: test ≥ 200, val ≥ 150, I1's 31 test subjects stay in test, I1 fit subjects stay out of test, disjoint | Pass. 431 / 150 / 200. Locked lists are in `split_v2.json`. |
| Default fit is every tokenizing fit item; report n; target ≥ 1000 | Pass. `n_map_fit` 3219 on all five directions. Dropped 0 items on all four models. |
| Pairs P1 both ways, P2 both ways, Popt q15→q15i; skip P1b | Pass. Five directions, each `status` ok. |
| 8-layer grid including 0; cache every layer from one forward | Pass. `n_grid` 8, not cut. Caches at `results/i2b/cache/{q05,q15,q15i,smol}.npz`. |
| Cell selection on validation only, full-n map, ≤ 60 pairs per relation | Pass. |
| Nested learning curve; validation at each n; test only at max n | Pass. Curve rows store fit size in `n` and pair count in `n_pairs`. |
| One test look: rotation, self-swap, B-lex, B-emb on P1, C1–C3, same pairs | Pass. `test_selected.evaluated_once` true. |
| Wilson and subject-clustered bootstrap (1000) for rotation and rotation − B-lex | Pass. |
| Stratify test by A/B token count and by relation | Pass. |
| Correct-only ablation, labeled secondary | Pass. |
| Shared-key bar and the separate rise label, thresholds unmoved | Rise holds on both P2 directions. Shared-key bar does not. Label `not_shared_key`. |
| Depth from validation only | Pass. Plots `results/i2b/depth_*.png`. |
| Smoke first; full run ≤ 3 h; cut val or grid rather than test | Pass. Probe did not cut. Run-log wall 2340.99 s. |
| Allowed paths, no downloads, no fabricated answers or numbers | Pass. |

## Key numbers (test, selected cell, max-n map)

`k/n`, rate, Wilson 95% interval. Rates in the tables are the stored rates, shown to 6 decimals. Bootstrap intervals below are the stored percentile 2.5/97.5 bounds.

### P2 smol → q15 (decisive)

Selected `index 13 (block 14), depth 0.583333` → `index 12 (block 13), depth 0.464286`. Validation rate 0.321970 on 264 pairs. Test pairs 590. Map `s` 0.7911414812692338, 2048 → 1536, orthogonality error 3.775e-15, leading singular value 2.5857718916548724e9.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 266/590 | 0.450847 | [0.411144, 0.491186] |
| self-swap | 471/590 | 0.798305 | [0.764044, 0.828706] |
| B-lex | 240/590 | 0.406780 | [0.367869, 0.446897] |
| C1 | 19/590 | 0.032203 | [0.020712, 0.049747] |
| C2 | 14/590 | 0.023729 | [0.014186, 0.039433] |
| C3 | 13/590 | 0.022034 | [0.012921, 0.037330] |

rotation / self-swap = 0.564756. rotation − B-lex = 0.044068. Clustered bootstrap of that difference, 1000 resamples of 105 source subjects: low −0.092721, high 0.178184, mean 0.042845. Controls ≤ 5%: true. Overall `holds`: false (the gap is under 10 pp and the bootstrap lower bound is not above 0).

Multi-token A: 298 pairs, 71 subjects. Rotation 0.399329, self-swap 0.765101, B-lex 0.721477, ratio 0.521930, gap −0.322148, bootstrap low −0.437298. `holds`: false. `holds_with_multi`: false.

Rotation by relation: HQ 44/100, sector 63/100, capital 10/100, central bank 56/100, currency 46/100, exchange city 47/90. A-token single 147/292 = 0.503425; multi 119/298 = 0.399329.

### P2 q15 → smol (decisive)

Selected `index 23 (block 24), depth 0.857143` → `index 10 (block 11), depth 0.458333`. Validation rate 0.594697 on 264 pairs. Test pairs 590. Map `s` 1.2719424393167889, 1536 → 2048, orthogonality error 3.886e-15, leading singular value 2.5790660473457e9.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 358/590 | 0.606780 | [0.566796, 0.645382] |
| self-swap | 512/590 | 0.867797 | [0.838071, 0.892763] |
| B-lex | 220/590 | 0.372881 | [0.334802, 0.412605] |
| C1 | 15/590 | 0.025424 | [0.015467, 0.041521] |
| C2 | 15/590 | 0.025424 | [0.015467, 0.041521] |
| C3 | 17/590 | 0.028814 | [0.018066, 0.045657] |

rotation / self-swap = 0.699219. rotation − B-lex = 0.233898. Bootstrap, 1000 resamples of 105 source subjects: low 0.108146, high 0.362719, mean 0.234006. Controls ≤ 5%: true. Overall `holds`: true.

Multi-token A: 301 pairs, 68 subjects. Rotation 0.561462, self-swap 0.810631, B-lex 0.657807, ratio 0.692623, gap −0.096346, bootstrap low −0.213710. Controls in the stratum ≤ 5%: true. Stratum `holds`: false, because rotation is below that stratum's B-lex. `holds_with_multi`: false.

Rotation by relation: HQ 91/100, sector 61/100, capital 28/100, central bank 66/100, currency 56/100, exchange city 56/90. A-token single 189/289 = 0.653979; multi 169/301 = 0.561462.

### P1 q05 → q15

Selected `index 13 (block 14), depth 0.583333` → `index 4 (block 5), depth 0.178571`. Validation rate 0.412371 on 194 pairs. Test pairs 516. Map `s` 6.895555346051161, 896 → 1536, orthogonality error 3.775e-15, leading singular value 5.40669124815088e8.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 260/516 | 0.503876 | [0.460867, 0.546828] |
| self-swap | 427/516 | 0.827519 | [0.792532, 0.857666] |
| B-lex | 233/516 | 0.451550 | [0.409128, 0.494689] |
| B-emb | 7/516 | 0.013566 | [0.006587, 0.027734] |
| C1 | 7/516 | 0.013566 | [0.006587, 0.027734] |
| C2 | 4/516 | 0.007752 | [0.003019, 0.019760] |
| C3 | 6/516 | 0.011628 | [0.005340, 0.025134] |

rotation / self-swap = 0.608899. rotation − B-lex = 0.052326. Bootstrap difference, 77 clusters: low −0.085206, high 0.190570, mean 0.052558. Overall `holds`: false. Multi-token A: 279 pairs, 52 subjects, rotation 0.465950, self-swap 0.763441, B-lex 0.802867, gap −0.336918, bootstrap low −0.443424. `holds_with_multi`: false.

Rotation by relation: HQ 53/100, sector 54/100, capital 33/90, central bank 53/84, currency 55/100, exchange city 12/42. A-token single 130/237 = 0.548523; multi 130/279 = 0.465950.

### P1 q15 → q05

Selected `index 19 (block 20), depth 0.714286` → `index 3 (block 4), depth 0.166667`. Validation rate 0.407216 on 194 pairs. Test pairs 516. Map `s` 0.13967730155213934, 1536 → 896, orthogonality error 3.553e-15, leading singular value 5.346470363675381e8.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 203/516 | 0.393411 | [0.352198, 0.436199] |
| self-swap | 346/516 | 0.670543 | [0.628859, 0.709706] |
| B-lex | 149/516 | 0.288760 | [0.251332, 0.329309] |
| B-emb | 7/516 | 0.013566 | [0.006587, 0.027734] |
| C1 | 8/516 | 0.015504 | [0.007877, 0.030292] |
| C2 | 3/516 | 0.005814 | [0.001979, 0.016952] |
| C3 | 8/516 | 0.015504 | [0.007877, 0.030292] |

rotation / self-swap = 0.586705. rotation − B-lex = 0.104651. Bootstrap difference: low 0.004677, high 0.209866, mean 0.105087. Overall `holds`: true. This direction is not part of the decisive bar. Multi-token A: 279 pairs, 52 subjects, rotation 0.412186, self-swap 0.559140, B-lex 0.508961, ratio 0.737179, gap −0.096774, bootstrap low −0.201135. `holds_with_multi`: false.

Rotation by relation: HQ 48/100, sector 62/100, capital 11/90, central bank 49/84, currency 28/100, exchange city 5/42. A-token single 88/237 = 0.371308; multi 115/279 = 0.412186.

### Popt q15 → q15i (positive control)

Selected `index 8 (block 9), depth 0.321429` on both sides. Validation rate 0.682482 on 274 pairs. Test pairs 572. Map `s` 1.0156302951439586, 1536 → 1536, orthogonality error 7.772e-15, leading singular value 3.97464586966173e9. B-emb is not applied.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 487/572 | 0.851399 | [0.819908, 0.878201] |
| self-swap | 491/572 | 0.858392 | [0.827424, 0.884577] |
| B-lex | 273/572 | 0.477273 | [0.436628, 0.518221] |
| C1 | 25/572 | 0.043706 | [0.029777, 0.063723] |
| C2 | 25/572 | 0.043706 | [0.029777, 0.063723] |
| C3 | 19/572 | 0.033217 | [0.021367, 0.051295] |

rotation / self-swap = 0.991853. rotation − B-lex = 0.374126. Bootstrap difference, 115 clusters: low 0.259454, high 0.475707, mean 0.372244. Controls ≤ 5%: true. Overall `holds`: true. Multi-token A: 307 pairs, 79 subjects, rotation 0.827362, self-swap 0.840391, B-lex 0.853420, gap −0.026059, bootstrap low −0.084225. `holds_with_multi`: false. Popt is not the decisive pair. A-token single rotation is 233/265 = 0.879245. By relation: HQ 85/100, sector 85/100, capital 81/100, central bank 84/100, currency 90/100, exchange city 62/72.

## Learning curves (validation)

Fit size `n`, hits `k`, rate. The comparison point is n = 90. Rise holds when rate(max) − rate(90) ≥ 0.10. Unsaturated means the last step (n = 1000 → 3219) is at least 0.01.

| n | P1 q05→q15 k/194 | P1 q15→q05 k/194 | P2 smol→q15 k/264 | P2 q15→smol k/264 | Popt k/274 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 7 (0.0361) | 6 (0.0309) | 19 (0.0720) | 18 (0.0682) | 34 (0.1241) |
| 30 | 12 (0.0619) | 5 (0.0258) | 15 (0.0568) | 18 (0.0682) | 32 (0.1168) |
| 45 | 32 (0.1649) | 16 (0.0825) | 21 (0.0795) | 40 (0.1515) | 59 (0.2153) |
| 90 | 23 (0.1186) | 36 (0.1856) | 28 (0.1061) | 82 (0.3106) | 94 (0.3431) |
| 100 | 22 (0.1134) | 30 (0.1546) | 37 (0.1402) | 84 (0.3182) | 116 (0.4234) |
| 250 | 59 (0.3041) | 60 (0.3093) | 63 (0.2386) | 113 (0.4280) | 163 (0.5949) |
| 500 | 65 (0.3351) | 67 (0.3454) | 62 (0.2348) | 139 (0.5265) | 184 (0.6715) |
| 1000 | 80 (0.4124) | 77 (0.3969) | 58 (0.2197) | 143 (0.5417) | 183 (0.6679) |
| 3219 | 80 (0.4124) | 79 (0.4072) | 85 (0.3220) | 157 (0.5947) | 187 (0.6825) |

| Direction | rate(90) | rate(3219) | delta | rise | last step | unsaturated |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| P1 q05→q15 | 0.118557 | 0.412371 | 0.293814 | true | 0.000000 | false |
| P1 q15→q05 | 0.185567 | 0.407216 | 0.221649 | true | 0.010309 | true |
| P2 smol→q15 | 0.106061 | 0.321970 | 0.215909 | true | 0.102273 | true |
| P2 q15→smol | 0.310606 | 0.594697 | 0.284091 | true | 0.053030 | true |
| Popt q15→q15i | 0.343066 | 0.682482 | 0.339416 | true | 0.014599 | true |

`transfer_rises_with_n.any_completed_P2` and `all_completed_P2` are both true. The smol→q15 curve is not monotone: it dips from n = 250 through n = 1000, then jumps 0.102273 on the last step. q05→q15 is flat from n = 1000 to n = 3219 (last step exactly 0), so that direction is saturated under the 1 pp rule. The other four directions are unsaturated.

Plots: `results/i2b/curve_*.png`, `heatmap_*.png`, `depth_*.png` for each of the five direction names.

## Secondary correct-only ablation

Same selected cell and the same test pairs. Not used for the bar.

| Direction | n_fit | rotation | / self-swap | C1 | C2 | C3 | B-emb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 q05→q15 | 831 | 247/516 = 0.478682 | 0.578454 | 8/516 | 13/516 | 11/516 | 10/516 |
| P1 q15→q05 | 831 | 198/516 = 0.383721 | 0.572254 | 24/516 | 9/516 | 4/516 | 1/516 |
| P2 smol→q15 | 1075 | 107/590 = 0.181356 | 0.227176 | 13/590 | 16/590 | 11/590 | — |
| P2 q15→smol | 1075 | 144/590 = 0.244068 | 0.281250 | 18/590 | 15/590 | 15/590 | — |
| Popt q15→q15i | 1311 | 491/572 = 0.858392 | 1.000000 | 31/572 = 0.054196 | 19/572 | 16/572 | — |

On both P2 directions the correct-only map transfers less than the default (all tokenized keys) map. On Popt the correct-only rotation equals self-swap (491/572), and its C1 rate 0.054196 is above 5%. That control miss is secondary.

## Pre-registered reading

Thresholds, unchanged from I2 and stored under `reading.thresholds_unmoved`: rotation ≥ 40% of self-swap, rotation − B-lex ≥ 0.10, clustered-bootstrap lower bound of that difference > 0, controls ≤ 0.05, and the same inequalities inside the A-multi stratum when it has at least 30 pairs. Rise margin 0.10 against the n = 90 validation rate. Unsaturated last-step margin 0.01.

**Shared-key bar: false. Label: `not_shared_key`.**

Neither P2 direction has `holds_with_multi` true. q15→smol would have passed on the overall test pairs alone (`holds` true: ratio 0.699219, gap 0.233898, bootstrap low 0.108146, controls at or under 5%). Its multi-token stratum (301 pairs) does not: rotation 0.561462 is below that stratum's B-lex 0.657807 (gap −0.096346), and the stratum bootstrap lower bound is −0.213710. smol→q15 fails the overall gap (0.044068) and the overall bootstrap lower bound (−0.092721), and its multi-token stratum fails as well.

**Transfer rises with n: true** for every completed direction, including both P2 directions.

Four directions are unsaturated at n = 3219. P1 q05→q15 is not: its last validation step is 0.

## Run-log observations (not analysis fields)

These values are the timers stored in `results.json`. They are not a separate measurement.

| Field | Seconds |
| --- | ---: |
| End-to-end `timing.wall_sec` | 2340.985563 |
| Extract q05 | 160.436613 |
| Extract q15 | 324.222120 |
| Extract q15i | 325.779088 |
| Extract smol | 332.185224 |
| Direction P1 q05→q15 | 407.986749 |
| Direction P2 smol→q15 | 548.834440 |
| Direction P1 q15→q05 | 190.699454 |
| Direction P2 q15→smol | 595.860646 |
| Direction Popt q15→q15i | 561.636612 |

Timing probe, one patched batch on q15, MPS fp16: `sec_per_patched_item` 0.030888869747286662, `estimated_patch_sec` 4195.140955857991. `protocol_cuts.applied` is false, so `n_grid` stayed 8 and `max_val_pairs` stayed 60. The test cap was not reduced. The end-to-end wall is about 39 minutes, under the 3 hour budget. The stage timers are listed as stored; this report does not treat them as a partition of `wall_sec`.

Smoke run-log from the retained `/tmp/i2b-smoke/results.json`: `wall_sec` 6.291042166005354, status SMOKE_OK.

## Limitations

- The shared-key failure is concentrated in the multi-token clause on the direction that otherwise passes (q15→smol), and in both the overall B-lex gap and the multi-token clause on smol→q15. On several pairs, B-lex is stronger than the mapped key when the A-side subject is more than one token. The bar uses within-stratum self-swap and B-lex for that check.
- Validation and test pairs are capped at 60 and 100 per relation. Company HQ and company sector fill those caps on every pair. Some country relations contribute fewer both-correct pairs. On P1, validation has 0 central-bank pairs and 2 exchange-city pairs, and the test exchange-city count is 42. On Popt, validation exchange-city has 2 pairs and the test count is 72. Composition differs by model pair. P2 test pairs do include all six relations, with exchange city at 90 rather than 100.
- smol→q15 capital rotation is 10/100. q15→smol capital rotation is 28/100. Same-family Popt capital rotation is 81/100.
- The default fit includes blank answers and items the models get wrong. That is the pre-registered fit. The correct-only ablation is smaller and, on P2, much weaker.
- Keys in the cache are fp16. Overflow counts are 0. Maps for this run were fit from those stored arrays. QC can refit from the cache without another extraction. Patching still needs the local weights; the cache does not by itself reproduce token rates.
- Depth is validation only. Test was evaluated once, at the selected cell and at max n.
- The smol→q15 validation curve is still moving at the largest fit (last step +10.2 pp) and is not monotone at smaller n. q15→smol, P1 q15→q05, and Popt are also unsaturated under the 1 pp rule. This report does not extrapolate past n = 3219.
- One of 587 company subjects has HQ items and no sector items. Country and company names do not overlap. Contested facts were left blank rather than filled.
- The subject permutation is tied to numpy 2.4.6, which is recorded in `split_v2.json`.
