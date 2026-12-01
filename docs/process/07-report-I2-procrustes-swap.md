# I2: Cross-model key transfer (orthogonal Procrustes plus one scale)

**Status:** AGENT_COMPLETE

**Branch:** `interp/i2-procrustes` (not pushed)

**Owner:** Grok · **QC:** Codex (later) · **PM:** Claude

## Summary

A closed-form rotation plus one scale, fit on held-out-from-test subjects, can move a residual "key" across Qwen models of the same family. On the decisive pair (Qwen2.5-1.5B ↔ SmolLM2-1.7B, different tokenizer and family) that transfer is well below the self-swap ceiling and below the bare-subject identity baseline. The pre-registered reading is **mixed**.

I1-QC's warning holds: at the selected cells, B-lex (B's last-subject residual from a bare-subject prompt) is at least as strong as the mapped key on every required direction, and on P2 smol→q15 it is almost equal to self-swap at layer index 0. Same-size Qwen2.5 base ↔ instruct (optional) is the one pair where rotation clearly beats B-lex and reaches about half of self-swap.

All analysis numbers below are taken from `results/i2/results.json`. Runtimes and the timing-probe estimate are run-log observations.

## Files changed

- `interp/procrustes.py`, `interp/run_i2.py`, `interp/test_procrustes.py`
- `interp/hooks.py` (tuple-safe layer output; Qwen2 tensor path unchanged; I1 hook test still 0.0)
- `interp/stats.py` (`wilson_interval`, bounds clamped to [0, 1])
- `results/i2/results.json`, `results/i2/summary.md`, heatmaps and depth plots
- `docs/process/07-report-I2-procrustes-swap.md`
- Erratum appended to `docs/process/02-report-I1-inspection-harness.md` (I1-QC Sev2 / Sev3)

`.venv-interp/` was reused and not committed. No downloads. No files outside the allowed paths.

## Commands

Environment: Homebrew Python 3.11.15, macOS arm64, MPS. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Models loaded with `local_files_only=True` at the pinned revisions.

Map unit tests (no weights):

```text
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-interp/bin/python interp/test_procrustes.py
```

Result: `test_procrustes passed`. On noiseless synthetic data the method recovers the known rotation and scale. `orthogonality_error` is below `1e-5` for square and rectangular maps.

I1 hook regression:

```text
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-interp/bin/python interp/test_hooks.py
```

Result: `test_hooks passed`. Qwen2.5-0.5B fp16 MPS: max abs logit diff 0.0, zero-last-token 17.859375, 24 layers.

Official required run, from the repo root, foreground:

```text
PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-interp/bin/python interp/run_i2.py
```

Exit 0. Wrote `results/i2/results.json` and the six required plots. `n_grid` stayed 10 (timing probe on q15 estimated about 0.72 h of patch time; no shrink).

Optional Popt (q15 ↔ q15i), after the required run finished well under budget:

```text
PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-interp/bin/python interp/run_i2.py --include-instruct \
  --only Popt_q15_to_q15i Popt_q15i_to_q15 --out-dir /tmp/i2-opt
```

Those two directions and the q15i model block were merged into `results/i2/results.json`. The six required directions were not rerun. `optional_run` in the JSON is a run-log observation.

## Models

Revisions, kind, and correct-counts are from `results.json` `models.*`.

| Short | Repo @ revision | Kind | layers / hidden | Correct / annotated |
| --- | --- | ---: | --- | ---: |
| q05 | `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` | base | 24 / 896 | 137 / 230 |
| q15 | `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323` | base | 28 / 1536 | 160 / 230 |
| q15i | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | post-trained/instruct | 28 / 1536 | 162 / 230 |
| q3 | `Qwen/Qwen3-1.7B` @ `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | post-trained/instruct | 28 / 2048 | 128 / 230 |
| smol | `HuggingFaceTB/SmolLM2-1.7B` @ `effd688a12921b4cc83e3312b6feb579f70f9c71` | base | 24 / 2048 | 184 / 228 |

q3 has no `-Base` suffix, a chat template, `do_sample=true`, temperature 0.6, and `eos_token_id` `[151645, 151643]`. It is post-trained. Prompts were still plain completions, matching I1.

SmolLM dropped 2 probes at tokenization (`company_hq_country:volkswagen`, `company_sector:volkswagen`, 4 subject tokens).

Device for every extract and patch: MPS fp16. SVD and maps: float64.

## Protocol (as run)

- Probes: `data/probes.jsonl` templates, re-tokenized per model via `annotate`.
- Retain: greedy first token equals that model's answer token. Pair set = intersection of both models' correct sets.
- Split: I1 `data/split.json` (71 fit / 31 test subjects, seed 0). Validation: from those fit subjects, shuffle with `numpy.Generator(seed=1)`, first `round(0.2 * 71) = 14` subjects to validation, remaining 57 to map-fit. Maps fit only on map-fit; layer selection only on validation pairs; test evaluated once.
- Layer grid: 10 even indices including 0 and the last layer (`layer_grid`).
- Map: center fit keys; `R = U V^T` from thin SVD of `Z_B^T Z_A`; `s = ||Z̃_B||_F / ||Z̃_A||_F`; mapped = `s · R · (z_A − μ_A) + μ_B`.
- Success: B's greedy next token equals **B's** first token of X's answer. Same-answer pairs excluded on B's token id or case-insensitive string. Cap 100 pairs/relation, seed 10 (val) / 20 (test).
- Self-swap ceiling recomputed on the same test pairs at the same `l_B`.
- Site selection: argmax of validation transfer; ties break to smaller `l_B`, then smaller `l_A`. I1's pooled peak was not used.

## Evidence against the brief

| Criterion | Result |
| --- | --- |
| Both-correct retain, counts by relation and subject token count | Pass. Per-model and per-pair tables are in `results.json`. |
| Fit / val / test split, no test in site selection | Pass. 57 map-fit, 14 val, 31 I1 test subjects. |
| ~10-layer grid including 0, cache all layers | Pass. `n_grid=10`, not shrunk. |
| Procrustes + one scale, fp64, rectangular OK | Pass. Tests recover a known R; reported `orthogonality_error` ~1e-15. |
| Swap success = B's answer token of X; same-answer excluded | Pass. |
| Self-swap on the same test pairs | Pass. `rotation_over_self_swap` stored per direction. |
| C1–C3, B-lex at every `l_B`, B-emb on P1/P1b | Pass. B-emb omitted on P2. |
| Val heatmap, selected cell, test, strata, depth, rank, dark memories | Pass. Plots under `results/i2/`. |
| Layer names `index i (block i+1), depth (i+1)/n` | Pass. |
| Pre-registered reading, thresholds unmoved | **mixed** (see below). |
| Allowed paths, no downloads, no fabricated numbers | Pass. |

## Key numbers (test, selected cell)

`k/n = rate`, Wilson 95% CI. Copied from `directions.*.test_selected`.

### P1 q05 → q15

Selected `index 10 (block 11), depth 0.458333` → `index 15 (block 16), depth 0.571429`. Val 0.4583. Both-correct 105. Test pairs 174.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 37/174 | 0.212644 | [0.158394, 0.279307] |
| self-swap | 156/174 | 0.896552 | [0.842415, 0.933557] |
| B-lex | 45/174 | 0.258621 | [0.199269, 0.328401] |
| B-emb | 6/174 | 0.034483 | [0.015898, 0.073179] |
| C1 | 3/174 | 0.017241 | [0.005881, 0.049458] |
| C2 | 0/174 | 0.000000 | [0.000000, 0.021600] |
| C3 | 4/174 | 0.022989 | [0.008975, 0.057609] |

rotation / self-swap = 0.237179. Rank k=16/64/256/full: 0.189655 / 0.212644 / 0.212644 / 0.212644. A-multi 11/56 = 0.196429; A-single 26/118 = 0.220339. Dark: rotation 2/12, B-lex 0/12, C3 4/12.

### P1 q15 → q05

Selected `index 9 (block 10), depth 0.357143` → `index 3 (block 4), depth 0.166667`. Val 0.3333. Test pairs 174.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 29/174 | 0.166667 | [0.118623, 0.229111] |
| self-swap | 139/174 | 0.798851 | [0.733128, 0.851663] |
| B-lex | 41/174 | 0.235632 | [0.178708, 0.303977] |
| B-emb | 7/174 | 0.040230 | [0.019622, 0.080701] |
| C1 | 3/174 | 0.017241 | [0.005881, 0.049458] |
| C2 | 7/174 | 0.040230 | [0.019622, 0.080701] |
| C3 | 3/174 | 0.017241 | [0.005881, 0.049458] |

rotation / self-swap = 0.208633. Dark: rotation 3/16, B-lex 0/16, C3 0/16.

### P1b q15 → q3

Selected `index 15 (block 16), depth 0.571429` → `index 6 (block 7), depth 0.25`. Val 0.4167. Both-correct 103. Test pairs 190.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 32/190 | 0.168421 | [0.121900, 0.228084] |
| self-swap | 169/190 | 0.889474 | [0.836946, 0.926564] |
| B-lex | 36/190 | 0.189474 | [0.140118, 0.251137] |
| B-emb | 4/190 | 0.021053 | [0.008217, 0.052872] |
| C1 | 3/190 | 0.015789 | [0.005384, 0.045387] |
| C2 | 4/190 | 0.021053 | [0.008217, 0.052872] |
| C3 | 1/190 | 0.005263 | [0.000930, 0.029206] |

rotation / self-swap = 0.189349. Dark: rotation 2/16, B-lex 1/16, C3 0/16.

### P1b q3 → q15

Selected `index 12 (block 13), depth 0.464286` → `index 6 (block 7), depth 0.25`. Val 0.4167. Test pairs 190.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 29/190 | 0.152632 | [0.108423, 0.210609] |
| self-swap | 180/190 | 0.947368 | [0.905842, 0.971164] |
| B-lex | 37/190 | 0.194737 | [0.144713, 0.256860] |
| B-emb | 3/190 | 0.015789 | [0.005384, 0.045387] |
| C1 | 0/190 | 0.000000 | [0.000000, 0.019818] |
| C2 | 3/190 | 0.015789 | [0.005384, 0.045387] |
| C3 | 3/190 | 0.015789 | [0.005384, 0.045387] |

rotation / self-swap = 0.161111. Dark: rotation 0/13, B-lex 0/13, C3 1/13.

### P2 q15 → smol (decisive)

Selected `index 27 (block 28), depth 1` → `index 3 (block 4), depth 0.166667`. Val 0.3333. Both-correct 142. Test pairs 312.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 27/312 | 0.086538 | [0.060155, 0.122980] |
| self-swap | 290/312 | 0.929487 | [0.895551, 0.952976] |
| B-lex | 90/312 | 0.288462 | [0.241004, 0.341065] |
| C1 | 6/312 | 0.019231 | [0.008843, 0.041314] |
| C2 | 6/312 | 0.019231 | [0.008843, 0.041314] |
| C3 | 0/312 | 0.000000 | [0.000000, 0.012163] |

rotation / self-swap = 0.093103. rotation − B-lex = −0.201923. A-multi 11/68 = 0.161765. Dark: rotation 1/4, B-lex 0/4, C3 0/4.

On the test depth curve, the best-over-l_A cell is `l_B=13` with rotation 0.198718, still below B-lex 0.291667 at that layer (`test_depth`).

### P2 smol → q15 (decisive)

Selected `index 3 (block 4), depth 0.166667` → `index 0 (block 1), depth 0.0357143`. Val 0.2917. Test pairs 312.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 36/312 | 0.115385 | [0.084519, 0.155606] |
| self-swap | 249/312 | 0.798077 | [0.750031, 0.838872] |
| B-lex | 246/312 | 0.788462 | [0.739777, 0.830130] |
| C1 | 5/312 | 0.016026 | [0.006864, 0.036960] |
| C2 | 6/312 | 0.019231 | [0.008843, 0.041314] |
| C3 | 1/312 | 0.003205 | [0.000566, 0.017929] |

rotation / self-swap = 0.144578. rotation − B-lex = −0.673077. A-multi 4/103 = 0.038835. Dark: rotation 2/20, B-lex 0/20, C3 0/20.

At `l_B=0`, B-lex ≈ self-swap. That cell is identity, not a transferred fact.

### Optional Popt q15 ↔ q15i

q15 → q15i: selected `index 9 (block 10), depth 0.357143` → `index 12 (block 13), depth 0.464286`. Test 135/288 = 0.468750 rotation vs 259/288 = 0.899306 self-swap vs 63/288 = 0.218750 B-lex. Controls ≤ 0.027778. rotation / self-swap = 0.521236.

q15i → q15: same selected indices. Test 146/288 = 0.506944 rotation vs 261/288 = 0.906250 self-swap vs 57/288 = 0.197917 B-lex. Controls ≤ 0.024306. rotation / self-swap = 0.559387.

This pair meets the *numeric* shared-key inequalities (not the P2 gate): rotation ≥ 40% of self-swap, ≥ 10 pp above B-lex, controls ≤ 5%. A-multi n=62 ≥ 30: q15→q15i multi 20/62 = 0.322581 is 0.358 of self-swap (below 0.40) and +0.104 vs B-lex; q15i→q15 multi 28/62 = 0.451613 is 0.498 of self-swap.

## Pre-registered reading

**mixed** (`results.json` `reading.label`). Thresholds were not moved.

- **Shared key** does not hold. Neither P2 direction has rotation ≥ 40% of self-swap (0.093 and 0.145) or ≥ 10 pp above B-lex (both are below B-lex). Controls on P2 are all ≤ 5%. A-multi n≥30 fails with it.
- **Identity or vocabulary only** does not hold as written. P1/P1b do beat C1–C3 by ≥ 10 pp, but P2 rotation is more than 2× its best control (q15→smol 0.0865 / 0.0192 ≈ 4.5; smol→q15 0.115 / 0.0192 ≈ 6.0) and is not within 10 pp of B-lex.
- **Null** does not hold. P1/P1b rotation beats every control by ≥ 10 pp.

What the numbers actually say: random and shuffled maps are near zero, so *some* structure is transferred, including across families. On every required pair the mapped key does not beat B-lex at the selected cell, and it is a small fraction of B's own self-swap. Same-size Qwen2.5 base ↔ instruct is the exception, and it was optional.

## Run-log observations (not analysis fields)

- Timing probe: 0.014227 s/item on q15, estimated 0.72 h patch time for 6 directions (`timing` in JSON).
- Official required wall: 1242.31 s after extracts (`timing.wall_sec`). Process duration about 1311 s.
- Extract `extract_runtime_sec`: q05 7.94, q15 15.22, q3 19.91, smol 17.20.
- Direction `runtime_sec`: P1_q05_to_q15 142.56, P1b_q3_to_q15 204.40, P2_smol_to_q15 276.92, P1_q15_to_q05 74.89, P1b_q15_to_q3 234.08, P2_q15_to_smol 284.02.
- Optional run wall about 578 s; direction runtimes 265.71 and 263.81.

## Limitations

- Validation pairs are few (12–44 per direction) because the val slice is 14 subjects after the both-correct filter. Selected cells overfit that slice: several val rates are ~0.3–0.46 while test is ~0.09–0.21. The test numbers are the ones that count. A later task could nest a larger val split or use a fixed early-layer site.
- First-token success, same as I1. A hit is not a full-answer check.
- B-lex at `l_B=0` is nearly self-swap on q15 (P2 smol→q15). Early-layer selection on val can land on identity.
- Rank-k saturates by 64 on most pairs; k=256 equals full because map-fit n is 57–90.
- Dark-memory n is small (4–20). On P1 q05→q15, C3 recovered more dark items than rotation (4/12 vs 2/12); no recovery claim.
- Optional Popt was a second process, merged into the JSON. A single `--include-instruct` invocation would re-run the required six as well.
- MPS fp16; one official required pass. Exact bit-identity across machines is not claimed.

## Questions

- Should I2-QC treat Popt (same size, base vs instruct, rotation ≈ 0.47–0.51 vs B-lex ≈ 0.20) as a positive control for the map, and P2 as the actual transfer test?
- Val n is the weak part of site selection. Prefer a pre-registered early-layer band (I1 calibration) instead of argmax on 12–24 val pairs?
- Dark memories need a larger eligible set than this probe list provides.
