**Status: GATE_PASS on Stage 0. Stage 1 COMPLETE (both directions scored). I7c COMPLETE (manifest + WRONG-SUBJ rerun).** GPU-hours used: 10.023 device-hours of 20 (wall 5.012 h). Counting is 2× Tesla T4 × wall seconds / 3600. Stage 0 attempts 885.39 s and 1058.54 s, Stage 1 attempt 1 601.35 s, Stage 1 version 2 `elapsed_sec` 13931.5 s, I7c `elapsed_sec` 1564.82 s. The version-2 worker log ends at 13974 s, including notebook conversion.

# I7: Does it hold at 7B? Mistral-7B → Qwen2.5-7B

**Owner:** Grok · **Branch:** `interp/next` · **Kernel:** a private Kaggle notebook (code in `kaggle/i7/`)

Stage 0 ran in a private Kaggle notebook (code in `kaggle/i7/`), with the GPU and internet on and a session cap of 32400 s. No credentials are in the notebook or this report.

Version 1 ran on 2× Tesla T4 (14.56 GiB usable each, 31272075264 bytes total). It was not blocked for VRAM, because the gate uses total bytes and that total is just over 28 GiB. Mistral is not gated. CounterFact sha256 matched `d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f`. Recall finished: Mistral and Qwen both scored, and their selection fit exactly (both-known 2392, candidates 983, transfer 100, train 1200, background 600, preserve 200). Qwen was correct on 2909 of 14708 prompts. Baseline on the unedited recipient was transfer 0.000 and preserve 1.000. The run then died in `woodbury_consolidation_apply` before any FULL rate existed:

`OutOfMemoryError: CUDA out of memory. Tried to allocate 260.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 52.81 MiB is free.`

That 260 MiB is one fp32 `down_proj` (Qwen2.5-7B intermediate × hidden). The fp16 weights already filled GPU 0, and the code moved `dW` onto that GPU and then took `abs()`. The gate was not computed. Pulled payload: `results/i7/stage0_attempt1.json`. Status there is ERROR, not GATE_FAIL and not BLOCKED.

Version 2 keeps the same selection, λ, layers, fp16 weights, and fp32 solve. The fp32 weight add and the layer-health reductions run on CPU, and the fp16 result is copied back. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set. Kernel version 2 finished `COMPLETE`.

The gate passes. FULL transfer is 33/100 = 0.33, which is 6 pp from their 0.39 and inside ±8 pp. SHUF transfer is 9/100 = 0.09, at or under 15%. FULL preservation is 188/200 = 0.94, at or above 90%. Strictly absent FULL is 9/35 and dark FULL is 24/65. SHUF preservation is 177/200 = 0.885, which is not part of the gate. No `down_proj` update was non-finite. Pulled output: `results/i7/stage0_v2.json`. The wrapper with the hour tally is `results/i7/results.json`.

Stage 1 is version 2 of a private Kaggle notebook (code in `kaggle/i7/`). Version 1 is the ERROR recorded below. It runs Mistral→Qwen and Qwen→Mistral. λ is chosen on VAL FULL only, from {0.5, 2, 5, 20}, and then frozen. The swap cell is the pre-stated mid-depth paired layer (Qwen layer 14 with Mistral layer 16, and the reverse). Both-known subjects are fewer than 3000, so the rotation fit uses every both-known subject outside the 200 swap targets and records that shortfall. Paraphrase and neighborhood are not scored.

The run is their Stage 2 method (vendored `26f53a1` math): λ = 2, β = 0.8, edit band 20–80%, N_bg = 600, α = 0.5, γ = 0.02, `eot_bos`, seed `20261130`, 35 absent + 65 dark. Weights are fp16. The Woodbury solve and the weight add are fp32. Models are pinned to `mistralai/Mistral-7B-v0.3` @ `caa1feb0e54d415e2df31207e5f4e273e33509b1` and `Qwen/Qwen2.5-7B` @ `d149729398750b98c0af14eb82c78cfe92750796`. Anonymous Hugging Face metadata said Mistral is not gated (`gated: false`), so the kernel downloads it with no token.

The preservation bar is applied to FULL. Their published SHUF preservation at λ = 2 is 87%, so requiring SHUF preservation ≥ 90% would reject their own number. SHUF's transfer rate is still required to be ≤ 15%.

Stage 1 version 1 passed the split (val 100, three test batches of 100, fit 1200, background 600, preserve 200; both-known 2392) and both recalls (Mistral 3375, Qwen 2909). It then died loading Mistral again: `release()` only deleted its own argument, so Qwen's weights stayed on GPU (13.85 GiB still allocated, next alloc 6.73 GiB). Pulled payload: `results/i7/stage1_attempt1.json`. Version 2 unloads the module, removes the Accelerate hook, and moves it to CPU before the next load. The experiment is unchanged. Version 2 finished `COMPLETE`. Pulled payload: `results/i7/stage1_v2.json`, nested under `stage1` in `results/i7/results.json`.

## Stage 1 scores

Both directions are `SCORED`. Recall matches Stage 0 (Mistral 3375, Qwen 2909, 14708 prompts). CounterFact sha256 matches the pin. One model is resident at a time. Paraphrase and neighborhood are not scored. The swap fit is 2157 both-known subjects in each direction, which is the whole one-record intersection outside the swap targets, so `fit_below_3000` is true. The swap cell is pre-stated: Mistral layer 16 with Qwen layer 14, and the reverse. 192 pairs were scored in each direction. Random controls on the swap are near zero. λ is frozen from VAL FULL only. Mistral→Qwen selects 0.5 (VAL FULL 40, 39, 38, 37 out of 100 at λ = 0.5, 2, 5, 20). Qwen→Mistral is tied at 33/100 on all four, so the tie rule selects 5.0. Preservation below is the same 200 facts, re-scored after each of the three test edits. Baseline transfer is 0/300 and baseline preservation is 200/200 on every pass. The fitted scales are 13.134787873652739 (Mistral→Qwen) and 0.07613355485948334 (Qwen→Mistral); their product is 0.999998.

### Swap, Mistral → Qwen, layers 16 → 14, n = 192

| Arm | Hits |
| --- | --- |
| rotation | 88/192 |
| self-swap | 89/192 |
| B-lex(nl) | 89/192 |
| RAND-VEC | 0/192 |
| RAND-ORT | 2/192 |

Rotation ÷ self-swap is 0.9887640449438202. The source-subject bootstrap (1000 resamples, seed 70, percentiles 2.5 and 97.5) is 0.8386721680420105 to 1.1538461538461537. B-lex(nl) ÷ self-swap is 1.0, bootstrap 0.9270641447368422 to 1.0704266777133387.

### Swap, Qwen → Mistral, layers 14 → 16, n = 192

| Arm | Hits |
| --- | --- |
| rotation | 46/192 |
| self-swap | 58/192 |
| B-lex(nl) | 52/192 |
| RAND-VEC | 1/192 |
| RAND-ORT | 1/192 |

Rotation ÷ self-swap is 0.7931034482758621, bootstrap 0.6348639455782312 to 0.9615566037735849. B-lex(nl) ÷ self-swap is 0.896551724137931, bootstrap 0.796875 to 0.9824710080285459.

### Imprint TEST, 3 × 100

Mistral→Qwen has 195 dark and 105 strictly absent. Qwen→Mistral has 286 dark and 14 strictly absent. Dark means recipient rank ≤ 10.

| Arm | Mistral→Qwen | Qwen→Mistral |
| --- | --- | --- |
| FULL | 101/300 | 106/300 |
| SHUF | 23/300 | 62/300 |
| BARE-D | 92/300 | 84/300 |
| SELF-BARE | 24/300 | 19/300 |
| RAND-DIR | 32/300 | 52/300 |
| WRONG-SUBJ-DONOR | 29/300 | 55/300 |
| FULL absent | 28/105 | 0/14 |
| SHUF absent | 0/105 | 0/14 |
| BARE-D absent | 24/105 | 0/14 |

FULL preservation passes, Mistral→Qwen: 185/200, 182/200, 185/200. Qwen→Mistral: 193/200, 194/200, 194/200.

### Pre-registered comparisons

The 1.5B reference share is 10.4/17.4 = 0.5977011494252874. The 7B share is (BARE-D − RAND-DIR) / (FULL − RAND-DIR), with a stratified bootstrap over the three test batches (1000 resamples, seed 20261229).

Mistral→Qwen share is 0.8695652173913042, from (92 − 32) / (101 − 32). The interval is 0.7124905303030303 to 1.0526491228070174. The value 0.6 lies outside that interval.

Qwen→Mistral share is 0.5925925925925928, from (84 − 52) / (106 − 52). The interval is 0.3588983050847458 to 0.7818379446640318. The value 0.6 lies inside that interval.

Strictly absent, exact McNemar of FULL versus SHUF (`n10` is FULL hit and SHUF miss; `n01` is the reverse):

- Mistral→Qwen: 28/105 versus 0/105, `n10` = 28, `n01` = 0, p = 7.450580596923828e-09. FULL beats SHUF at p < 0.05.
- Qwen→Mistral: 0/14 versus 0/14, `n10` = 0, `n01` = 0, p = 1.0. This direction has no discordant absent pairs.

DONOR-KNOWS-NOTHING is a fresh both-wrong sample of 100, with 35 absent and 65 dark, subjects outside the val, test, fit, and preservation sets.

- Mistral→Qwen: FULL 7/100, SHUF 3/100, `n10` = 5, `n01` = 1, p = 0.21875. Absent is 0/35 versus 0/35.
- Qwen→Mistral: FULL 2/100, SHUF 3/100, `n10` = 1, `n01` = 2, p = 1.0. Absent is 0/35 versus 0/35.

On that sample, FULL versus SHUF is not rejected at 0.05 in either direction.

## I7c: frozen manifest and WRONG-SUBJ extra-pool fix

**Kernel:** a private Kaggle notebook (code in `kaggle/i7/`). GPU, internet on, 2× Tesla T4. No credentials in the notebook or this report. Source: `kaggle/i7/i7c/i7c.py`.

This answers Codex I7 QC (`docs/reports/I7-QC.md`, a30fdb0). Stage 1 version-2 kernel output was pulled first. It contained `i7_stage1_results.json`, `counterfact.json`, and logs. It did **not** contain recall vectors (`ok` / rank / answer-id arrays), so VAL / fit / bg / preserve / DKN / swap-fit IDs could not be rebuilt locally without GPU.

### Step 1 (local, no GPU)

TEST dataset indices from `results/i7/stage1_v2.json` were mapped through the filtered 14,708-prompt CounterFact list (sha256 `d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f`) using both recipient tokenizers. Records are in `results/i7/test_facts.json`.

Mistral→Qwen FULL strictly-absent hits are **28/105**. BARE-D also hits **21** of those 28 (the QC note of 22 does not match the saved vectors). Qwen→Mistral has 0/14 FULL-absent hits.

| dataset_index | case_id | relation | subject | target_true | first_token | BARE-D | prompt |
| ---: | ---: | --- | --- | --- | --- | --- | --- |
| 230 | 342 | P19 | Lunice | Montreal | ` Montreal` | 1 | Lunice is originally from |
| 9226 | 13833 | P159 | Wood Gundy | Toronto | ` Toronto` | 1 | The headquarter of Wood Gundy is located in |
| 10725 | 16105 | P449 | Midnight Caller | NBC | ` NBC` | 0 | Midnight Caller premiered on |
| 10339 | 15527 | P178 | DVD Studio Pro | Apple | ` Apple` | 1 | DVD Studio Pro is a product of |
| 9183 | 13768 | P495 | The H-Man | Japan | ` Japan` | 1 | The H-Man was created in the country of |
| 11453 | 17162 | P37 | Bosco Gurin | Italian | ` Italian` | 0 | In Bosco Gurin, an official language is |
| 4308 | 6483 | P17 | Tienen | Belgium | ` Belgium` | 1 | Tienen is located in the country of |
| 11273 | 16891 | P449 | NewsRadio | NBC | ` NBC` | 1 | NewsRadio premieres on |
| 7324 | 11065 | P1303 | Hughie Thomasson | guitar | ` guitar` | 0 | Hughie Thomasson plays |
| 13991 | 20864 | P364 | A Short Film About Killing | Polish | ` Polish` | 1 | The original language of A Short Film About Killing is |
| 391 | 578 | P136 | Loose Tubes | jazz | ` jazz` | 1 | What does Loose Tubes play? They play |
| 1441 | 2172 | P159 | Argo Tea | Chicago | ` Chicago` | 1 | Argo Tea's headquarters are in |
| 8420 | 12655 | P19 | Sugar Sammy | Montreal | ` Montreal` | 1 | Sugar Sammy originates from |
| 5470 | 8222 | P449 | Silver Spoons | NBC | ` NBC` | 1 | Silver Spoons premiered on |
| 8562 | 12859 | P17 | AMK Hub | Singapore | ` Singapore` | 1 | AMK Hub is located in the country of |
| 5762 | 8655 | P27 | Michael Monroe | Finland | ` Finland` | 1 | Michael Monroe, who has a citizenship from |
| 1220 | 1827 | P106 | Edmond Leung | actor | ` actor` | 0 | Edmond Leung's profession is an |
| 3943 | 5918 | P449 | Turbo FAST | Netflix | ` Netflix` | 0 | Turbo FAST debuted on |
| 5676 | 8527 | P937 | Ferdinand Boberg | Stockholm | ` Stockholm` | 1 | Ferdinand Boberg worked in the city of |
| 5835 | 8778 | P27 | Suzy Batkovic | Australia | ` Australia` | 0 | Suzy Batkovic holds a citizenship from |
| 2808 | 4220 | P103 | Kool Shen | French | ` French` | 1 | The native language of Kool Shen is |
| 1377 | 2067 | P17 | Neryungri | Russia | ` Russia` | 1 | Neryungri is located in the country of |
| 14084 | 21007 | P178 | TextEdit | Apple | ` Apple` | 1 | TextEdit, a product of |
| 10992 | 16477 | P159 | Morr Music | Berlin | ` Berlin` | 1 | The headquarter of Morr Music is located in |
| 8313 | 12512 | P449 | A Gifted Man | CBS | ` CBS` | 1 | A Gifted Man is to debut on |
| 3839 | 5756 | P449 | Fireside Theater | NBC | ` NBC` | 1 | Fireside Theater was originally aired on |
| 10391 | 15600 | P364 | International Political Sociology | English | ` English` | 0 | The language of International Political Sociology is |
| 7659 | 11546 | P103 | Jeanna Friske | Russian | ` Russian` | 1 | Jeanna Friske is a native speaker of |

Several recovered targets are high-frequency first tokens (NBC, Apple, guitar, jazz, actor, Netflix, CBS, English). That is now checkable from the committed records.

### Step 2 (one private kernel)

The kernel replayed Stage 1 recall and `direction_split` (same seeds/code). TEST indices matched the saved Stage 1 batches in both directions, so scoring continued. Frozen λ was 0.5 (Mistral→Qwen) and 5.0 (Qwen→Mistral). Other arms were not rerun. Recall vectors are in `results/i7/recall_vectors.json`. Replaying the split from those vectors locally reproduces the saved TEST indices. The full ID/fact dump is `results/i7/manifest.json`.

`extra_ids_for_batches` now blocks subjects in VAL, TEST, fit, bg, preserve, DKN, and swap-fit. The old extras (VAL/TEST block only) overlapped other pools as follows. New extras overlap none of those pools.

| Pool | Mistral→Qwen old extras (subject / id) | Qwen→Mistral old extras (subject / id) | New extras, both directions |
| --- | ---: | ---: | ---: |
| VAL | 0 / 0 | 0 / 0 | 0 / 0 |
| TEST | 0 / 0 | 0 / 0 | 0 / 0 |
| fit | 0 / 0 | 4 / 3 | 0 / 0 |
| bg | 0 / 0 | 2 / 1 | 0 / 0 |
| preserve | 0 / 0 | 0 / 0 | 0 / 0 |
| DKN | 0 / 0 | 0 / 0 | 0 / 0 |
| swap-fit | 1 / 1 | 6 / 5 | 0 / 0 |

The Mistral→Qwen leak is dataset index 10000 (`Daniel Darc` / P103 / French), which sits in swap-fit. Qwen→Mistral leaked fit/bg/swap-fit subjects including Google Marketing Platform, IBM 3790, Empire of Japan, Franco Albini, IBM 7030 Stretch, and Chinese Football Association. Because extras are drawn with a sequential RNG, expanding the block changed the entire extra list (18 and 28 facts), not only the leaked rows.

WRONG-SUBJ-DONOR at the frozen λ, three TEST batches:

| Direction | Old WRONG | New WRONG | FULL (frozen Stage 1) | FULL vs new WRONG McNemar |
| --- | ---: | ---: | ---: | --- |
| Mistral→Qwen | 29/300 | 31/300 | 101/300 | n10=87, n01=17, p=1.6726e-12 |
| Qwen→Mistral | 55/300 | 58/300 | 106/300 | n10=69, n01=21, p=3.8818e-07 |

`n10` is FULL hit and WRONG miss. FULL still beats the corrected WRONG-SUBJ-DONOR in both directions. Old vs new WRONG vectors agree on 292/300 and 289/300 (McNemar p=0.727 and 0.549).

Kernel wall 1564.82 s = 0.869 device-hours. I7 total 10.023 / 20 device-hours (wall 5.012 h). Cap for this kernel was 2 wall hours / 4 device-hours; hard stop 13.5 device-hours. Both respected. Pull: `results/i7/i7c_results.json`, `results/i7/manifest.json`, `results/i7/recall_vectors.json`.
