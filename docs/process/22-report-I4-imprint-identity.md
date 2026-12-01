**I4d `AGENT_COMPLETE` (post-hoc)** · I4c reading unchanged

# I4: Does Plato's Imprint transfer knowledge, or only entity identity?

**Owner:** Grok (producer) · **QC:** Codex (I3/I4-QC, combined) · **PM:** Claude
**Branch / worktree:** `interp/i3-identity` in `<repo>`
**Status:** I4d post-hoc controls complete (`results/i4/results.json` → `i4d`, status `AGENT_COMPLETE`), with WRONG-SUBJ-DONOR rescored after a VAL/TEST extra-pool leak. The pre-registered I4c reading is unchanged: smol → q15 **`inconclusive`**, q15 → smol **`invalid`**. I4d numbers are in the I4d section. I4c itself remains `AGENT_COMPLETE`. The long pooled-TEST tables further down are the original I4 run, kept at `results.json` → `superseded_i4`. I4b, I4c, and I4d sections follow those tables.

## Reading (pre-registered, pooled TEST)

| direction | label | why |
| --- | --- | --- |
| q15 → smol | **`invalid`** | I4b stands: the closed-form edit does not preserve SmolLM2. I4c adds a VAL-only gap at λ = 2 and does not score TEST. |
| smol → q15 | **`inconclusive`** | I4c, λ = 2. FULL − SHUF = 25.0 pp (McNemar p = 4.00e-19), so the method replicates, and preservation stays above 80%. FULL − BARE-D = 7.0 pp with bootstrap [0.020, 0.120], below the 10 pp knowledge bar. Absent FULL vs SHUF is 5/28 vs 0/28, p = 0.0625. BARE-D is 72% of FULL's gain over SHUF (74% on dark), below the 80% identity bar. |

Every number below is copied from `results/i4/results.json`.

## Protocol (fixed before TEST)

- Models: Qwen2.5-1.5B (`q15`, rev `8faed761…`) ↔ SmolLM2-1.7B (`smol`, rev `effd688a…`), both directions, MPS fp16, offline pinned snapshots. No new model downloads.
- Data: CounterFact from `https://rome.baulab.info/data/dsets/counterfact.json`, sha256 `d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f` (43 MB, gitignored). Same single-token-answer filter as theirs: 19,471 prompts survive both tokenizers. q15 greedy-correct 3,116; smol 2,760; both-known 2,205.
- Code: Stage 2 from Plato's Imprint commit `26f53a1` vendored in `vendor_imprint/` (MIT). Device is configurable (MPS); dtype is fp16 on MPS (they used bf16); the Woodbury `(m+N_bg)×(m+N_bg)` solve is fp32 on CPU. Hyperparameters kept: edit band 20–80% depth, N_bg = 600, α = 0.5, γ = 0.02, β = 0.8, `eot_bos` sink prefix, λ grid {0.5, 2, 5, 20}.
- Split by **subject**. VAL: 100 facts, seed 0. TEST: three batches of 100, seeds 1, 2, 3, disjoint subjects from VAL and from each other. Target mix 65 dark / 35 absent per batch when the pool allowed; otherwise the natural mix (q15→smol batch 3 is 97 dark; smol→q15 batches 2–3 are 100 dark). Fit 1,200 both-known, bg = first 600 of fit, preserve 200, all disjoint from VAL/TEST subjects.
- **λ is selected on VAL only, per direction, on FULL**, then frozen for every arm on TEST. Rule: argmax VAL FULL overall rate; ties prefer λ = 5.0 then larger λ. TEST is evaluated once at that λ.
- Arms (identical algorithm; only the edit targets change; same `(l_A, l_B)` pairs): FULL, SHUF, BARE-D (bare↔bare map on the same 1,200 subjects), BARE-D-FULLMAP (secondary, off-distribution), SELF-BARE (recipient's own bare-subject trajectory, no donor).
- Bare prompt is `sink_prefix + " " + subject`. Unit-tested: no relation text. Subject last token is ≥ 1 (asserted at load).

Commands:

```text
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-interp/bin/python interp/test_i4.py
PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-interp/bin/python interp/run_i4.py
```

`test_i4 passed`. Official run status `AGENT_COMPLETE`. Patch-and-eval wall 2065.1 s after recall scoring. One model on the GPU at a time.

## Faithfulness

Stage 2 Woodbury on a 10-fact toy batch vs an independent CPU replay of the captured keys. Threshold: max |ΔW| relative diff < 1e-2.

| direction | layer | max \|ΔW\| rel | pass |
| --- | ---: | ---: | --- |
| q15 → smol | mid edit band | 0.000634 | true |
| smol → q15 | 14 | 0.001580 | true |

The later JSON field `faithfulness` is the smol→q15 check (the runner overwrites it per direction). Both checks passed in the run log; both are stored under `faithfulness_by_direction`.

## λ selection (VAL FULL only)

| direction | λ=0.5 | λ=2.0 | λ=5.0 | λ=20.0 | selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| q15 → smol | 0/100 | 0/100 | 0/100 | 0/100 | **5.0** (tie → 5.0) |
| smol → q15 | 21/100 | **24/100** | 23/100 | 23/100 | **2.0** |

TEST was not used to pick λ.

## Pooled TEST (3 batches × 100)

k/n and rate. Paraphrase/neighbourhood/preservation are side metrics on the same batches. Neighbourhood is restricted to neighbor prompts the untouched recipient already got right, as in their Stage 2.

### q15 → smol (λ = 5.0, 14 edit layers) — fp16, superseded by I4b

These rows are the rejected fp16 run (`results.json` → `superseded_fp16`). They are not the current reading.

Transfer pool 911. VAL 65 dark / 35 absent. TEST dark counts 65, 65, 97.

| arm | overall | dark | absent | non-prior | paraphrase | neighbourhood | preservation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FULL | 6/300=0.0200 | 5/227=0.0220 | 1/73=0.0137 | 5/228=0.0219 | 7/600=0.0117 | 20/197=0.1015 | 45/200=0.2250 |
| SHUF | 0/300=0.0000 | 0/227=0.0000 | 0/73=0.0000 | 0/228=0.0000 | 0/600=0.0000 | 0/197=0.0000 | 0/200=0.0000 |
| BARE-D | 0/300=0.0000 | 0/227 | 0/73 | 0/228 | 0/600 | 0/197 | 0/200 |
| BARE-D-FULLMAP | 0/300=0.0000 | 0/227 | 0/73 | 0/228 | 0/600 | 0/197 | 0/200 |
| SELF-BARE | 0/300=0.0000 | 0/227 | 0/73 | 0/228 | 0/600 | 0/197 | 0/200 |

McNemar FULL vs SHUF: n10=6, n01=0, p=0.03125. FULL − SHUF = 2.0 pp. Preservation collapsed (FULL 45/200, every other arm 0/200). That is a collapsed edit.

Relation-before-subject (`before` non-empty): FULL 0/90. Online patching (reference, donor on): FULL 64/300=0.2133, BARE-D 25/300=0.0833. The mapped residual still carries some signal at inference; the closed-form MLP write does not stick in this direction on 1.7B SmolLM2.

### smol → q15 (λ = 2.0, 18 edit layers)

Transfer pool 555. VAL 65 dark. TEST dark counts 72, 100, 100 (absent subjects ran out after batch 1).

| arm | overall | dark | absent | non-prior | paraphrase | neighbourhood | preservation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FULL | 101/300=0.3367 | 96/272=0.3529 | 5/28=0.1786 | 63/210=0.3000 | 124/600=0.2067 | 180/205=0.8780 | 193/200=0.9650 |
| SHUF | 31/300=0.1033 | 31/272=0.1140 | 0/28=0.0000 | 16/210=0.0762 | 37/600=0.0617 | 107/205=0.5220 | 150/200=0.7500 |
| BARE-D | 71/300=0.2367 | 70/272=0.2574 | 1/28=0.0357 | 34/210=0.1619 | 92/600=0.1533 | 160/205=0.7805 | 174/200=0.8700 |
| BARE-D-FULLMAP | 85/300=0.2833 | 81/272=0.2978 | 4/28=0.1429 | 57/210=0.2714 | 94/600=0.1567 | 148/205=0.7220 | 165/200=0.8250 |
| SELF-BARE | 41/300=0.1367 | 40/272=0.1471 | 1/28=0.0357 | 28/210=0.1333 | 124/600=0.2067 | 198/205=0.9659 | 197/200=0.9850 |

Exact McNemar vs FULL: SHUF p=9.13e-13; BARE-D p=0.00105; BARE-D-FULLMAP p=0.0805; SELF-BARE p=2.70e-10.

Paired bootstrap, facts resampled within batch, 1,000 draws:

- FULL − BARE-D: mean 0.0990, 95% [0.0433, 0.1567]
- FULL − SELF-BARE: mean 0.1997, 95% [0.1400, 0.2534]

`before` non-empty (relation text precedes the subject, so the subject token can already carry relation context): FULL 47/109=0.4312, BARE-D 41/109=0.3761, SELF-BARE 25/109=0.2294, SHUF 18/109=0.1651. FULL is ahead of BARE-D here, but the absent-fact McNemar vs SHUF is not significant, so the knowledge label does not fire.

Online patching (reference): FULL 94/300=0.3133, BARE-D 63/300=0.2100. Consolidation FULL (0.3367) is in the same range as online FULL.

BARE-D-FULLMAP (0.2833) sits between BARE-D and FULL. Secondary; the bare donor states through the full-prompt map are off-distribution.

## Why the labels are these labels

Pre-registered rules, applied as written:

1. `no_replication` if FULL − SHUF < 10 pp **or** McNemar p ≥ 0.05, and only when the edit still preserves the recipient. q15→smol does not get that label: preservation collapsed.
2. `knowledge_beyond_identity` needs FULL − BARE-D ≥ 10 pp **and** FULL − SELF-BARE ≥ 10 pp, both with bootstrap lower bound > 0, **and** FULL beats SHUF on strictly-absent facts (McNemar p < 0.05). smol→q15 meets the first three and misses the absent McNemar (p = 0.0625) because only 28 absent TEST facts remained after the subject-disjoint 65/35 draw.
3. `identity_explains` if BARE-D or SELF-BARE reaches ≥ 80% of (FULL − SHUF) overall **and** on dark memories. On smol→q15, BARE-D / FULL gain = 0.1333/0.2333 = 57.1% (dark: 0.1434/0.2390 = 60.0%). SELF-BARE is 14.3% of the overall gain.
4. Anything else is `inconclusive`.

I2b/I3 said entity identity is what the rotation transfers as a residual patch. I4 asks whether Imprint's *weight* write still works when the donor states are identity-only. On the direction where Imprint replicates at 1.5B, identity-only donor states recover more than half of FULL's gain and beating SHUF, and they do not recover enough to meet the 80% identity bar, while the absent-fact test is underpowered. That is inconclusive, not a rewrite of I3.

## Limitations

- Scale is 1.5B ↔ 1.7B, not their Mistral-7B → Qwen2.5-7B pair (they reported 39% recovery of 100 missed facts).
- MPS fp16 vs their CUDA bf16. Woodbury solve is fp32 on CPU (700×700).
- First-token greedy match, as in their Stage 2.
- q15→smol weight edits collapse (preservation 45/200 even for FULL; 0/200 for SHUF). Online patching still shows 21% FULL, so the map is not null; the MLP write is.
- Absent TEST n = 28 on smol→q15 after subject-disjoint sampling. The knowledge clause is then a 5-vs-0 McNemar.
- BARE-D-FULLMAP is off-distribution and secondary.
- `faithfulness` in JSON is the last direction; both directions passed in the run log.

## Files

- `vendor_imprint/` (LICENSE, SOURCE.txt commit 26f53a1, Stage 2 port)
- `interp/run_i4.py`, `interp/test_i4.py`
- `results/i4/results.json` (per-fact hit arrays for every arm/batch)
- `docs/process/22-report-I4-imprint-identity.md`
- `.gitignore`: `data/counterfact.json`, `results/i4/cache/`

I1/I2/I2b/I3 result files were not edited. `PlatosKey/` and `docs/tasks/**` were not edited.

## I4b: SmolLM2 weight-edit numerics (q15 → smol)

**Status:** `BLOCKED`. The sanity gate failed. TEST was not scored. There is no new pooled-TEST reading for this direction.

The fp16 run is not a replication result. Preservation collapsed, so the label is collapsed. That run is kept at `results/i4/results.json` → `superseded_fp16`. smol → q15 was not re-run in I4b.

### Diagnosis (fp16, VAL FULL only)

Source: `results/i4/diagnostics_fp16.json`. Same subject split as I4. TEST prompts were not scored. One FULL edit at each λ in {0.5, 2, 5, 20}.

Pre-edit preservation on the 200-fact set was 199/200. Residuals on 5 preservation prompts were finite. The largest pre-edit residual max-abs was 25632 at hidden index 8 (the sink). After the λ=0.5 edit it was 32336 at hidden index 23, still finite (0 inf, 0 NaN). Preservation after every λ was 0/200.

Nothing overflowed. The first edited layer is rewritten. At λ=0.5, layer 5 has max |ΔW| = 1468.96 and ‖ΔW‖/‖W‖ = 14.526, with 0 nonfinite values after the fp16 cast. The other λ values have the same shape (layer 5 at λ=5.0 is max |ΔW| = 1412.31, ‖ΔW‖/‖W‖ = 13.806). Layers 6–18 are smaller but still O(0.3)–O(1.7) relative to W. Later layers are measured after the layer-5 write.

### Fix

SmolLM2 is loaded in fp32 when it is the recipient (the edit and the evaluation). That is the first option in the brief: fp32 weights, fp32 forward, and the Woodbury add stays in fp32. Donor q15 stays fp16. Stored recipient residuals and MLP keys use the model dtype, so the fp32 forward is not rounded back to fp16 before the solve. Arms, splits, seeds, the λ grid, and the other hyperparameters are unchanged.

q15's numerics path is unchanged (q15 recipient remains fp16; when smol is only the donor it still loads in fp16). smol → q15 was therefore not re-run.

Faithfulness on the fp32 recipient, 10-fact toy batch vs the CPU replay, layer 12: max |ΔW| relative diff `1.8709279459017125e-08`, pass. `test_i4 passed`.

### Gate (fp32, VAL, before any TEST look)

Pre-edit preservation in fp32 on the same 200 facts: 200/200.

| λ | FULL preservation | SHUF preservation |
| ---: | ---: | ---: |
| 0.5 | 0/200 | 0/200 |
| 2.0 | 0/200 | 0/200 |
| 5.0 | 0/200 | 0/200 |
| 20.0 | 0/200 | 0/200 |

SHUF preservation is 0 at every λ. The gate requires ≥ 80% at some λ. **Fail.** `results.json` → `sanity_gate.pass` is false. `directions.q15_to_smol.test_pooled` is null.

fp32 does not shrink the update. At λ=0.5 the two dtypes match. Background leak is ‖ΔW K_bg‖ / ‖W K_bg‖ on the 600 background keys. It is computed in fp32, and again after casting ΔW into the weight dtype. On the fp32 model those two leaks are equal.

| layer | fp16 max \|ΔW\| | fp16 ‖ΔW‖/‖W‖ | fp16 stored nonfinite | fp32 max \|ΔW\| | fp32 ‖ΔW‖/‖W‖ | fp32 bg leak | fp32 stored nonfinite |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1468.96 | 14.526 | 0 | 1472.44 | 14.557 | 0.814 | 0 |
| 6 | 58.99 | 0.398 | 0 | 57.04 | 0.400 | 0.157 | 0 |
| 7 | 27.56 | 1.720 | 0 | 28.39 | 1.722 | 0.052 | 0 |
| 8 | 5.52 | 0.814 | 0 | 5.32 | 0.812 | 0.215 | 0 |
| 9 | 9.47 | 0.818 | 0 | 10.32 | 0.817 | 0.382 | 0 |
| 10 | 3.81 | 0.708 | 0 | 3.58 | 0.709 | 0.446 | 0 |
| 11 | 3.61 | 0.681 | 0 | 3.52 | 0.679 | 0.407 | 0 |
| 12 | 5.50 | 0.624 | 0 | 5.16 | 0.624 | 0.523 | 0 |
| 13 | 4.98 | 0.562 | 0 | 3.64 | 0.559 | 0.755 | 0 |
| 14 | 2.81 | 0.497 | 0 | 3.38 | 0.500 | 0.595 | 0 |
| 15 | 3.70 | 0.467 | 0 | 3.64 | 0.470 | 0.617 | 0 |
| 16 | 5.95 | 0.368 | 0 | 5.98 | 0.368 | 0.671 | 0 |
| 17 | 2.36 | 0.317 | 0 | 2.11 | 0.316 | 0.518 | 0 |
| 18 | 1.59 | 0.265 | 0 | 1.74 | 0.265 | 0.466 | 0 |

Layer 5 is the clean model (first write). Its fp32 background leak is 0.814, so the closed form is not a null-space edit on this recipient. Weights after the add had 0 nonfinite entries. Pre-edit fp32 residual max-abs peaked at 25626 (hidden index 9); after λ=0.5 it peaked at 32406 (hidden index 23); both finite.

bf16, and keeping fp16 while only adding ΔW in fp32, are later options. This run already adds ΔW in fp32 and evaluates in fp32, and the leak is already large in fp32. Those options do not repair a finite update that rewrites layer 5 and moves the background keys. Stopped here.

### Reading

No new TEST reading. q15 → smol stays `invalid` until an edit preserves the recipient. The I4 smol → q15 label was `inconclusive`; I4c re-runs that direction below.

## I4c: split hygiene, smol → q15 re-run, q15 → smol VAL gap

**Status:** `AGENT_COMPLETE`. Seeds, λ grid, edit band, and the Woodbury update are unchanged. VAL and TEST record ids match I4 (`val_ids_unchanged` true, `test_ids_unchanged` true, 3 batches). Fit and preservation are one both-known record per subject, drawn after that same VAL/TEST block. Background is the leading slice of fit (600 of 1,200), so it shares subjects with fit. The four subject-disjointness assertions in `split.ids.assertions` passed. Both-known records left after the VAL/TEST block: 2,195 records, 2,154 subjects. Remaining transfer-pool counts after each batch are in `split.ids.remaining_transfer_pool` (after VAL: 426 dark / 28 absent records).

q15 as recipient stays fp16. SmolLM2 as recipient in the diagnostic stays fp32. One model was on the GPU at a time. Edit-band subject states are memmapped in the module dtype under `results/i4/cache/` (gitignored). Process RSS plus MPS driver stayed at or below 6,559 MB while q15 was the fp16 recipient (6,121 MB on the process that resumed those checkpoints). The fp32 diagnostic peaked at 8,546 MB, of which the driver was 7,186 MB. After each donor release the budget was 638 MB and 614 MB.

Faithfulness, smol → q15, layer 14, 10-fact toy vs the CPU replay: max |ΔW| relative diff 0.001382, pass.

### λ (VAL FULL only)

Pre-edit preservation 200/200. Selected λ = 2.0. λ = 0.5 and λ = 2.0 both scored 26/100; the tie rule keeps the larger λ. λ = 5.0 was 24/100 and λ = 20.0 was 25/100, so they were not in the tie.

| λ | VAL FULL | preservation |
| ---: | ---: | ---: |
| 0.5 | 26/100 | 192/200 |
| 2.0 | 26/100 | 192/200 |
| 5.0 | 24/100 | 194/200 |
| 20.0 | 25/100 | 193/200 |

### Pooled TEST at λ = 2.0 (18 edit layers, fp16 q15)

Preservation below is re-scored on the 200-fact set inside each TEST batch's edit. The JSON field `test_pooled.*.preservation` keeps the last batch. Every FULL batch is above the 0.80 bar (185/200, 189/200, 185/200), so the edit is not `collapsed`.

| arm | overall | dark | absent | non-prior | paraphrase | neighbourhood | preservation (batches) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FULL | 101/300=0.3367 | 96/272=0.3529 | 5/28=0.1786 | 66/210=0.3143 | 119/600=0.1983 | 178/205=0.8683 | 185, 189, 185 / 200 |
| SHUF | 26/300=0.0867 | 26/272=0.0956 | 0/28=0 | 14/210=0.0667 | 49/600=0.0817 | 126/205=0.6146 | 113, 145, 166 / 200 |
| BARE-D | 80/300=0.2667 | 78/272=0.2868 | 2/28=0.0714 | 43/210=0.2048 | 91/600=0.1517 | 179/205=0.8732 | 179, 184, 178 / 200 |
| BARE-D-FULLMAP | 92/300=0.3067 | 89/272=0.3272 | 3/28=0.1071 | 62/210=0.2952 | 108/600=0.1800 | 164/205=0.8000 | 180, 189, 170 / 200 |
| SELF-BARE | 41/300=0.1367 | 40/272=0.1471 | 1/28=0.0357 | 27/210=0.1286 | 126/600=0.2100 | 202/205=0.9854 | 196, 198, 197 / 200 |

McNemar FULL vs SHUF: n10=79, n01=4, p=4.00e-19. FULL vs BARE-D: n10=41, n01=20, p=0.00985. FULL vs SHUF on absent facts: n10=5, n01=0, p=0.0625.

Bootstrap (1,000 resamples, the runner's stratified batch bootstrap): FULL − BARE-D mean 0.0700, 95% [0.0200, 0.1200]. FULL − SELF-BARE mean 0.1996, 95% [0.1467, 0.2500].

BARE-D − SHUF = 0.1800, which is 0.1800/0.2500 = 72% of FULL − SHUF. On dark memories the same ratio is (0.2868−0.0956)/(0.3529−0.0956) = 74%. Both are under 80%. SELF-BARE's share of the overall gain is (0.1367−0.0867)/0.2500 = 20%.

Online patch, same TEST prompts, donor on: FULL 88/300=0.2933, BARE-D 58/300=0.1933.

`knowledge_beyond_identity` fails because FULL − BARE-D is 7.0 pp, under 10 pp, and because the absent McNemar p is 0.0625. `identity_explains` fails the 80% bar. `no_replication` does not apply: FULL − SHUF is 25 pp with p far below 0.05, and preservation stays above 80%. The label is `inconclusive`.

### VAL gap at λ = 2 (no TEST)

Per-layer ‖H_tgt − H_curr‖ / ‖H_curr‖, with H_curr after earlier edit-band writes, and background leak ‖ΔW K_bg‖ / ‖W K_bg‖. Means are over the edit band. First layer is layer 5 in both directions.

| direction | arm | mean gap | mean leak | layer 5 gap | layer 5 leak |
| --- | --- | ---: | ---: | ---: | ---: |
| smol → q15 (fp16, selected λ) | FULL | 0.3555 | 0.0415 | 1.0178 | 0.0504 |
| smol → q15 | SHUF | 0.8371 | 0.1192 | 1.3129 | 0.0711 |
| smol → q15 | SELF-BARE | 0.0743 | 0.0108 | 0.2518 | 0.0150 |
| q15 → smol (fp32, λ = 2 fixed) | FULL | 1.0896 | 0.2333 | 0.9891 | 0.7668 |
| q15 → smol | SHUF | 1.8807 | 0.3450 | 1.0994 | 0.8046 |
| q15 → smol | SELF-BARE | 0.3745 | 0.5998 | 0.6420 | 0.2742 |

On q15 the first-layer FULL leak is 0.050. On SmolLM2 the same FULL arm at layer 5 leaks 0.767, and the band-mean leak is 0.233 against 0.042. SELF-BARE on SmolLM2 is not a null edit: its largest background leak is layer 8, 4.596. That is the same failure I4b reported, measured here at the requested λ = 2, with TEST left unscored. The reading stays `invalid: closed-form edit does not preserve SmolLM2 recipient`.

## I4d: post-hoc controls on all TEST batches (smol → q15)

**Status:** `AGENT_COMPLETE`. These controls were added after QC. They are stored under `results.json` → `i4d`. They do not change the pre-registered I4c reading (`inconclusive` / `invalid`).

Same I4c TEST facts, λ = 2, edit band, fit maps, and preservation set. MPS fp16 Qwen recipient, one model at a time. Original I4d peak RSS+MPS-driver **5,849 MB**. WRONG-SUBJ-DONOR rescore peak **5,699 MB**. Checkpoint per arm per batch under `results/i4/cache/i4d_ckpt/` (gitignored). Seeds, recorded before the run: RAND-DIR 3408 (per layer `3408 + recipient_layer`), WRONG-SUBJ-DONOR 3409, DONOR-KNOWS-NOTHING sample 3410.

Definitions match Codex `qc/i34_adversarial.py` (read-only):

- **RAND-DIR:** recipient current residual plus an isotropic unit direction with the same per-fact, per-layer norm as the FULL gap.
- **WRONG-SUBJ-DONOR:** FULL map on the donor full-prompt state of a relation-preserving subject derangement with no fixed points. TEST batches have singleton relations, so the derangement list borrows extra same-relation facts. Extra donor subjects are disjoint from **all** VAL and TEST subjects (fit and other non-evaluation facts are allowed). The extra ids and subjects are serialized under `i4d.extra_records` / `i4d.extra_ids_used_records`.
- **DONOR-KNOWS-NOTHING:** a new 100-fact sample that both models get wrong, subjects disjoint from VAL/TEST/fit/preservation. Mix 65 dark / 35 absent by recipient rank.

### WRONG-SUBJ extra-pool fix

Codex I4d QC (`docs/reports/I34-QC.md` on `interp/i3-qc`, 1ed7460) **FAIL**ed only because the extra donor pool excluded the current batch's subjects and therefore borrowed VAL index 3575 (batches 1–2) and TEST indices 316 and 665 (batch 1). RAND-DIR and DONOR-KNOWS-NOTHING passed and were not rerun.

The extra pool is now every I4c-band or extracted fact whose subject is outside the 400 VAL∪TEST subjects. A global assert checks that. Extracted extras (not already in the band): 14511 Alexander VII (P39), 14957 William Bernard Ullathorne (P39), 15312 Long Fin Killie (P740). The leaky WRONG-SUBJ arrays, derangement, and comparisons sit at `i4d.superseded_wrong_subj_leaky`. WRONG-SUBJ-DONOR was regenerated on all three TEST batches at seed 3409.

Leaky (superseded) WRONG-SUBJ-DONOR: 57/300=0.1900 (dark 57/272, absent 0/28, `before` 28/109); preservation 188, 186, 186 / 200; per-batch 17, 10, 30. McNemar FULL vs WRONG-SUBJ n10=69, n01=25, p=6.34e-06; WRONG-SUBJ vs SHUF n10=39, n01=8, p=5.54e-06. Bootstrap FULL − WRONG-SUBJ mean 0.1476, 95% [0.0900, 0.2034].

### Pooled TEST (3 × 100, λ = 2)

I4c FULL / SHUF / BARE-D hits are the I4c arrays, not a re-score. RAND-DIR is the original I4d array.

| arm | overall | dark (272) | absent (28) | `before` non-empty (109) | preservation (batches / 200) |
| --- | ---: | ---: | ---: | ---: | --- |
| FULL (I4c) | 101/300=0.3367 | 96/272=0.3529 | 5/28=0.1786 | 44/109=0.4037 | 185, 189, 185 |
| SHUF (I4c) | 26/300=0.0867 | 26/272=0.0956 | 0/28=0 | 17/109=0.1560 | 113, 145, 166 |
| BARE-D (I4c) | 80/300=0.2667 | 78/272=0.2868 | 2/28=0.0714 | 42/109=0.3853 | 179, 184, 178 |
| RAND-DIR | 49/300=0.1633 | 48/272=0.1765 | 1/28=0.0357 | 24/109=0.2202 | 186, 189, 187 |
| WRONG-SUBJ-DONOR | 60/300=0.2000 | 59/272=0.2169 | 1/28=0.0357 | 30/109=0.2752 | 185, 181, 187 |
| WRONG-SUBJ (leaky, superseded) | 57/300=0.1900 | 57/272=0.2096 | 0/28=0 | 28/109=0.2569 | 188, 186, 186 |

Exact McNemar:

| pair | overall | dark | absent | `before` non-empty |
| --- | --- | --- | --- | --- |
| FULL vs RAND-DIR | n10=70, n01=18, p=2.08e-08 | 65 vs 17, p=8.95e-08 | 5 vs 1, p=0.219 | 28 vs 8, p=0.00119 |
| FULL vs WRONG-SUBJ | n10=66, n01=25, p=2.03e-05 | 61 vs 24, p=7.40e-05 | 5 vs 1, p=0.219 | 27 vs 13, p=0.0385 |
| RAND-DIR vs SHUF | n10=38, n01=15, p=0.00219 | 37 vs 15, p=0.00319 | 1 vs 0, p=1.0 | 16 vs 9, p=0.230 |
| WRONG-SUBJ vs SHUF | n10=42, n01=8, p=1.16e-06 | 41 vs 8, p=1.96e-06 | 1 vs 0, p=1.0 | 17 vs 4, p=0.00720 |

Paired stratified bootstrap, 1,000 draws, facts resampled within batch:

- FULL − RAND-DIR: mean 0.1743, 95% [0.1167, 0.2300]
- FULL − WRONG-SUBJ: mean 0.1373, 95% [0.0800, 0.1967]
- BARE-D − RAND-DIR: mean 0.1042, 95% [0.0533, 0.1567]

Per-batch: RAND-DIR 13, 17, 19 / 100 (batch 1 dark 12/72, absent 1/28). WRONG-SUBJ-DONOR 19, 11, 30 / 100 (batch 1 dark 18/72, absent 1/28). Codex's CPU batch-1 figures were RAND-DIR 14/100 (13/72 dark) and WRONG-SUBJ 16/100 (15/72 dark) with a different same-relation sampler; this run uses the derangement in `i34_adversarial.py`.

A gap-sized random direction recovers more than SHUF (16.3% vs 8.7%, p=0.00219) and less than FULL (33.7%, p=2.08e-08). A relation-preserving wrong-subject donor, after the extra-pool fix, does the same (20.0% vs SHUF p=1.16e-06, vs FULL p=2.03e-05). Preservation stays above 80% on every I4d TEST edit.

### DONOR-KNOWS-NOTHING (n=100, both models wrong)

Subjects are disjoint from VAL, TEST, fit, and preservation. Same λ, maps, and edit band as TEST.

| arm | overall | dark (65) | absent (35) | `before` non-empty (21) | preservation |
| --- | ---: | ---: | ---: | ---: | ---: |
| FULL | 4/100=0.0400 | 4/65=0.0615 | 0/35=0 | 2/21=0.0952 | 189/200 |
| SHUF | 1/100=0.0100 | 1/65=0.0154 | 0/35=0 | 0/21=0 | 134/200 |

McNemar FULL vs SHUF: overall n10=4, n01=1, p=0.375; dark p=0.375; absent 0 vs 0, p=1.0. FULL does not beat SHUF when the donor does not know the answer.

### Files

- `interp/run_i4d.py`, control helpers in `interp/run_i4.py`, tests in `interp/test_i4.py`
- `results/i4/results.json` → `i4d` (post-hoc; I4c `readings` untouched; leaky WRONG-SUBJ under `i4d.superseded_wrong_subj_leaky`)
- `docs/process/22-report-I4-imprint-identity.md` (this section)

`test_i4 passed`. `PlatosKey/` and `docs/tasks/**` were not edited.
