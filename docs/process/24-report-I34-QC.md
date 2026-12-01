# I3/I4 independent QC — Phase A and Phase B

**Verdict (after Phase B):** I3 **PASS-WITH-FIXES** — Phase A qualifications remain; the independent CPU fp32 B-lex(nl) and self-swap hook spot matches producer hits on 100/100 pairs. · I4c smol→q15 **PASS-WITH-FIXES** — the CPU fp32 reproduction and controls completed on TEST batch 1; agreement is high for FULL, BARE-D, and SELF-BARE, lower for SHUF, and the controls show weaker dark-fact recovery than FULL. · I4b q15→smol **FAIL (edit blocked)** — the independent CPU fp32 λ=2 preservation rerun reproduced 0/200 preservation for both FULL and the SHUF gate; TEST remains unscored.

This is an adversarial audit of code, saved arrays, synthetic math, and CPU inference. Phase A used no language model or tokenizer. Phase B used CPU fp32 model weights and forward evaluation with an in-process `ru_maxrss` abort at 12.5e9 bytes; the highest completed peak was 10.48 GB. Findings below are ranked by public-claim risk.

## Findings

### Critical

- **I4b remains invalid because the edit erases recipient preservation.** The independent λ=2 CPU fp32 rerun starts at 200/200 preserved facts and ends at 0/200 after FULL; the SHUF sanity gate is also 0/200 against an 80% threshold. The producer correctly left TEST unscored and marked the direction BLOCKED.

### High

- **The earlier q15→smol transfer result is superseded by the I4b preservation failure.** The prior fp16 run's FULL 6/300 versus zero controls was already below the preregistered 10 pp bar, and its update eliminated preservation. The fp32 fix also eliminated preservation (0/200 after edit), so that earlier transfer signal cannot support a valid consolidation claim.
- **I3's headline “identity baseline” interpretation is too strong causally.** With newline sink, B-lex is very high and near self-swap in aggregate and strata, but B-lex is a recipient-model bare-subject activation patched into a relation prompt. It is a strong identity-conditioned baseline; it does not establish that the *rotation* transfers identity as its unique or principal causal content. The I3 layer pair was selected to maximize VAL rotation [run_i2b.py:672](<repo-relative path>), then compared against an identity baseline evaluated at that chosen B layer. This is a valid fixed-cell comparison, but not an identity-aware layer-selection control.
- **The earlier fit/preservation split concern is resolved in the current I4c code and artifact.** `one_record_per_subject` deduplicates the both-known pool, and assertions check VAL, each TEST batch, fit, and preservation for uniqueness and pairwise subject disjointness. Serialized IDs confirm those assertions. Background is explicitly the leading 600 fit records, so it overlaps fit by design and is disjoint from VAL, TEST, and preservation.

### Medium

- **Batch 3 mix is pool exhaustion, not a hidden change of target or coding error.** `pick_facts` requests up to 35 absent subjects then fills the remainder from dark candidates, with a `used` set shared across VAL and all test batches [run_i4.py:133](<repo-relative path>), [run_i4.py:574](<repo-relative path>). Saved outcomes match depletion: q15→smol has 97 dark / 3 absent in batch 3; smol→q15 has 72/28 in batch 1 then 100/0 in batches 2–3. It is subject-level depletion, but exact remaining candidate-subject counts are not logged.
- **The I4 bare prompts are relation-free in code, but not fully independently token-checked here.** `bare_prompt` literally sets `before=" "`, `after=""`; the only non-subject text is the sink prefix, which is prepended in `LM.full_text`. Its smoke assertion checks these fields and last subject position for at most 32 records [run_i4.py:102](<repo-relative path>). No tokenizer was loaded in this no-model phase, so the runtime token-position assertion was reviewed but not rerun. BARE-D fits bare→bare on `train_idx` only [run_i4.py:631](<repo-relative path>), and all arms share `lp`, `edit_layers`, `K_bg`, β, and λ within each TEST batch; the target builder changes only source/target representations [run_i4.py:237](<repo-relative path>), [run_i4.py:684](<repo-relative path>).
- **Pooling the three TEST batches is valid for fact-level marginal rates and exact paired tests:** saved IDs and subjects show no repeated facts or subjects across batches and no overlap with VAL. The batches do come from a finite candidate pool sampled sequentially without replacement, so they are not independent samples from an unlimited population. The stratified bootstrap correctly resamples within batch, but does not capture uncertainty from candidate-pool exhaustion or new pool construction.
- **I3's “rotation below B-lex” is not an independent success criterion for identity.** At the selected P2 cells, rotation is below newline B-lex in both directions, which is expected when comparing transfer against an effective within-recipient identity baseline. The useful question is how close B-lex(nl) is to self-swap: P2 q15→smol 486/590=.824 vs 512/590=.868 overall (single-token .848 vs .927; multi-token .801 vs .811); P2 smol→q15 443/590=.751 vs .798 overall (single .777 vs .832; multi .725 vs .765). These support “near self-swap,” with notable single-token gaps, rather than equivalence.

### Low

- Vendored and upstream mathematical routines match on synthetic data; device/dtype portability changes are meaningful and listed below. The vendored default `BATCH=8` differs from upstream `BATCH=32` (a throughput/memory change, not an equation change). The `eval_patch` prefix masking and `allow_mask_pos0` branches are semantically identical in the compared source.

## Independent numerical re-implementation

New code: [qc/i34_phase_a.py](<repo-relative path>). It performs an independent NumPy SVD/Procrustes derivation, an independent whitened α/γ derivation, and an independent NumPy sequential Woodbury solve; it then compares outputs with both vendored and upstream functions. The upstream code hard-calls CUDA; for synthetic-only comparison the script redirects `Tensor.cuda()` to CPU. No model construction or weights were touched.

| Check | Independent known answer / reference | Vendored max relative difference | Upstream max relative difference |
|---|---:|---:|---:|
| centered, scaled orthogonal Procrustes (known synthetic transform) | known transform residual 2.91e-10 | 2.59e-7 | 2.59e-7 |
| whitened Procrustes α=.5, γ_frac=.05 | independent NumPy result | 4.18e-7 | 4.18e-7 |
| sequential Woodbury ΔW (m=5, d=8, n_bg=13, λ=2, β=.8, eye=.05) | independent NumPy solve | 8.80e-6 (max abs 9.26e-6) | 8.80e-6 (max abs 9.26e-6) |

### Vendored vs upstream semantic differences

Compared `interp/vendor_imprint/stage2.py` with upstream `scripts/run_h60.py` at commit 26f53a1, focusing on Stage 2 code:

1. Device: upstream hardcodes CUDA for tensor/model operations; vendored `LM` has configurable `device` and moves model/tensors accordingly.
2. Model dtype: upstream loads bfloat16; vendored defaults to configurable fp16 (I4 explicitly sets fp16). Numerics can differ from upstream.
3. Procrustes inputs: upstream `.cuda().float()`; vendored detaches and casts fp32 on CPU before SVD.
4. Woodbury: same equations and ordering; upstream solve is on CUDA fp32, vendored solve is CPU fp32. Transfer of updated weight returns to parameter device/dtype in both.
5. Loading: vendored accepts revision and `local_files_only`; upstream loads the named path without those pin/offline kwargs.
6. Attention implementation: vendored tries SDPA and falls back if rejected; upstream directly requests SDPA.
7. Batch default: upstream `BATCH=32`, vendored `BATCH=8`, with vendored per-instance override.
8. `eval_patch` prefix-mask calculation and position-zero exception are unchanged. Sink prefix options and subject-span logic are unchanged in the relevant compared code. No extra masking change was found.

These portability changes do not establish equivalence to the producer's MPS fp16 run; the Phase B batch-1 agreement table below provides the separate CPU/MPS comparison.

## I4 data, arms, λ, and statistics

- `donor-right/recipient-wrong` selection is `ok_A & ~ok_B` [run_i4.py:568](<repo-relative path>). Recall and answer scoring use `LM.full_text`, so the selected sink mode is applied consistently during recall/evaluation. `pick_facts` partitions by donor rank `<=10` versus `>10`, with a requested 35 absent / 65 dark allocation, subject exclusion, and fallback to remaining pool.
- Saved VAL selected sweep is FULL-only; the selection routine maximizes VAL FULL overall rate and ties prefer λ=5 then larger λ [run_i4.py:251](<repo-relative path>), [run_i4.py:702](<repo-relative path>). The TEST loop applies only the frozen selected λ; no λ sweep over TEST appears [run_i4.py:707](<repo-relative path>).
- Independent pooled rates and exact two-sided McNemar recomputation from per-fact arrays:

| Direction | FULL | SHUF | BARE-D | BARE-D-FULLMAP | SELF-BARE | FULL vs SHUF exact p |
|---|---:|---:|---:|---:|---:|---:|
| q15→smol | 6/300 (2.0%) | 0/300 | 0/300 | 0/300 | 0/300 | .03125; 6 vs 0 discordant |
| smol→q15 | 101/300 (33.67%) | 31/300 (10.33%) | 71/300 (23.67%) | 85/300 (28.33%) | 41/300 (13.67%) | 9.13e-13; 86 vs 16 discordant |

- Independent stratified paired bootstrap, 1,000 draws with replacement within each of the three batches: smol→q15 FULL−BARE-D mean .09899, 95% [.04333,.15667]; FULL−SELF-BARE mean .19974, 95% [.14000,.25342]. These reproduce the report to rounding. The exact absent comparison is 5 vs 0 of 28, p=.0625; the preregistered knowledge label therefore correctly does not fire. The reading logic in code matches the written thresholds; the producer's summary correctly says inconclusive in smol→q15 and no_replication in q15→smol.
- Fact/subject overlap recomputation: per direction, VAL=100 unique subjects; TEST=300 unique subjects and 300 unique records; zero VAL/TEST intersection and zero TEST cross-batch repeat. The report correctly notes overlapping source pools as a caveat, but saved evidence does not include train/preserve/background IDs.

## I3 independent array/statistics audit

- `lex_encode(..., sink_prefix=None)` preserves the original bare subject prompt path; newline/eot explicitly prefix it, and code asserts last subject position ≥1 for every prefixed extraction [run_i2.py:159](<repo-relative path>), [run_i3.py:148](<repo-relative path>). The position-zero statement is code-supported; I did not load tokenizers to independently inspect token IDs/positions.
- I independently summed the raw per-pair hits and recomputed source-subject clustered bootstrap differences using the saved pair subjects (1,000 draws, seed offset +70). All five B-lex(nl) rates, all five rotation rates, and all five bootstrap intervals match the report at displayed precision. P2 q15→smol: rotation 358/590=.60678, B-lex(nl) 486/590=.82373, difference −.21695; clustered 95% [−.28904,−.14673]. P2 smol→q15: 266/590=.45085 vs 443/590=.75085, diff −.30000; CI [−.38737,−.21697].
- B-lex(none) hit arrays match I2b exactly per the producer's stored regression record (`n_diff=0` all five); that is a serialized comparison, not a fresh model re-patch. No re-patching is permitted in Phase A.
- The core inferential caution: B-lex(nl) is within-recipient identity conditioned on a bare prompt. For any lossy map, rotation need not exceed the recipient's own identity baseline. The informative comparator is self-swap and per-stratum closeness, which is substantial but not equality in single-token strata.

## Claims audit (producer reports)

| Producer claim | QC verdict | Evidence / qualification |
|---|---|---|
| I3 “sink-safe B-lex raises single-token identity baseline” | Supported descriptively | Raw arrays show large rise, e.g. P2 q15→smol 22/289=.076 (none) to 245/289=.848 (nl). “Identity baseline” is an interpretation, not a causal decomposition. |
| I3 “puts overall B-lex at or above rotation on every direction” | Supported | Independent raw hit sums confirm all five directions. |
| I3 “I2b gap was a sink artifact on single-token subjects” | Overstated | Sink prefix changes B-lex materially, but this alone cannot establish the entire prior rotation-vs-identity gap was caused by sink behavior. |
| I3 “shared-key bar ... still fails” | Supported | Saved/recomputed bar values fail `holds_with_multi` in all directions. |
| I3 “transfer is not a sink artifact of unprefixed relation prompt” (P2 robustness) | Supported narrowly | Newline-prefixed full-prompt selected-cell rotation is 406/590 and 347/590; controls ≤5% in stored arrays. Does not generalize beyond selected cells / tested models.
| I3 “B-lex(nl) ≈ self-swap” | Supported with qualification | Close overall and particularly multi-token P2; gaps remain, especially single-token. “≈” needs explicit tolerance/interval. |
| I4 “q15→smol no replication” | Supported for the superseded fp16 result | The 2 pp result (exact p=.03125) was below the preregistered 10 pp threshold, and preservation collapsed. I4b remains invalid after the fp32 rerun. |
| I4 “smol→q15 inconclusive” | Supported | Recomputed pooled rates, paired intervals, and absent exact test confirm stated rule. |
| I4 “subject-disjoint splits” | Supported with background qualification | Current I4c deduplicates the both-known pool, asserts one record per subject and pairwise disjointness for VAL/TEST/fit/preservation, and serializes the IDs. Background is a leading subset of fit, so it is not disjoint from fit. |
| I4 “bare arm has no relation text; BARE-D fit subjects only” | Supported as code path | Prompt constructor is literal bare subject plus sink; map inputs use `train_idx`. Runtime tokenizer positions were not rerun here. |
| I4 “only target differs among arms” | Supported with caveat | Targets differ by arm; same layer pairs, edit layers, K_bg, λ and β flow through the common update/evaluation route. SHUF additionally permutes fitted target rows when fitting its map, as intended negative control. |
| I4 “VAL-only λ / one TEST evaluation” | Supported by code | VAL loop fits FULL across λ; TEST loop uses selected λ. It evaluates 3 distinct test batches, each once per arm, rather than one aggregate call. |
| I4 “pool exhaustion explains absent shortage” | Supported as code-consistent inference | Subject-exclusion and fallback explain the observed natural mixes. Exact pool inventory is not logged, so the causal account is plausible and mechanically consistent, not directly measured. |
| I4 “online vs consolidation / MLP write collapse” | Supported as reported empirical result, not fully independently reproduced | Phase B independently reproduced one consolidated TEST batch and the I4b preservation failure; it did not independently rerun the online-vs-consolidated comparison. |

The audit covers substantive claim sentences in the two producer reports, grouping repeated table cells and protocol assertions by claim. It does not treat file lists, environment inventories, or commands as scientific claims.

## What a hostile reviewer would say

A hostile reviewer can fairly say the I3 identity result is a powerful baseline but the report sometimes slides from “recipient identity alone can perform well after a newline sink” to “rotation transfers identity,” without a causal separation or explicit equivalence margin. The current I4c split concern is resolved by the producer's deduplication, assertions, and serialized IDs. The reviewer would be right to point out that DONOR-KNOWS-NOTHING cannot be tested on the frozen smol→q15 TEST batch: all 100 cases are donor-right/recipient-wrong by construction. The reviewer would also be right that relation-preserving wrong-subject donor targets recover some dark facts, though fewer than FULL. They would be wrong to claim a TEST λ sweep occurred: λ=2 was selected on VAL and then frozen for TEST.

## Phase B (steps 7–10): CPU fp32 runs under the raised RSS cap

The PM raised the process abort threshold to **12.5e9 bytes peak RSS** (host watchdog: 13 GB). All runs used batch size 4, pinned local weights, and CPU fp32 recipient weights/forward evaluation where specified. The producer worktree and cache files were read-only. New result/checkpoint files were written under `qc_out/<output>; producer MPS arrays were used only as agreement references. Highest completed peak RSS was **10.48 GB**.

### Completed artifact audit

New code: [qc/i34_phase_b_artifact_audit.py](<repo-relative path>). It independently checks serialized subject/record sets, ordered arm IDs, hit-array sums, and final bare-cache metadata. Run result: PASS. Current I4c split IDs establish one record per subject in VAL (100), fit (1,200), preservation (200), and each TEST batch (100 × 3), with subject-disjointness across those sets. Background is the first 600 fit records and therefore overlaps fit by design; it is disjoint from VAL, TEST, and preservation. Both smol→q15 bare bands are schema v3, `prompt_form: bare`, with pinned revisions and the expected layers. The q15→smol producer sanity gate remains false and its `test_pooled` remains null.

### Step 7 — smol→q15, TEST batch 1, λ=2

The independent CPU run reached TEST batch 1 (100 facts) and saved per-arm checkpoints. The ordered fact IDs match the producer batch exactly. CPU FULL was 33/100; producer MPS fp16 FULL was 31/100.

| Arm | CPU fp32 | Producer MPS fp16 | Hit agreement | Discordant (CPU only / producer only) | Cohen’s κ |
|---|---:|---:|---:|---:|---:|
| FULL | 33/100 | 31/100 | 98/100 | 2 / 0 | 0.954 |
| SHUF | 6/100 | 3/100 | 97/100 | 3 / 0 | 0.653 |
| BARE-D | 18/100 | 19/100 | 97/100 | 1 / 2 | 0.901 |
| SELF-BARE | 8/100 | 8/100 | 100/100 | 0 / 0 | 1.000 |

The run reused pinned producer activation bands as map-fit inputs, then independently fit, edited, and scored with CPU fp32 q15. The two previously observed CPU VAL runs were FULL 25/100 with preservation 192/200 and FULL 24/100 with preservation 193/200; producer VAL was 26/100 with preservation 192/200. These are close but not identical, so the reproduction supports the qualitative result while showing small backend/numerical differences.

Saved summary: `qc_out/<output>; arm checkpoints: `qc_out/<output>

### Step 8 — adversarial controls on the same 100 facts

| Arm | All hits | Dark hits (n=72) | Absent hits (n=28) |
|---|---:|---:|---:|
| FULL | 33/100 | 28/72 | 5/28 |
| SHUF | 6/100 | 6/72 | 0/28 |
| RAND-DIR | 14/100 | 13/72 | 1/28 |
| WRONG-SUBJ-DONOR | 16/100 | 15/72 | 1/28 |

RAND-DIR used a random direction per fact and layer with the same norm as the FULL residual gap. It raised dark hits from 6/72 under SHUF to 13/72, but the paired difference was not significant by exact McNemar (15 discordants; two-sided p=.118); it remained below FULL (13/72 vs 28/72, p=.0041). A gap-sized perturbation can recover some dark facts, but these data do not show that it matches donor-informed FULL targets.

WRONG-SUBJ-DONOR used donor full-prompt states from another subject with the same relation. It recovered 15/72 dark facts, above SHUF's 6/72 (15 discordants; p=.035) but below FULL's 28/72 (27 discordants; p=.019). This weakens a claim that only the correct subject-specific donor state can help; it does not erase FULL's additional recovery.

DONOR-KNOWS-NOTHING was **not estimable on this same batch**: the frozen selector chooses donor-correct/recipient-wrong facts, and the recall arrays confirm donor correct 100/100, recipient correct 0/100, and both wrong 0/100. That control needs a separate both-wrong sample and cannot be answered without changing the requested facts. Peak RSS was **9.67 GB**. After all control checkpoints were saved, the larger entrypoint exited in its unrelated q15→smol gap diagnostic, which attempted to rewrite an fp32 activation band in the read-only producer cache; this did not affect the controls. Summary: `qc_out/<output>; checkpoints: `qc_out/<output>

### Step 9 — I3 P2 q15→smol hook spot, first 100 pairs

The independent hook recomputed newline-prefixed B-lex vectors and full-prompt self-swap vectors on CPU fp32, then patched the selected recipient layer (index 10) on the target prompt. Both hit arrays match the producer arrays exactly on the first 100 of 590 P2 test pairs.

| Control | CPU fp32 | Producer | Agreement |
|---|---:|---:|---:|
| B-lex(nl) | 77/100 | 77/100 | 100/100 |
| Self-swap | 96/100 | 96/100 | 100/100 |

Peak RSS was **10.48 GB**. Summary: `qc_out/<output>; hook harness: [qc/i34_phase_b_step9.py](<repo-relative path>).

### Step 10 — I4b q15→smol preservation, λ=2

The CPU fp32 SmolLM2 recipient started with 200/200 preservation hits. After the FULL λ=2 edit, VAL transfer was 0/100 and preservation was 0/200. The SHUF sanity gate also scored preservation at 0/200 (threshold 80%), so it failed before TEST. Peak RSS was **9.93 GB**, below the cap. The run reused q15→smol gap activation bands read-only; weight editing and preservation forwards were CPU fp32. TEST remained unscored, consistent with the producer's BLOCKED gate.

Saved result: `qc_out/<output>; harness: [qc/i34_phase_b_step10.py](<repo-relative path>).

### Step status

| Step | Status | QC result |
|---|---|---|
| 7. smol→q15 CPU reproduction at λ=2 | **Completed; batch 1** | Exact ordered 100 TEST IDs; κ: FULL .954, SHUF .653, BARE-D .901, SELF-BARE 1.000. Peak 9.31 GB. |
| 8. RAND-DIR, WRONG-SUBJ-DONOR, DONOR-KNOWS-NOTHING | **Completed / not estimable** | RAND-DIR 13/72 dark; wrong-subject donor 15/72; FULL 28/72. Both-wrong control had n=0 because all 100 frozen facts were donor-right/recipient-wrong. Peak 9.67 GB. |
| 9. I3 B-lex(nl) and self-swap, 100 pairs | **Completed** | Both CPU fp32 hit arrays matched producer exactly (100/100 agreement each). Peak 10.48 GB. |
| 10. I4b source/gate review | **Artifact review complete** | SmolLM2 recipient fp32 fix is present; producer gate remains false and `test_pooled` null. |
| 10. I4b q15→smol CPU fp32 preservation at λ=2 | **Completed; gate failed** | FULL preservation 0/200 and SHUF gate 0/200 after 200/200 before edit. Peak 9.93 GB; TEST not scored. |

**Hostile-reviewer assessment:** A reviewer can fairly say step 7 covers only TEST batch 1 and CPU/MPS arm agreement is weaker for SHUF than for the other requested arms. They can also fairly say the same-batch DONOR-KNOWS-NOTHING control is impossible by construction, and that a relation-preserving wrong-subject donor recovers more dark facts than SHUF. They cannot claim an arbitrary same-norm direction matched FULL: RAND-DIR recovered 13/72 dark facts versus FULL's 28/72. The I3 causal interpretation remains qualified as above, though the 100-pair hook replication matched exactly. The independent I4b preservation check confirms that the edit remains unusable and TEST was correctly left unscored.

## I4d audit (commit `36672fe`)

**Verdict: FAIL.** The independent audit read the requested commit's `interp/run_i4.py` and `interp/run_i4d.py`, the task spec, and `<repo-relative path> → `i4d`. No model was loaded. The post-hoc rates and inference are reproducible from the saved arrays, and DONOR-KNOWS-NOTHING satisfies its stated sample criteria. WRONG-SUBJ-DONOR's extra pool is not leakage-free, so the main three-batch adversarial control does not pass QC as constructed.

### Definitions and donor-pool leakage

The `rand_dir_targets` and `wrong_subject_source_indices` helpers in commit `36672fe` match `qc/i34_adversarial.py`: RAND-DIR matches the FULL-gap norm independently per fact and layer, and the seeded within-relation mapping rotates until every destination has a different-subject source (no fixed points). The producer applies RAND-DIR with seed `3408 + recipient_layer`; this is a deterministic per-layer seed extension of the QC helper. The serialized mappings preserve relation and change subject for their test destinations.

The exception is the pool supplied to the derangement. I compared the saved `wrong_subject_derange[*].extra_ids` (prompt indices) with the saved VAL and TEST prompt-index lists. The extras include VAL index **3575** (batches 1 and 2) and TEST indices **316** and **665** (batch 1). These are borrowed same-relation donor facts from the construction's pool, so those derivations are exposed to VAL/TEST subjects. The additional id **4334** is outside the saved VAL/TEST index lists; the special extra itself is not an index collision. However, excluding only the current batch's subjects in `extra_facts_for_derange` does not establish global subject disjointness for any extra, and the colliding borrowed indices already establish leakage. The producer needs to rebuild the extra pool after excluding all VAL and TEST subjects (including across batches), then regenerate and rescore WRONG-SUBJ-DONOR. The current WRONG-SUBJ-DONOR rates and comparisons should be treated as invalid pending that rerun.

### DONOR-KNOWS-NOTHING

The saved sample has 100 unique subjects and zero subject overlap with VAL, any TEST batch, fit, or preservation. The selection path uses `donor_knows_nothing_mask = ~(donor_correct | recipient_correct)` and asserts both correctness flags are false for every selected fact. Its saved recipient-rank split is 65 dark / 35 absent. This meets the specified both-wrong and subject-disjoint criteria. The serialized result does not include per-fact correctness flags, so the both-wrong check is verified from the commit's selection/assertion path, not independently from a persisted eligibility array.

### Independent array recomputation

I recomputed every pooled rate field from its saved hit array, exact two-sided McNemar tests, and the 1,000-draw within-batch paired bootstrap using the recorded seeds. All pooled rate fields (including non-prior, paraphrase, neighbourhood, before-empty, and preservation) match their arrays. The main rates match the report: FULL 101/300 (dark 96/272, absent 5/28, before-nonempty 44/109); SHUF 26/300 (26/272, 0/28, 17/109); BARE-D 80/300 (78/272, 2/28, 42/109); RAND-DIR 49/300 (48/272, 1/28, 24/109); WRONG-SUBJ-DONOR 57/300 (57/272, 0/28, 28/109). Preservation counts also match the published per-batch arrays: RAND-DIR 186, 189, 187 / 200; WRONG-SUBJ-DONOR 188, 186, 186 / 200.

The exact overall McNemar results recompute to FULL vs RAND-DIR `n10=70, n01=18, p=2.078e-8`; FULL vs WRONG-SUBJ-DONOR `69, 25, p=6.339e-6`; RAND-DIR vs SHUF `38, 15, p=.002190`; and WRONG-SUBJ-DONOR vs SHUF `39, 8, p=5.540e-6`. The dark, absent, and before-nonempty strata also match the JSON. All seven stored comparison blocks and all four strata per block have bootstraps that reproduce from their paired arrays and seeds. The three requested paired stratified bootstrap intervals are FULL−RAND-DIR `0.1743 [0.1167, 0.2300]`, FULL−WRONG-SUBJ `0.1476 [0.0900, 0.2034]`, and BARE-D−RAND-DIR `0.1042 [0.0533, 0.1567]`. These are arithmetically correct but the comparisons involving WRONG-SUBJ-DONOR inherit the donor-pool leakage above.

For DONOR-KNOWS-NOTHING, FULL is 4/100 and SHUF 1/100; the exact overall McNemar result recomputes to `n10=4, n01=1, p=.375`. Dark is 4/65 vs 1/65 (`p=.375`), absent is 0/35 vs 0/35 (`p=1`), and before-nonempty is 2/21 vs 0/21 (`p=.5`). The saved rates and intervals match their hit arrays.

### Batch-1 CPU comparison

The independent Phase B CPU fp32 control run recorded RAND-DIR 14/100 (13/72 dark, 1/28 absent) and WRONG-SUBJ-DONOR 16/100 (15/72, 1/28); I4d records 13/100 (12/72, 1/28) and 17/100 (17/72, 0/28). These are small, directionally mixed one-to-three-hit differences. RAND-DIR used the same norm-matching definition, while I4d derives its random seed separately for each recipient layer; the CPU and producer also differ in fp32 versus MPS fp16 execution. WRONG-SUBJ-DONOR's I4d mapping uses the QC seeded rotation/derangement rather than the CPU run's earlier same-relation sampler. The saved data do not isolate the contribution of seed, sampler, and numerical backend, so the batch-1 discrepancies should be attributed to those protocol/backend differences together rather than to a single cause. The I4c reference arrays and all pooled counts/statistics agree with the report.

## I4d re-audit (producer fix `c1822ac`)

**Verdict: PASS.** No model was loaded. I inspected the producer diff and current `interp/run_i4.py` / `interp/run_i4d.py`, then recomputed statistics from `<repo-relative path> → `i4d`. The old FAIL entry above describes the superseded leaky run; the fixed run is now the active `i4d` result.

### Extra-pool disjointness and derangement

`run_i4d.py` builds `eval_subjects` from VAL and every TEST batch, passes that union into both extra-pool builders, and calls `assert_extra_subjects_disjoint` on the extracted extras, the full donor pool, and the actually used sources. `run_i4.py` implements the subject-membership assertion. In the artifact, all 1,403 `extra_pool_records` and all 17 `extra_ids_used_records` serialize `id`, `subject`, and `rel`; I independently found zero subject overlap between the serialized pool or used extras and the 300 TEST subjects across all batches. The 17 actually used records match `extra_ids_used`, and each per-batch `extra_records` list is serialized with subject and relation. The artifact does not separately serialize VAL subjects, so the VAL side is evidenced by the producer's global VAL+TEST construction and explicit assertions rather than a stand-alone artifact-side set comparison.

The three saved mappings have 9, 5, and 3 extras, and their source-position arrays have zero fixed points. All 300 TEST destinations map to a different-subject source. Relation preservation follows the producer's grouping by relation in `wrong_subject_source_indices`; `wrong_subject_sources_for_batch` also explicitly checks each destination/source relation and subject. The new globally disjoint pool and actual source list are both checked by the subject assertion before scoring.

### Recomputed fixed-run results

WRONG-SUBJ-DONOR is **60/300 (20.0%)** overall, **59/272** dark, **1/28** absent, and **30/109** before-nonempty. From the saved hit arrays, exact two-sided McNemar gives FULL vs WRONG-SUBJ `n10=66, n01=25, p=2.0283e-5`; WRONG-SUBJ vs SHUF gives `n10=42, n01=8, p=1.1636e-6`. Recomputing the 1,000-draw stratified paired bootstrap for FULL−WRONG-SUBJ with the producer seed (`SEED+160`) gives mean **0.1373**, 95% percentile interval **[0.0800, 0.1967]**. These values match the stored comparison arrays/statistics.

The fix-only branch skips the other I4d arms and retains the prior DONOR-KNOWS-NOTHING block. The saved RAND-DIR remains 49/300, while DONOR-KNOWS-NOTHING remains 100 cases with FULL 4/100 and SHUF 1/100; these arms were not regenerated by the fix path. The wrong-subject TEST IDs also remain the same 300 frozen I4c IDs.
