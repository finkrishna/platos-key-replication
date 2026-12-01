# I1 independent QC

**Verdict: PASS-WITH-FIXES**

I found no wrong hook site or scoring-token implementation, and the central observation that subject-state swaps transfer answers at early layers is reproducible. I2 can use the curve as a calibration reference with the qualifications below. I2 should not treat the pooled peak as a universal or held-out ceiling.

## Scope and reproduction

I read the task brief, the inspection report, the implementation, the committed probe/split data, and `results/i1/results.json`. The branch is `interp/i1-qc`, based on I1 commit `8184933` (QC brief commit `95ca6ca`). No producer code or committed I1 report was edited.

I created `.venv-qc/` with Homebrew Python 3.11.15 and the pinned `interp/requirements.txt`. The requested offline flags were set. This runtime has no available MPS backend, so the independent run used CPU fp32. I ran a full 0.5B analysis from a scratch copy of the runner under `/tmp/i1qc`, writing all outputs under `/tmp/i1qc`; only the model list and its two-model tokenizer guard were adjusted in that scratch copy to run the 0.5B alone. I did not reproduce the full 1.5B analysis.

The hook test passed on CPU fp32: round-trip max logit difference `0.0`, zeroed-last-token difference `17.8433`, and 24 layers. The committed MPS fp16 figures are `0.0` and `17.8594` ([results.json:101–105](../../results/i1/results.json)). The test confirms the hook is live; this QC run does not independently confirm the MPS fp16 figures.

### 0.5B result diff

Tolerance used for cross-backend numeric comparison: absolute difference at most `0.02` for probabilities and rates, `0.05` for correlations; at most 10% relative for median ranks; and at most 11% relative for the mean IG delta. Counts and retained IDs have no numeric tolerance. These probability/rate/correlation/delta summaries fall within those numeric bounds, but the retained set and exact peak layer do not match exactly.

| Measure | Committed MPS fp16 | QC CPU fp32 | Difference / result |
| --- | ---: | ---: | --- |
| Retained probes | 137 | 138 | One additional CPU item: `country_currency:netherlands` |
| Lens median rank, maximum relative layer difference | — | — | 8.6%; maximum absolute difference 1,803.5 |
| Lens median probability, maximum absolute layer difference | — | — | 0.00459 |
| Trace heatmap mean probability, maximum absolute cell difference | — | — | 0.00798 |
| Trace indirect effect, maximum absolute cell difference | — | — | 0.0357 |
| Subject-swap peak | index 3, 0.8367 | indices 2 and 3 tied, 0.8367 | Peak is within one layer; rates differ by at most 0.020 across layers |
| Swap control rates, maximum absolute difference | — | — | Cross-relation 0.0067; random 0.0083; non-subject 0.0083 |
| IG mean Spearman | −0.2616 | −0.2631 | 0.0016 |
| IG mean absolute delta | 38.62 | 42.49 | 10.0% relative |

The clean and corrupted answer probabilities were `0.3376` and `0.00778` in the committed result, versus `0.3368` and `0.00816` in the CPU run. The corruption baseline is therefore low. The embedding standard deviation and sigma matched exactly. The official 0.5B result and counts are in [results.json:99–100](../../results/i1/results.json), with the retained list at [results.json:104–242](../../results/i1/results.json); the committed swap peak and IG summary are at [results.json:7271–7300](../../results/i1/results.json).

This is a successful approximate reproduction of the broad curves, not an exact reproduction across hardware and dtype. The one-item retention change also changes the pair population and pair exclusions, so the aggregate swap comparison is not a same-pairs comparison. The producer’s claimed exact agreement between its two MPS runs cannot be independently checked from the single committed result file.

## Findings

### Sev2 — Do not use the pooled peak as a universal I2 ceiling

The report calls the pooled peak “the self-swap ceiling for I2” ([I1-inspection-harness.md:15](I1-inspection-harness.md:15), [I1-inspection-harness.md:140–145](I1-inspection-harness.md:140)). It is a descriptive reference for this retained set, pair cap, prompt, answer-token metric, and intervention. It is not an upper bound on a different I2 intervention. I1 computes its curves on every retained item even though it also created fit/test subject partitions ([I1-inspection-harness.md:11](I1-inspection-harness.md:11)); using the pooled curve to choose a site and then evaluating on the same subjects would expose the test subjects to site selection.

**Reproduction:** I recreated the committed 0.5B pair IDs exactly and reran the main condition on CPU fp32 across all layers. In the 600 pairs, pairs with single-token source and target subjects peak at index 2 with `320/328 = 97.6%`; pairs with either side multi-token peak at index 9 with `194/272 = 71.3%`. Source-multi pairs peak at index 9 (`135/175 = 77.1%`). For the 1.5B, the pair IDs also matched exactly: both-single pairs peak at index 3 (`308/314 = 98.1%`), while either-multi pairs peak at index 5 (`245/286 = 85.7%`); source-multi pairs peak at index 5 (`180/202 = 89.1%`). The pooled peaks remain early, but the 0.5B multi-token curve peaks later. These subgroup outcomes are not stored in the committed JSON; they come from the targeted read-only replay. The main target and success comparison are implemented at [subject_swap.py:146–150](../../interp/subject_swap.py:146) and [subject_swap.py:182–188](../../interp/subject_swap.py:182).

At one-token subjects, the intervention replaces the only subject token’s residual. The very high single-token rates are consistent with subject identity carrying much of the transfer, while the controls and multi-token results show that the pooled curve cannot by itself distinguish identity transfer from relation-specific content. I2 should report token-length-stratified rates and select its site on fit subjects, then evaluate once on test subjects. Treat the I1 pooled peak as a comparable-condition calibration baseline only.

### Sev2 — IG non-convergence is established; its proposed cause is not

The report appropriately makes no IG agreement claim, but it attributes the large deltas to a zero path crossing “steep regions” ([I1-inspection-harness.md:17](I1-inspection-harness.md:17), [I1-inspection-harness.md:131](I1-inspection-harness.md:131)). The implementation has no obvious token-alignment defect: it scores the correct answer logit from unpadded prompt embeddings, and the trace importance vector has one entry per prompt token ([attribution.py:12–42](../../interp/attribution.py:12)). The zero baseline and 32 steps are explicit ([results.json:7286–7300](../../results/i1/results.json)). The delta evidence supports “this IG estimate is not converged enough to interpret”; it does not establish RMSNorm as the cause or show that IG substantively disagrees with tracing.

**Reproduction:** I ran 128-step IG on three retained 0.5B items, using the tokenizer’s pad ID as a repeated embedding baseline (Qwen’s BOS ID is absent), and also ran a zero-baseline control. Absolute delta / absolute input-to-baseline logit gap:

| Probe | Pad/EOS embedding baseline | Zero baseline |
| --- | ---: | ---: |
| `country_capital:france` | 9.04 / 17.68 | 3.53 / 17.68 |
| `country_currency:united-kingdom` | 33.34 / 19.58 | 8.74 / 19.58 |
| `company_hq_country:allianz` | 39.26 / 14.26 | 24.23 / 14.26 |

The alternative baseline did not consistently reduce deltas; this small experiment cannot identify the cause. It does show that the delta is baseline-sensitive. Keep the “no agreement claim” and describe the method as inconclusive at the tested settings. A 2–3 item experiment does not validate a replacement baseline.

### Sev3 — Numerical claims in the prose are not all in `results.json`

The statement “Every model number below is taken from `results.json`” ([I1-inspection-harness.md:19](I1-inspection-harness.md:19)) is too broad. The timing-slice wall clock and runtimes (`112`, `30.5`, `74.8`) are not in the committed result ([I1-inspection-harness.md:46–54](I1-inspection-harness.md:46)); the first-run runtimes (`951.43`, `2480.84`) are also not in it ([I1-inspection-harness.md:63](I1-inspection-harness.md:63)). The `10–13` second repeat-run difference ([I1-inspection-harness.md:74](I1-inspection-harness.md:74)) and external `22–38%` comparison band ([I1-inspection-harness.md:140](I1-inspection-harness.md:140)) likewise are not fields in the JSON. Most model-analysis result numbers are represented there, often at greater precision.

**Reproduction:** checked those values and claims against the committed JSON. The timing-slice and first-run values are only reported in prose; no matching run artifacts were committed. Keep them labeled as run-log observations or place them in a separate timing record. The exact two-run field diff is not independently reproducible from the final JSON alone.

## Check results

- **Hook location and layer indexing — pass.** `layer_list` is `model.model.layers`; hooks register on each decoder layer and receive its output after the block, with the enumerated zero-based index closed over safely ([hooks.py:13–15](../../interp/hooks.py:13), [hooks.py:42–62](../../interp/hooks.py:42)). Token overwrite uses the supplied per-item positions ([hooks.py:21–34](../../interp/hooks.py:21)). Round-trip test passed. There is no off-by-one in the arrays: plotted/result index 3 is Python layer index 3, the fourth block; depth is `(index + 1) / n_layers`. The prose should call it “index 3 (fourth block)” to avoid ambiguity.
- **Probe sample and token boundary — pass.** A seeded sample of 30 probes contained correct public facts, including Thailand’s capital (Bangkok), Kenya’s currency (Kenyan shilling), the Netherlands’ exchange city (Amsterdam), and the central banks of Thailand and Australia. The answer strings include a leading space; `_answer_token` tokenizes `prompt + answer`, checks that the prompt tokenization is an exact prefix, then takes the next token ([probes.py:417–423](../../interp/probes.py:417)). This correctly scores the first completion token, including its whitespace context. This remains a first-token proxy, not full-answer verification; the report states that limitation at [I1-inspection-harness.md:135](I1-inspection-harness.md:135). The current Bulgaria exclusion is correct: it adopted the euro on 1 January 2026 ([European Commission](https://economy-finance.ec.europa.eu/euro/eu-countries-and-euro/bulgaria-and-euro_en)).
- **Subject split — pass.** `split.json` has 71 fit and 31 test unique subjects and zero overlap. I1 nevertheless evaluates the retained set, not just fit subjects, as the report acknowledges.
- **Subject-swap controls — pass.** Main success is exactly B’s greedy next token equaling A’s answer token, and A/B same-answer pairs are excluded ([subject_swap.py:36–40](../../interp/subject_swap.py:36), [subject_swap.py:146–150](../../interp/subject_swap.py:146), [subject_swap.py:182–188](../../interp/subject_swap.py:182)). Cross-relation uses a different-relation subject and its answer; random control uses a fresh Gaussian vector scaled to the source norm; non-subject control writes the source subject vector at B’s non-subject position. Retained B prompts initially predict B’s answer, while main pairs exclude shared answer tokens, so a main hit is a transfer to A’s answer, not merely any change. Peak margins exceed 0.20 over all three controls in the committed results ([results.json:7271–7283](../../results/i1/results.json), [results.json:16548–16560](../../results/i1/results.json)).
- **Causal trace — pass.** Noise is one seeded Gaussian draw per item with standard deviation three times the population embedding standard deviation, masked to subject token positions; clean decoder-layer output is restored at one layer/token in the corrupted forward ([causal_trace.py:48–59](../../interp/causal_trace.py:48), [causal_trace.py:207–229](../../interp/causal_trace.py:207)). The heatmap first averages tokens within the `further` category per item, then averages items; indirect effect averages per-item normalized effects ([causal_trace.py:75–102](../../interp/causal_trace.py:75), [causal_trace.py:105–135](../../interp/causal_trace.py:105)). The low corrupted probabilities above show the corruption is effective.
- **IG alignment and convergence — alignment pass, inference limited.** Both methods use the same first answer token and last prompt position; IG scores all actual prompt tokens, and tracing scores each corresponding token position. I1’s mean absolute delta is `38.62` against mean absolute logit gap `18.78` on 0.5B and `108.12` against `21.11` on 1.5B ([results.json:7297–7300](../../results/i1/results.json), [results.json:16574–16577](../../results/i1/results.json)). This supports withholding agreement claims, not interpreting the negative Spearman as a real disagreement.

## PM questions and I2 recommendation

- **(a)** The current evidence is consistent with an unsuitable or poorly resolved baseline path, but does not isolate RMSNorm or prove a code bug. The code uses Captum IG on the answer logit with a zero embedding baseline; no alignment error was found. The 128-step pad/EOS experiment was mixed and inconclusive. Do not interpret the negative Spearman as “IG disagrees.”
- **(b)** Single-token swaps are exceptionally strong at the pooled peak (about 98% for both models when both sides are single-token). Multi-token effects are also strong but differ by model: 0.5B either-multi pairs peak at index 9 (71.3%); 1.5B either-multi pairs peak at index 5 (85.7%). The 1.5B multi-token peak remains early, while the 0.5B multi-token peak is later than the pooled peak.
- **(c)** The 1.5B layer-11 subject-last trace peak and layer-3 swap peak are consistent with the code, not evidence of an off-by-one bug. Tracing restores the same item’s clean residual after subject-embedding noise and measures correct-answer probability; swapping transfers another item’s residual and measures greedy answer transfer. They are different interventions and metrics ([causal_trace.py:207–229](../../interp/causal_trace.py:207), [subject_swap.py:146–150](../../interp/subject_swap.py:146)).

I2 may rely on the I1 curve as a first-token, same-prompt calibration reference, provided it reuses a comparable retained population and pair definition. It should not call the pooled peak a universal ceiling, use it to choose the held-out test site, or generalize it across subject token lengths. Select on fit subjects, report the layer as a zero-based index and block number, stratify by subject token count, and evaluate the selected site on the disjoint test subjects.
