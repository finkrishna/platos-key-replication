# Note for a reviewer

Thank you for looking at this. It should take about an hour. The work was done by AI agents (Claude as
project lead, Grok as producer, Codex as independent QC), directed by a non-specialist. So the most
useful thing you can tell us is **where a specialist would disagree.**

## What we claim (and don't)

1. **Replication.** A single scaled orthogonal rotation transfers subject-token states between Qwen2.5-1.5B
   and SmolLM2-1.7B at 56–70% of each model's own self-swap ceiling, against controls ≤ 5%. It needs
   thousands of fitting examples; ~90 gives a misleading ~10%.
2. **What a swapped key carries.** With a sink-safe prefix, the recipient's own *bare-subject* state swaps
   in nearly as well as its full-question state (82% vs 87%; 75% vs 80%). We read the key as mostly an
   entity vector. **We do not claim** a causal decomposition. This is a within-model baseline that bounds
   what the rotation could add.
3. **Plato's Imprint (SmolLM2 → Qwen only).** Their closed-form weight edit beats a same-size random
   push (+17 pp) and a wrong-subject donor (+14 pp). On 100 facts the donor doesn't know, we detected no
   effect (4% vs 1%, p = 0.38; small and inconclusive). The donor's bare entity vector gets ~10 of those 17 points. The pre-registered reading is
   *inconclusive*; the "donor knowledge, mostly via the entity vector" reading comes from controls we
   added afterwards (labelled post hoc).
4. **Limit.** In the other direction, their edit erases SmolLM2's knowledge, even with no cross-model map
   (SELF-BARE). We report that as a limit on this recipient. We didn't tune it.

## Where we'd most like you to push

| Question | Where to look |
|---|---|
| Is the bare-subject baseline (B-lex) a fair identity control? It's patched at one I2b-selected layer per pair; layer selection maximised rotation transfer, not identity. | `interp/run_i3.py`, `results/i3/results.json`; QC finding in `docs/process/24-report-I34-QC.md` ("I3 … too strong causally") |
| Is the attention-sink fix (newline prefix) the right fix, or does it introduce its own artifact? | `interp/run_i2.py:lex_encode`; I3 report, "Sink residual norms" |
| Are the Imprint arms comparable? Only the edit targets should differ. BARE-D uses a separate bare↔bare map. | `interp/run_i4.py` (target builders), `vendor_imprint/` (their code, MIT) |
| Is the random push (norm-matched per fact and per layer, isotropic direction) a reasonable "any perturbation" control? | `interp/run_i4d.py`, `qc/i34_adversarial.py` |
| Statistics: exact McNemar, bootstraps stratified by batch, 3 batches from one finite pool without replacement. | `scripts/verify_results.py` recomputes everything from `results/` |
| Scoring: greedy first token = first token of the answer. Lenient for multi-token answers. | I2b probes `data/probes_v2.jsonl`; CounterFact filter in `interp/run_i4.py` |

## Known weak spots (we know; tell us if they're worse than we think)

- Small models (0.5–1.7B), two families, one Apple M4 (MPS fp16). An independent CPU fp32 rerun agrees
  per fact (κ 0.90–1.0 on the main arms; 0.65 on the shuffled control).
- The 1.5B Imprint result rests on one direction, 300 test facts, and only 28 "unknown to recipient" facts.
  The 7B result covers both directions but only one model pair.
- The post-hoc controls (random push, wrong-subject donor, donor-knows-nothing) were added after QC
  suggested them.
- Added since the first draft: one 7B pair (Mistral-7B ↔ Qwen2.5-7B, free Kaggle GPUs; README Finding 5)
  and a same-subject, different-relation key test (Finding 4). Both are narrow: one 7B pair, and
  the relation test meets its rule only at the pre-registered cells.

## Newer results worth a look (Findings 4 and 5)

| Question | Where to look |
|---|---|
| Is the different-relation key test able to fail? Validation gaps of 16–18 pp at late layers shrank to 1.5–3 pp on test. | `interp/run_i6.py`, `results/i6/results.json`, I6 QC in `docs/process/` |
| At 7B, are the arms comparable, and is the Stage 0 gate (33% vs their 39%, ±8 pp) a fair reproduction check? | `kaggle/i7/`, `results/i7/`, I7 QC in `docs/process/` |
| The 28/105 'ranked outside top 10' recoveries: real transfer, or guessable answers? | `results/i7/test_facts.json` |

## How to check quickly

```text
pip install -r requirements.txt
python scripts/verify_results.py     # CPU, < 1 min, PASS/FAIL per quoted number
pytest interp                        # tests; model-needing ones skip without weights
```

The full trail (every task brief, producer report, QC report and PM acceptance, in order) is in
`docs/process/`.
