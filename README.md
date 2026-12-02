# What does a "Plato's Key" actually carry? A small, agent-run replication

*Status: preliminary. Every number below has passed independent QC by a second agent; a review by a
specialist in the field is still pending. Corrections are welcome (open an issue).*

**Who did this, and how much to trust it.** I'm not an interpretability researcher. This replication
was designed, run and checked by AI agents: Claude (Anthropic) as project lead, Grok (xAI) writing and
running the code, and Codex (OpenAI) as an independent reviewer that re-derived results and tried to
break them. I directed the work and decided what to test. Findings 1–4 use small models (0.5–1.7
billion parameters, on one laptop). Finding 5 is one 7B pair, on free Kaggle GPUs. Every number is
reproducible from this repo. Corrections are very welcome.

## The idea we tested

Hazy Research's [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) post
showed something striking. Take the hidden state a language model builds at a subject word ("Japan" in
"The currency of Japan is"). Rotate and rescale it with a single closed-form map, fit on a few thousand
examples, and paste it into a *different* model. That model then often answers as if it had read the
first model's subject. One rigid rotation is enough, which is consistent with different models organising
entities in a substantially similar geometry.

We asked two questions. Does it replicate on small open models with different tokenizers? And
if so, **what does the rotated vector carry: the entity, or what the model knows about it?**

## What we did

- **Models:** Qwen2.5 (0.5B, 1.5B, 1.5B-Instruct) and SmolLM2-1.7B, a different family with its own
  tokenizer and training data.
- **Probes:** about 5,800 simple factual prompts over 781 subjects (countries, listed companies and
  banks), split by subject so no subject appears in both fitting and testing.
- **Protocol:** each step had a written brief with pass/fail rules fixed before looking at test data.
  Layers and settings were chosen on a validation split, and the test split was scored once.
- **A 7B check:** Mistral-7B and Qwen2.5-7B, both directions, on free Kaggle GPUs. One pair only.
- **Checks:** Codex independently re-implemented the maths, reproduced runs on a different backend,
  recomputed every statistic, and graded every claim in the producer's reports. For the 7B edit,
  Codex also reran the first Mistral→Qwen test batch with its own code.

## Finding 1: the rotation works, but it needs data

With 3,219 fitting examples, a single rotation moved subject states between Qwen2.5-1.5B and SmolLM2
well above every control:

| | Rotated key from the other model | The model's own key (ceiling) | Random controls |
|---|---|---|---|
| Qwen → SmolLM2 | 60.7% (68.8%)* | 86.8% | ≤ 3% |
| SmolLM2 → Qwen | 45.1% (58.8%)* | 79.8% | ≤ 3% |

\*With a newline prefix on the prompt (see Finding 2).

That's 56–70% of the ceiling, in line with the original post. **Our first attempt fit on only ~60–90
examples and got 9–12%, which looked like a failure.** It was just an underdetermined rotation: 90
examples can't pin down a map in 1,500–2,000 dimensions. On the validation learning curve, transfer
was still rising at our largest fitting set (`results/i2b/curve_P2_*.png`).

## Finding 2: what transfers is mostly *which entity*

To ask what the key carries, we compared it with the recipient model's own state for the **bare
subject**: just " Japan", no question. If that bare state, swapped in, works nearly as well as the full
key, that's consistent with the key being mostly identity.

Our first version of this baseline was wrong. Neither Qwen2.5 nor SmolLM2 adds a start-of-text token,
so a one-word prompt puts the subject at position 0. That's the "attention sink", a position whose state
is huge and nearly constant. Our bare-subject baseline scored only ~8% on single-token subjects, which
made the rotation look like it carried much more than identity. A newline prefix fixes it. Plato's Imprint
[reports the same sink effect](https://divergentlabs.xyz/blog/platos-imprint) in their own setting; the
numbers below are ours:

| Recipient | Bare subject, no prefix | Bare subject, newline prefix | Full-question key (ceiling) |
|---|---|---|---|
| SmolLM2 | 37.3% | **82.4%** | 86.8% |
| Qwen2.5-1.5B | 40.7% | **75.1%** | 79.8% |

So at these layers, a model's state for the bare entity name does nearly everything its full-question
state does: within about 5 points overall, and 5–8 points on single-token subjects. The rotated key
from the other model lands below that. **The most natural reading is that the swapped key works as an
entity vector, a lossy one,** rather than as a carrier of the specific fact being asked about. We
haven't causally separated the two; this is a strong baseline, not a proof. Finding 3 adds a twist: an
entity vector from a model that knows more can carry some of that knowledge with it.

## Finding 3: Plato's Imprint moves the donor's knowledge, and much of it rides on the entity vector

[Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint) (Divergent Labs) goes further: it
writes the rotated donor states into the recipient's weights, in closed form, to recover facts the
recipient got wrong. Its code is public (thank you), so we ran it on our small pair with extra arms.
Settings were chosen on validation only, with three test batches of 100 facts.

**SmolLM2 → Qwen2.5-1.5B**, share of the recipient's missed facts recovered (300 facts):

![What does Plato's Imprint actually transfer? Bar chart of recovery by edit target](figures/imprint_controls.png)

| What we wrote into Qwen | Recovered |
|---|---|
| Shuffled-map control (the original paper's control) | 8.7% |
| Qwen's *own* bare-subject state (no donor) | 13.7% |
| A random push of the same size as the real edit | 16.3% |
| Donor state for a *different* subject with the same relation | 20.0% |
| Donor state for the **bare subject** (no question) | 26.7% |
| **Donor state for the full question (their method)** | **33.7%** |

On a separate 100 facts that **both** models get wrong, their method recovered 4% vs 1% for the
control (p = 0.38). We didn't detect a transfer when the donor doesn't know the fact, but that
small comparison is inconclusive.

What we take from this:

- **Their method works here, and it carries the donor's knowledge.** It beats every control, including
  a same-size random push (+17 points, 95% CI 12–23) and a wrong-subject donor (+14, CI 8–20). On facts the
  donor doesn't know, we saw no detectable effect (above). Qwen keeps 92–95% of what it already knew.
- **The shuffled-map control is too easy a bar.** In our runs it also kept less of Qwen's prior
  knowledge (57–83% of 200 facts, vs 92–95% for their method). A random push of the same
  size recovers twice as much (16.3% vs 8.7%), mostly facts Qwen already half-knew. We'd suggest the
  random push as the baseline for "dark memory" claims.
- **Much of the gain is already in the donor's bare entity vector.** With no question at all, it gets
  10 of the 17 points above the random push; the full question adds about 7 more (CI 2–12). Qwen's own
  bare vector does no better than a random push. That's consistent with the unit of transfer being the
  *donor's representation of the entity*, which already carries some of what the donor knows about it.
  It's an interpretation of the controls, not a causal decomposition.
- **Facts the recipient didn't know at all are rare and few:** 5 of 28, vs 0–1 for the controls. That's
  suggestive, not conclusive.
- Under the rules we fixed in advance, the identity-vs-knowledge question is formally **inconclusive**.
  The extra controls (added afterwards, and labelled as such) point to "donor knowledge, mostly
  carried by the entity vector".

**Qwen2.5-1.5B → SmolLM2:** the closed-form edit didn't work with SmolLM2 as the recipient. Every
variant erased what SmolLM2 already knew, including the one using SmolLM2's own states with no
cross-model map, in full precision too. The edit's protection for unrelated inputs failed (leakage 0.77,
vs 0.05 on Qwen). We report this as a limit of the editing step on this model rather than tuning the
method until it worked. The original work tested Qwen, Mistral and OLMo as recipients.

**Independent checks on this section:** Codex re-ran test batch 1 on a different backend (CPU fp32 vs
Apple GPU fp16). Per-fact agreement was κ = 0.95 for their method, 0.90 for the bare-subject donor and
1.0 for Qwen's own bare state. Codex also independently confirmed the SmolLM2 failure (200/200 known
facts before the edit, 0/200 after). It recomputed every statistic in this section from the saved
per-fact results, and its audit of the extra controls caught one leak (item 6 below), which we fixed.

## Finding 4: a key from a different question works almost as well

Finding 2 left an open test. If the swapped key is mostly the entity, then a key taken from a
*different* relation about the same subject should still answer the question we paste it into, and
it should rarely leak the source question's answer. We pre-registered that comparison on the same
small models. Only the cross-model test cells count. Within-model rows use the same rule and are
not part of the pre-registered reading.

At the pre-registered cross-model test cells, a different-relation key transfers 93–98% as often as
a matched key, and
it leaks the source answer in at most 1 of 325 trials. That meets the rule we wrote down in advance
(`identity_sufficient`) at those cells.

To make the comparison concrete: the source model builds its "France" state while reading a question
about France's *currency*, and we paste that state into the other model while it answers a question
about France's *capital*. The key still works almost as well as one built from the capital question.
So it does not seem to carry the specific question. It behaves more like a general "France" vector.

Validation was less tidy. At late source layers the matched-minus-mismatched gap was about 16–18
points. On the test split those gaps shrank to 1.5–3 points. We do not treat this as evidence that
the representations are identity-only in general.

We also tried the idea inside the Imprint edit: write in a donor state from a different relation.
That arm is descriptive only. 272 of the 300 donors were not another CounterFact relation. They were
a fallback prompt of the form "X is", close to the bare-subject state and not the same state
(cosine 0.94), and they went through a different map than the bare-subject arm. On the 28 donors
that really were another relation, the edit recovered 7, and the bare-subject donor recovered 8.

## Finding 5: at 7B (Mistral-7B ↔ Qwen2.5-7B, free Kaggle GPUs)

One pair, both directions, scored by the first token of the answer. The layer pair and the rule for
a tied λ were fixed in the Stage 1 code, not in the brief. For Qwen→Mistral every λ we tried tied
on validation, at 33 of 100, and that tie rule picked λ = 5.

**Stage 0.** On Mistral→Qwen the closed-form edit recovered 33%. Imprint reported 39% on their own
pair. The difference sits inside the ±8 point gate we set beforehand.

**The swap.** The rotated key is 0.99 of the self-swap from Mistral to Qwen, and 0.79 the other way.
The bare-subject baseline is 1.00 and 0.90 of that same self-swap. We fit the map on 2,157 subject
pairs. Fewer than 3,000 subjects were known to both models outside the held-out set, below the fit
size we had asked for.

**The edit.** The chart and the table use the corrected wrong-subject donor. The first version of
that control leaked facts from other pools (item 8 below).

![At 7B, recovery by what was written in, both directions](figures/imprint_controls_7b.png)

| What we wrote | Mistral → Qwen | Qwen → Mistral |
|---|---|---|
| Shuffled map (the original control) | 7.7% | 20.7% |
| Recipient's own bare subject | 8.0% | 6.3% |
| Random push, same size | 10.7% | 17.3% |
| Donor, wrong subject (corrected) | 10.3% | 19.3% |
| Donor, bare subject | 30.7% | 28.0% |
| Donor, full question (their method) | **33.7%** | **35.3%** |

Imprint beats the same-size random push and the corrected wrong-subject donor in both directions.
Compared with the same-size random push, the donor's bare state accounts for about 87% of the
full question's gain from Mistral to Qwen (95% CI 0.71–1.05), and about 59% the other way (95% CI 0.36–0.78). An interval
that runs past 1 means a resample can put the bare state ahead of the full question.

**Facts the recipient ranked outside its top 10.** From Mistral to Qwen, 28 of 105 such facts were
recovered. On those same facts the shuffled map recovered 0, the random push recovered 0, and the
bare donor recovered 24. Some of those answers are guessable from the name. This is a count, not a
causal claim.

**When the donor doesn't know.** On a fresh set of 100 facts that both models get wrong, in each
direction, we did not detect an effect. That is not proof of zero.

**Independent rerun.** Codex reran Mistral→Qwen, first test batch only, with its own extraction,
pairing, maps, targets, and scoring. Against our saved hits: full question 34 vs 34 (κ 0.96), bare
donor 29 vs 27 (κ 0.85), random push 8 vs 6 (κ 0.69). We saved preservation only in aggregate, so
that part was not compared fact by fact.

Our runs plus that rerun used about 10.7 of the 20 device-hours we budgeted. Device-hours are counted
per GPU, so one hour on Kaggle's two T4s counts as two.

## What we got wrong along the way

We think this is as useful as the results:

1. **Too few fitting examples** made a working method look broken (9–12% → 45–61%).
2. **The attention sink** silently flipped one of our conclusions until the baseline was fixed.
3. **Overlapping splits:** Codex found the same subject could land in both the fitting and the
   preservation sets. We fixed it and re-ran; the identity share moved from 57% to 72%.
4. **A cached-data bug:** a "bare subject" cache was built from full prompts. Grok caught it, rebuilt it
   and re-ran; Codex verified the rebuild.
5. **A wrong label:** an edit that wiped the model was first labelled "no replication". The honest label
   is "the edit collapsed".
6. **A leaky control:** our wrong-subject control borrowed three donor facts from the evaluation sets.
   Codex caught it; the clean rerun moved that control from 19.0% to 20.0%.
7. **The 7B manifest was not saved** with the first Stage 1 pull, so the split could not be replayed
   from the result file alone. A later run saved it.
8. **The wrong-subject leak came back at 7B.** Extra donor facts overlapped other pools. The table
   above uses the corrected arm. The full question still beats that arm in both directions.
9. **The first independent-check kernel was invalid.** Review caught it before any GPU time was spent
   on it.

## Limits

- Findings 1–4: small models (0.5–1.7B), two families, one machine (Apple M4; MPS fp16). Independent
  QC ran on CPU fp32, with per-fact agreement checked on one test batch.
- Finding 5 is one 7B pair (Mistral and Qwen), on free Kaggle GPUs. The Qwen→Mistral λ was chosen by
  a tie rule after every λ tied on validation. Preservation there was compared only in aggregate.
- Scoring is "first token of the answer", which is lenient for multi-word answers.
- At 1.5B the Imprint result rests on one direction (SmolLM2 → Qwen), and on 28 facts for the "didn't
  know at all" group. At 7B it rests on one model pair.
- B-lex is a within-model baseline. It bounds what the rotation *could* carry; it doesn't decompose
  what it *does* carry.

## Related work we found while doing this

- [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint): weight-level transfer; sink
  ablation.
- [Platonic Subspace Coupling](https://idxn.io/papers/platonic-subspace-coupling-2026.pdf): behaviour
  directions align across families, but zero-gradient behaviour transfer fails ("coordinates align,
  operators don't").
- [A medical replication](https://github.com/johnyquest7/plato_new): MedGemma→Gemma, factual swaps
  work, and SOAP-note generation doesn't improve.

Across all of these, the static "where an entity or concept lives" picture transfers well. Anything
needing the recipient to *do* something new across layers is much harder. Our contribution is small: a
strong identity baseline, a reminder about the attention sink, and a same-size random push as the bar
for "dark memory" claims.

## Open questions

- **Does the identity share hold at 7B+?** Partly, for this one pair. At 7B the bare-subject state is
  1.00 and 0.90 of the self-swap, and the rotated key is 0.99 and 0.79 of it (Finding 5). The fit was
  2,157 pairs, short of 3,000, and we have not tried a second 7B pair. Whether the share keeps moving
  with scale is still open.
- **Same subject, different relation, different answer.** Partly. At the pre-registered cross-model
  cells a different-relation key transfers 93–98% as often as the matched key and leaks the source
  answer in at most 1 of 325 trials, which met `identity_sufficient` there (Finding 4). The validation
  gaps of about 16–18 points shrank to 1.5–3 points on test, so this is not a general claim that the
  key is identity only. The Imprint other-relation arm does not settle it either. It is descriptive only.
- Why the closed-form edit fails on SmolLM2 but not on Qwen. Still open. We did not retune it.
- **Did the donor supply the fact itself?** A reader suggested a cleaner test than ours, and we
  think it is the right next step. Invent a fictional entity. Teach two copies of the same donor
  model different random facts about it, which the recipient cannot know. Then check whether the
  edited recipient gives the answer of whichever donor was used, on a fresh paraphrase. Our current
  evidence for "donor knowledge" rests on facts the recipient happened not to know (28 at 1.5B, 105
  at 7B in one direction). Not yet run. At 1.5B so few of those facts transferred (5 of 28) that a null result there
  would say little, so 7B is the more useful setting.

*Quoted results trace to `results/*/results.json`, `results/i6/results.json`, `results/i7/`, and the QC
files under `results/qc/`. `scripts/verify_results.py` recomputes them. Hardware, timings and protocol
details come from `scripts/reproduce.md` and the process record in `docs/process/`.*


## Repo map

| Path | What it is |
| --- | --- |
| `README.md` | This note. |
| `REVIEWER-NOTE.md` | A one-hour guide for a specialist reviewer: claims, weak spots, where to push. |
| `interp/` | Runners and tests for I1 through I4, plus the I6 runner and the I7 fact-mapping helpers. |
| `kaggle/i7/` | The 7B notebook code (Stage 0, Stage 1, and the manifest fix). |
| `qc/` | Independent check scripts, including the I6 and I7 audits. |
| `vendor_imprint/` | Vendored Plato's Imprint Stage 2, with its license. |
| `data/` | Probe tables and subject splits. CounterFact is downloaded, not stored here. |
| `results/` | `results.json` and the small figures. Activation caches are not included. |
| `scripts/verify_results.py` | Recomputes the statistics in this note. |
| `scripts/reproduce.md` | Commands, recorded wall time, and which models each step loads. |
| `scripts/get_counterfact.sh` | Downloads CounterFact and checks its sha256. |
| `docs/process/` | Briefs, producer reports, QC reports, and the PM acceptances, in order. |
| `THIRD_PARTY.md` | Imprint, CounterFact, and the model licenses. |

`results/i2/results.json` is the small-fit run quoted as the 9–12% first attempt. The later fit is `results/i2b/`.

## Reproduce

The Finding 3 chart is drawn from `results/i4/results.json` by `python scripts/make_imprint_chart.py`.
The Finding 5 chart is drawn from `results/i7/stage1_v2.json` and `results/i7/i7c_results.json` by
`python scripts/make_imprint_chart_7b.py`.

Check the numbers in this note, with no model weights:

```text
python scripts/verify_results.py
```

Run the tests:

```text
pytest interp
```

Model-backed tests skip when the pinned weights are not in the Hugging Face cache. Exact rerun commands, recorded wall times on an Apple M4 with 16 GB, and peak memory where it was recorded, are in `scripts/reproduce.md`.
