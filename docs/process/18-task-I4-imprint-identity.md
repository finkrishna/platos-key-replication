# I4: Does Plato's Imprint transfer knowledge, or only entity identity?

**Owner:** Grok (producer) · **QC:** Codex (I3/I4-QC, combined) · **PM:** Claude
**Branch / worktree:** `interp/i3-identity` in `<repo>`
**Status:** ASSIGNED 2026-12-01. Start when I3 is `AGENT_COMPLETE`.

## Why

Plato's Imprint (Vernij, Divergent Labs, 2026-11-30; MIT; github.com/divergentlabsxyz/platos-imprint,
commit 26f53a1) maps a donor model's subject-token residual trajectory into a recipient with Plato's
Key rotations, then writes it into the recipient's MLP down-projections in closed form. It reports
39% recovery of 100 missed facts (Mistral-7B → Qwen2.5-7B) vs 10% for a shuffled-map control. Of
those, 65 were "dark memories" (answer already in the recipient's top 10) and 35 "strictly absent";
the gain is mostly on dark memories (49% vs 20%). Their only control is the shuffled map.

Our I2b result says what transfers between models behaves like **entity identity**. Identity-only
input could plausibly unlock dark memories (the recipient already half-knows the answer and just
needs a cleaner subject representation). **The question for I4: does Imprint's gain survive when the
donor's states carry identity only, with no relation context?** If yes, the gain is identity; if no,
the donor moved fact-specific information.

## Setup

- **Code:** port their method faithfully. Vendor the minimum of their `scripts/run_h60.py` needed for
  Stage 2 (`LM` wrapper, `load_cf_prompts`, `WhitenedProcrustesMap`, `paired_layers`,
  `woodbury_consolidation_apply`, `restore_weights`, evaluation helpers) into `vendor_imprint/`
  with their MIT licence and a header naming the source commit. Change only what's needed: `cuda` →
  configurable device (MPS), dtype fp16 on MPS where they used bf16 (state it), model paths. Keep
  their hyperparameters (edit band 20–80% depth, N_bg = 600, α = 0.5, γ = 0.02, β = 0.8, `eot_bos`
  sink prefix; λ grid {0.5, 2, 5, 20}).
- **Data:** CounterFact, `https://rome.baulab.info/data/dsets/counterfact.json` → `data/counterfact.json`
  (record sha256 in the report; git-ignore the file if > 20 MB). Same single-token-answer filter as theirs.
- **Models (already cached, pinned as in I2b):** recipient/donor pair **Qwen2.5-1.5B (q15) ↔ SmolLM2-1.7B
  (smol)**, both directions. No new downloads.

## Arms (identical algorithm, hyperparameters, fact sets; only the edit targets differ)

1. **FULL** — their method: donor states from the full CounterFact prompt, mapped by the rotation fit on
   1,200 both-known facts (full prompts).
2. **SHUF** — their shuffled-map control.
3. **BARE-D** — donor states from the bare subject (`sink_prefix + " " + subject`, subject last token
   never at position 0), mapped by **a rotation fit on bare↔bare states** of the same 1,200 fit facts'
   subjects. Identity from the donor, no relation context.
4. **BARE-D-FULLMAP** — bare donor states through the FULL map (secondary; may be off-distribution, label it).
5. **SELF-BARE** — no donor at all: targets are the **recipient's own** bare-subject trajectory. Tests
   whether "sharpen the recipient's own subject representation" alone unlocks dark memories.

Edit targets must be computed at the same (layer_A, layer_B) pairs as FULL.

## Protocol (pre-registered; fixed before any test look)

1. Facts: CounterFact records the donor gets right and the recipient gets wrong, split by **subject**
   into VAL (1 batch of 100) and TEST (3 independent batches of 100, seeds fixed now: 1, 2, 3). Use
   their 65 dark / 35 absent stratification per batch if the pool allows; otherwise report the
   natural mix. Fit facts (1,200), background (600), preservation (200) as in their code, disjoint
   from VAL/TEST subjects.
2. **λ is selected on VAL only, per direction, on FULL**, and then fixed for every arm on TEST. (Their
   code picks λ on the test facts; we deliberately don't.) Report the whole λ sweep on VAL.
3. TEST metrics per arm and batch, pooled over the 3 batches: overall, dark, absent, non-prior,
   paraphrase, neighbourhood, preservation; exact McNemar for FULL vs each other arm; paired bootstrap
   CI (resample facts, stratified by batch) for FULL − BARE-D and FULL − SELF-BARE.
4. Stratify TEST by whether relation text **precedes** the subject in the prompt (`before` non-empty).
   In those prompts the subject token can already carry relation context, so that's where FULL
   should most beat BARE-D if knowledge moves.
5. Also log, for reference only, recipient-side online patching for FULL and BARE-D (donor on).

## Pre-registered readings (on pooled TEST)

- `no_replication`: FULL − SHUF < 10 pp or McNemar p ≥ 0.05. (Imprint doesn't reproduce at this scale.)
- `knowledge_beyond_identity`: FULL − BARE-D ≥ 10 pp **and** FULL − SELF-BARE ≥ 10 pp, both with
  bootstrap lower bound > 0, **and** FULL beats SHUF on strictly-absent facts (McNemar p < 0.05).
- `identity_explains`: BARE-D or SELF-BARE reaches ≥ 80% of FULL's gain over SHUF (i.e. (arm − SHUF)
  ≥ 0.8·(FULL − SHUF)) overall and on dark memories.
- `inconclusive`: anything else. Report it as such; do not reinterpret.

## Allowed / off-limits

- Allowed: `vendor_imprint/**`, `interp/run_i4.py`, tests, `data/counterfact*` (ignored if
  large), `results/i4/**`, `docs/process/22-report-I4-imprint-identity.md`, `.gitignore`.
- Off-limits: I1/I2/I2b/I3 results, `PlatosKey/`, `docs/tasks/**`, anything outside this worktree, any
  model download.

## Acceptance criteria

- A **faithfulness check**: their Stage 2 function, run unchanged except device/dtype on a 10-fact toy
  batch, gives the same edit (max |ΔW| relative diff < 1e-2 vs. your port).
- Unit test that BARE-D and SELF-BARE targets contain no relation text (assert prompt strings).
- `results/i4/results.json` with per-fact hit arrays for every arm/batch; every number in the report
  traces to it.
- VAL-only λ selection evident in code and in results.json (test evaluated once).
- Report: reading, tables, limitations (scale 1.5B vs their 7B; fp16 vs bf16; first-token metric).

## Environment

`<repo>/.venv-interp/bin/python`, MPS. If MPS fp16 overflows in the Woodbury
solve, do the solve in fp32 on CPU (it's 700×700) and say so. Run long jobs in the foreground.

## Completion

Commit on `interp/i3-identity`; put `AGENT_COMPLETE` / `BLOCKED` / `PARTIAL` at the top of
`docs/process/22-report-I4-imprint-identity.md`.

## Source of their code

A read-only clone at commit 26f53a1 is at
`<local path>
If it's gone, `git clone https://github.com/divergentlabsxyz/platos-imprint` into a git-ignored
`vendor_imprint/_upstream/` and check out 26f53a1. Don't run their scripts as-is (they hard-code
CUDA and paths); vendor the functions.
