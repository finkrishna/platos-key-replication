# I7: Does it hold at 7B? Mistral-7B ↔ Qwen2.5-7B on Kaggle (free GPU)

**Owner:** Grok · **QC:** Codex · **PM:** Claude · **Branch:** `interp/next` · **Status:** ASSIGNED 2026-12-01

## Access and budget (Product Owner authorised the use of their Kaggle login)

- Kaggle credentials exist at `~/.kaggle/kaggle.json`. **Never print, copy or commit them.** The `kaggle`
  CLI isn't on PATH: `pip install kaggle` into a scratch venv (not `.venv-interp`), or use the SDK.
  Precedent: OWE used private kernels on Tesla T4 (`reports/kaggle-inference-attempt.json` in
  `~/AI/OWE`, read-only).
- **Free tier only.** Kernels must be **private**. Budget: ≤ 20 GPU-hours total for I7; stop and report
  before exceeding it. No paid Hugging Face compute.
- Models from Hugging Face inside the kernel, pinned revisions: `mistralai/Mistral-7B-v0.3` and
  `Qwen/Qwen2.5-7B` (the Imprint pair, same as their configs/models_h60.json). If Mistral is gated and
  needs a token, STOP and report `BLOCKED`; the PM will ask the Product Owner. Don't put a token in code.
- GPU: prefer 2×T4 (32 GB) or P100. T4 has no native bf16, so use fp16 weights and do the Woodbury solve
  and the weight add in fp32 (the I4 lesson). One model resident at a time if VRAM is tight.

## Stage 0: sanity gate (reproduce their headline before anything else)

Run their Stage 2 method (our `interp/vendor_imprint`, their hyperparameters: λ grid, β = 0.8, 20–80%
band, N_bg = 600, `eot_bos`) on Mistral → Qwen2.5-7B, with **their selection** (100 facts, 65 dark / 35
absent; their seed 20261130) and **their λ = 2**. Gate: FULL within ±8 pp of their 39.0%, SHUF ≤ 15%,
preservation ≥ 90%. If the gate fails, stop: report `BLOCKED` with the diagnostics, run nothing else.

## Stage 1: our protocol at 7B (both directions)

1. **Swap + identity baseline (I2b/I3 analogue):** subject-key swap with the rotation fit on ≥ 3,000
   CounterFact both-known keys at the paired layer, against self-swap, a sink-safe bare-subject B-lex(nl),
   and random controls. Report rotation ÷ self-swap and B-lex(nl) ÷ self-swap.
2. **Imprint arms (I4c + I4d analogue):** FULL, SHUF, BARE-D, SELF-BARE, RAND-DIR, WRONG-SUBJ-DONOR
   (globally subject-disjoint extra pool), plus DONOR-KNOWS-NOTHING. Use our protocol: subject-deduped
   splits, λ on VAL only, 3 TEST batches × 100, IDs serialized, exact McNemar, stratified bootstrap.

## Pre-registered comparisons with our 1.5B results (report, don't re-label)

- Does BARE-D's share of FULL's gain over RAND-DIR stay near 0.6 (1.5B: 10.4/17.4)? State the 7B value
  with a CI.
- Does FULL beat SHUF on strictly-absent facts with p < 0.05 at 7B?
- Is DONOR-KNOWS-NOTHING still null?

## Deliverables

Kernel source under `kaggle/i7/` (committed; no credentials), results pulled to `results/i7/results.json`,
report `docs/reports/I7-scale-7b-kaggle.md` with GPU-hours used, kernel URLs (private), and the status at
the top. Commit.
