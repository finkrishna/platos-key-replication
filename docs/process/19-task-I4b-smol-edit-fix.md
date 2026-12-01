# I4b: Fix the broken SmolLM2 weight edit (q15 → smol), then re-run that direction

**Owner:** Grok · **QC:** Codex (I3/I4-QC) · **PM:** Claude · **Branch:** `interp/i3-identity`
**Status:** ASSIGNED 2026-12-01

## PM review of I4 (q15 → smol): NOT ACCEPTED as `no_replication`

After **every** edit arm, including SHUF and SELF-BARE, the recipient's preservation set (200 facts it
answered correctly before) drops to 0–22.5% (FULL 45/200, all other arms 0/200; VAL preservation 0 at
every λ). In their paper and in our smol → q15 run, preservation stays at 87–97%. An edit that erases
everything the model knew is a broken edit, not evidence about transfer. The pre-registered readings
assume a functioning edit; this direction is `invalid` until fixed. The online (donor-on) FULL arm
(64/300) shows the map itself is fine. Likely cause: fp16 numerics in SmolLM2. I3 measured mid-depth
residual norms of ~25,000 at the sink position, close to fp16 max (65,504). Adding ΔW in fp16 to
`down_proj`, or the resulting activations, may overflow to inf/NaN.

## What to do

1. **Diagnose first, on VAL only:** after one FULL edit at the VAL λ grid, log per edited layer:
   max |ΔW|, ‖ΔW‖/‖W‖, any inf/NaN in weights or in residuals on 5 preservation prompts, and the
   residual max-abs per layer before vs after. Record what breaks.
2. **Fix with the smallest change** that makes the edit numerically sound. Options, in order: load
   SmolLM2 in fp32 for the edit + evaluation (1.7B fp32 ≈ 7 GB; fits if q15 is unloaded); or bf16 on
   MPS; or keep fp16 but compute and add ΔW in fp32 and clamp nothing. **Do not** change
   hyperparameters, arms, splits, seeds or the λ grid. State the fix.
3. **Sanity gate before TEST:** on VAL with the fix, SHUF preservation must be ≥ 80% at some λ. If it
   isn't, stop and report `BLOCKED` with the diagnostics; don't look at TEST.
4. If the gate passes: re-run q15 → smol exactly as in I4 (λ on VAL only, 3 TEST batches, all arms),
   and recompute the pre-registered reading. Also re-run smol → q15 **only if** the fix changes q15's
   numerics path (it shouldn't; say so).
5. Keep the old q15 → smol results in `results.json` under `superseded_fp16` with a note; don't delete.

## Acceptance

Diagnostics table in the report; fix stated; gate result; new reading; `test_i4` passes; every number
traces to `results/i4/results.json`. Put `AGENT_COMPLETE` / `BLOCKED` / `PARTIAL` at the top of
`docs/process/22-report-I4-imprint-identity.md` (append an "I4b" section; don't rewrite I4's smol → q15 section).
Commit on this branch. Run model jobs in the foreground, one at a time.
