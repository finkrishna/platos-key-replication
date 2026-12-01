# I3: Sink-safe bare-subject baseline (B-lex) re-run

**Owner:** Grok (producer) · **QC:** Codex (I3/I4-QC, combined) · **PM:** Claude
**Branch / worktree:** `interp/i3-identity` in `<repo>` (contains I1, I2, I2b)
**Status:** ASSIGNED 2026-12-01. Run I3 first, then I4 (`docs/process/18-task-I4-imprint-identity.md`). Do not
run them concurrently: they share one 16 GB GPU.

## Why

I2b's main interpretive claim ("what transfers is entity identity") leans on the **B-lex** baseline:
recipient B's own state for the bare subject, with no question. Neither Qwen2.5 nor SmolLM2 adds a
start-of-text token (verified: `tok(" Japan").input_ids == [6323]` for Qwen2.5-1.5B). So in
`interp/run_i2.py:lex_encode` a single-token bare subject sits at **position 0**, which is the
attention sink: its residual has a huge, nearly constant norm and carries almost no identity. A
recent independent study (Plato's Imprint, Divergent Labs, 2026-11-30, `results/h60_bos_ablation.json`
in github.com/divergentlabsxyz/platos-imprint) shows a newline or end-of-text prefix raises Qwen↔Mistral
alignment from CKA 0.04 to 0.84. This explains why I2b's B-lex was only ~37% overall yet 66–72% on
multi-token subjects. B-lex is therefore biased low for single-token subjects, and the
"rotation beats B-lex overall" result may be an artifact.

## What to do

Reuse I2b code and caches (`results/i2b/cache/`, `interp/run_i2b.py`). Do not change I2b's selected
cells, maps, pairs or split.

1. **Sink-safe B-lex.** Add `sink_prefix` ∈ {`none` (current), `nl` = `"\n"`, `eot` = tokenizer's
   `<|endoftext|>` string} to the bare prompt. The subject's last token must never be at position 0
   for `nl`/`eot`; assert it. Compute B-lex on **the same I2b test pairs** at the **same selected
   B layer** for P2 (both directions), P1 (both) and Popt.
2. **Same treatment for the full prompts (robustness).** Re-cache keys for the full prompts with the
   `nl` prefix for P2 only (q15, smol), refit the map at the I2b-selected cell on the same fit keys,
   and re-evaluate rotation, self-swap and C1–C3 on the same test pairs. This checks the headline
   is not sink-sensitive. If this would take more than ~3 h on MPS, do validation + test only for the
   selected cell (no grid) and say so.
3. **Report**, per direction, overall and by single/multi-token stratum: rotation, self-swap, B-lex
   (none / nl / eot), with Wilson CIs and the subject-clustered bootstrap for rotation − B-lex(nl).
   Recompute the pre-registered bar from I2b with B-lex(nl) substituted, and state whether the reading
   changes. **Do not** change the bar.
4. Also report the residual norm at position 0 vs position ≥ 1 for both models (sanity evidence for
   the sink explanation).

## Allowed / off-limits

- Allowed: new `interp/run_i3.py`, small backwards-compatible additions to `interp/run_i2.py`
  (`lex_encode` gets an optional prefix argument, default unchanged), tests, `results/i3/**`,
  `docs/process/16-report-I3-sink-safe-baseline.md`.
- Off-limits: I1/I2/I2b result files and reports, `PlatosKey/`, `docs/tasks/**`, anything outside
  this worktree. No new model downloads. No network needed.

## Acceptance criteria

- Unit test: with `nl`/`eot` the subject's last-token position is ≥ 1 for every test item, and with
  `none` the old encodings are byte-identical to I2b's.
- `results/i3/results.json` with every number in the report traceable to it; per-pair hit arrays saved.
- The I2b numbers re-derived with `none` match `results/i2b/results.json` exactly (regression check).
- Report states plainly whether the "identity" reading for I2b survives, weakens or strengthens.

## Environment

`<repo>/.venv-interp/bin/python`, MPS fp16, models loaded offline from the
pinned snapshots used by I2b. Run long jobs in the foreground (the CLI kills background jobs).

## Completion

Commit code + results + report on `interp/i3-identity`, then report `AGENT_COMPLETE` (or
`BLOCKED`/`PARTIAL`) at the top of `docs/process/16-report-I3-sink-safe-baseline.md`. Then start I4 immediately.
