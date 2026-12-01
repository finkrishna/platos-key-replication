# I1: Model inspection harness (logit lens, causal tracing, subject swap, attribution faithfulness)

**Owner:** Grok (producer) · **QC:** Codex (independent, separate task I1-QC) · **PM:** Claude
**Branch / worktree:** `interp/i1-inspection-harness` in `<repo>`
**Status:** ASSIGNED 2026-11-30

## Objective

Build a small, reproducible tool that shows **where inside a model a fact is stored and used**, and
test whether a cheap attribution method (integrated gradients) agrees with causal evidence.
It runs on two cached Qwen models on an Apple M4 (16 GB, MPS).

## Why it matters

This is Step 1 of a two-step plan. Step 2 (I2, later) fits a closed-form rotation between two
models' hidden states at the subject token, as in the "Plato's Key" paper (Hazy Research,
2026-11-25: orthogonal Procrustes plus one global scale; key swapped at the last subject token,
peak transfer at about 22–38% of depth). Step 2 reuses this task's hook, patching and
evaluation code, plus its **within-model subject-swap result, which is Step 2's "self-swap"
ceiling**. The work also feeds explainability thinking for FinXAI (bank decision models):
"does an attribution method name what the model actually uses?"

## Inputs

- Models, **already in the HF cache; do not download any others**:
  - `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` (base)
  - `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
  - Load with `local_files_only=True` and the pinned `revision`.
- Python: create `.venv-interp/` in the worktree from `/opt/homebrew/bin/python3` (or the
  newest Homebrew Python ≥3.10 available). `pip install torch transformers captum matplotlib
  numpy` and pin the resolved versions in `interp/requirements.txt`. Network is available for
  pip only. Note: system `python3` (3.9, torch 2.8) has MPS but no transformers; don't modify it.

## Probe set (you build it, ~200 items)

Write `data/probes.jsonl`. Each item: `id, relation, template, subject, answer`
(the answer's first token is what gets scored). Use **finance-flavoured world knowledge a small
model plausibly knows**, so the "key" lives at the subject token:

- country → currency ("The currency of Japan is the" → " yen")
- country → central bank / capital / main stock exchange city
- well-known company → country of headquarters, or company → sector
- at least 6 relations, 25–40 subjects each.

Rules: ground-truth answers must be uncontroversial public facts (no live prices or figures).
Keep subjects that tokenize to 1–3 tokens. Record the tokenization. For each model, keep only
items the model answers correctly (greedy next token matches the answer's first token). Report
the retained count per model and relation. Split by **subject** 70/30 into fit/test, saved as
`data/split.json`. I2 will fit on the fit split; I1 reports on all retained items.

## Deliverables (in `interp/`)

1. `hooks.py`: residual-stream capture and overwrite at (layer, token position) for Qwen2
   decoder layers via PyTorch forward hooks. A unit test proves that capture followed by
   overwrite with the same tensor leaves the logits unchanged (max abs diff reported).
2. **Logit lens** (`logit_lens.py`): for each layer, apply the final RMSNorm plus unembedding at
   the last token. Report the median rank and probability of the correct answer token by layer,
   per model. Plot: `results/i1/logit_lens_<model>.png`.
3. **Causal tracing** (`causal_trace.py`, ROME-style): corrupt the subject token embeddings with
   Gaussian noise (σ = 3 × the std of the embeddings, stated). Restore the clean hidden state at
   one (layer, position) at a time, and measure the recovered probability of the correct answer.
   Heatmap over layers × {subject first, subject last, further tokens, last token}, averaged
   over items. Also produce the MLP-only and attention-only restoration variants if feasible
   (optional). Plot: `results/i1/trace_<model>.png`.
4. **Subject swap / self-swap** (`subject_swap.py`): for pairs of items in the same relation,
   take the hidden state at the last subject token of prompt A ("Japan") and write it into
   prompt B ("India") at B's last subject token, at layer L. Success = B's greedy answer becomes
   A's answer. Report the success rate by layer (as a fraction of depth), per model and relation.
   Controls, required:
   - (a) swap from a random other relation's subject;
   - (b) a swap vector replaced by a random vector with the same norm;
   - (c) a swap at a non-subject token.
   Name the peak layer(s). **This curve is Step 2's ceiling.**
5. **Attribution faithfulness** (`attribution.py`): integrated gradients (Captum) on input
   embeddings toward the correct answer logit (zero or pad baseline, stated; ≥32 steps; report
   the convergence delta). Per item, compare the IG token ranking with the causal-tracing token
   importance (max recovery over layers per token). Report the Spearman correlation, and how
   often each method ranks the subject's last token first. Say plainly whether IG agrees with
   the causal evidence.
6. `run_all.py`: one command that reproduces everything with a fixed seed, writing
   `results/i1/results.json` (all numbers, versions, revisions, device, runtimes) and
   `results/i1/summary.md`.
7. Report: `docs/process/02-report-I1-inspection-harness.md` (format below).

## Acceptance criteria

- AC1: The hook round-trip test passes (max abs logit diff ≤ 1e-3 on MPS or CPU, stated).
- AC2: Retained probes ≥ 120 for the 0.5B and ≥ 150 for the 1.5B. If not, report PARTIAL with counts. Don't
  pad with dubious facts.
- AC3: The causal-tracing heatmap and logit lens exist for both models. The numbers in
  `results.json` match the plots.
- AC4: At its peak layer, subject swap beats every control by ≥ 20 percentage points, for each
  model. If not, report honestly. A negative result is acceptable; a fabricated one is not.
- AC5: The IG-vs-tracing comparison is reported with n, the correlation and an interpretation.
- AC6: `python interp/run_all.py` reproduces `results.json` to within stated tolerance (run it
  twice and report the diff).
- AC7: No files are changed outside the allowed paths. No model downloads. No commits to other
  branches.

## Allowed / off-limits

- **Allowed:** `interp/**`, `results/i1/**`, `docs/process/02-report-I1-inspection-harness.md`,
  `.venv-interp/` (git-ignored: add one line to `.gitignore`).
- **Off-limits:** everything else, especially `model-explorer/`, `scripts/`, `src/`, `data/`,
  `docs/tasks/`, other reports, and the main OWE checkout at `<local path>`.

## Constraints

- Inference only; no training or weight edits. fp32 or fp16 on MPS (state which). Fall back to
  CPU if MPS gives NaNs, and say so.
- Keep it simple: plain PyTorch hooks. No TransformerLens or nnsight unless they are clearly
  necessary (justify in the report).
- Don't invent numbers. Every figure in the report must come from `results.json`.

## Non-goals

- Cross-model rotation or Procrustes (that's I2), SAEs, FinQA program generation, UI.

## Completion protocol

Commit to `interp/i1-inspection-harness` in this worktree, in coherent commits. Don't push. Write
`docs/process/02-report-I1-inspection-harness.md` with: status (`AGENT_COMPLETE` / `PARTIAL` / `BLOCKED`),
summary, files changed, exact commands run with results, an evidence table mapping AC1–AC7,
the key numbers (peak layers, swap rates against controls, IG agreement), limitations, and
questions. Then stop. Don't start I2.
