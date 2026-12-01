# W0 independent claim audit — weight editing and grafting

- **Status:** Gemini AGENT_COMPLETE; PM review complete; W0 landscape returned for revision
- **Reviewer:** Gemini 4 Hydrogen High; Codex PM checked the highest-impact source claims
- **Date:** 2026-11-25
- **Scope:** Read-only review of `docs/reports/WEIGHT-EDITING-LANDSCAPE.md`, the W1/W2 records, and primary papers/repositories. No files were changed by Gemini; no weights, models, or evaluation data were accessed by Gemini.

## PM decision

Return the landscape report for correction before treating it as an accepted research baseline. Its broad direction is useful, but it contains material citation, equation, licensing, compatibility, and protocol errors.

## Highest-impact findings

1. **The proposed donor pair cannot be merged.** The report pairs `Qwen2.5-0.5B` (24 layers, width 896) with `Qwen2.5-Math-1.5B` (28 layers, width 1536) as if their task vectors shared parameter coordinates. The shapes do not match; the delta and proposed DARE-TIES operation are undefined for those tensors. Remove the 1.5B math donor from a 0.5B merge plan.
2. **The report proposed the FinQA dev Discovery slice for exploratory tuning.** That conflicts with the frozen v1.0 protocol. W2 correctly used a held-out train selection subset instead. Keep v1.0 Discovery and test unopened for side-track tuning.
3. **W2 v7 confirms the chosen 0.5B pair is below the task floor.** Alpha-1 scored 0/202 strict-correct, and no interpolation alpha qualified; confirmation was correctly skipped. The pair cannot establish a FinQA improvement under this protocol. This is a floor stop, not evidence that all direct weight manipulation fails.
4. **There are substantial technical inaccuracies:**
   - The “if and only if” claim for linear mode connectivity is too strong. Shared initialization is a useful empirical condition for direct task-vector methods, not a universal theorem; permutation alignment can sometimes connect independently trained same-architecture models.
   - “Cross-architecture merging is mathematically undefined” overstates the case. Direct elementwise addition with mismatched shapes is undefined; alignment, representation stitching, routing, and output-space methods are other, learned constructions.
   - The blanket claim that training-free layer grafting necessarily destroys capability is unsupported. SOLAR’s depth up-scaling used continued pretraining to recover and improve, while other layer-composition methods exist; each requires evidence and compatible representations.
   - The DARE rescaling `1/(1-p)` preserves the expected update; it does not prevent numerical explosion. Higher drop rates increase variance.
   - TIES sign election must use trimmed task vectors, not the original untrimmed vectors.
   - The ROME rank-one update equation in the report has an incorrect `1 +` in the denominator. Its stated MEMIT equation also conflates a batched least-squares update with generic model editing.
5. **Citation/license errors need correction before reuse:** MergeKit’s current license is LGPL-3.0, TIES-Merging is BSD-3-Clause, and EasyEdit is MIT. The report misattributes StitchLLM and its arXiv ID; ACL Anthology identifies it as Hu et al., ACL 2025. It also confuses the representation-stitching paper/arXiv IDs and lists Git Re-Basin under stitching rather than permutation alignment. The audit also flags unverified root licenses for MergeLM and FuseLLM.
6. **Thresholds are unlabeled and inconsistent.** The stated perplexity, FinQA, and IFEval cutoffs are PM-selected engineering choices, not thresholds established by the cited papers. The IFEval stop and go margins leave a gap and conflict with v1.0's clustered interval criteria. Label project thresholds explicitly and align them with the frozen protocol before proposing another run.

## Corrections that preserve the useful core

- Keep the distinction between factual association edits (ROME/MEMIT) and broad procedural capability transfer. The sources support treating these as different aims, not assuming a fact edit teaches a multi-step FinQA program.
- Keep the practical rule that naive elementwise merges require compatible tensor coordinates, and that cross-family work needs alignment or a different transfer mechanism.
- Keep the visual-learning guidance: display measured parameter deltas and behavior separately, and do not claim that a visualized tensor change caused a capability change.
- For the current 0.5B pair, W1 verified compatible tensor shapes, but base/instruct runtime templates and EOS settings differ. Any comparison must pin shared runtime settings and clearly scope tied embedding/padding rows.

## Recommended next step after W2

Retain the W2 stop and do not run confirmation or reuse the 202-row selection slice. Before another merge, qualify a stronger train-only baseline on a fresh, preregistered subset. Require enough strict-correct outputs to make an edit informative (the W2 guard used `max(15, ceil(0.05 × N))`). If no same-base donor pair at an appropriate size is verified, do not materialize a merge. Prioritize checking whether a candidate model can produce valid, correct FinQA DSL before investing in weight operations.

## Sources checked by PM

- [Git Re-Basin, Ainsworth et al.](https://arxiv.org/abs/2209.04836)
- [ROME, Meng et al.](https://arxiv.org/abs/2202.05262)
- [StitchLLM, ACL Anthology 2025](https://aclanthology.org/2025.acl-long.1305/)
- [MergeKit official repository](https://github.com/arcee-ai/mergekit) and [release history](https://github.com/arcee-ai/mergekit/releases)
- [EasyEdit official license](https://github.com/zjunlp/EasyEdit/blob/main/LICENSE)
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)

## Evidence limits

Gemini used web search summaries and selected primary-source links; it did not clone repositories, inspect full checkpoint files, rerun W2, or independently reproduce runtime data. The model-shape incompatibility and W2 stop are supported by existing local W1/W2 records. PM checked the MergeKit release/license evidence, the StitchLLM ACL 2025 citation, and the ROME update equation. Remaining detailed license entries should be verified against official repository files before changing the research report.
