# Part B independent QC report

- **Status:** AGENT_COMPLETE
- **Reviewer:** Gemini 4 Hydrogen High (external subscription agent)
- **Date:** 2026-11-25
- **Scope:** Read-only review of the Part B task, report, backend, model registry, reference checker and comparison UI. No tests were run and no files were edited by the reviewer.

## Recommendation

Accept Part B for the requested visual comparison. Keep the existing P1-R fixed tolerances and retain the model B **FAIL** in the reference panel. This is the conservative display: it reports the actual threshold result and localizes the affected layer. The independent review found no Severity 1 or 2 defects and no blocker to the owner trying the Compare models tab.

The 1.5B layer-0 attention failure is consistent with fp32 numerical sensitivity: logits reach about 24,250, where a single fp32 ULP is about 1.95e-3. The report's independent fp64 arbitration found the explorer's layer-0 attention closer to fp64 than the Transformers fp32 reference. The MLP differences at layers 1–5 may be propagated effects, but that cause was not independently established. Do not describe the whole reference stack as wrong; keep the measured FAIL and this limitation visible.

## Verified implementation properties

- Models run sequentially through the same engine and decoding settings. The code checks equality of rendered prompt, template, prompt token IDs, settings and EOS IDs before comparisons.
- Token alignment stops at the first generated token divergence and uses exact token IDs; each model's trace remains separate.
- Raw measurements use separate model scales. Dimensionless normalized views share a scale and explain their formulas. Relative-depth alignment is described as a display convention, with no causal claim.
- The server is loopback-only, rejects foreign Host headers, uses a restrictive CSP, avoids logging prompts, and keeps traces in process memory. The new comparison path releases model B after its bounded trace is captured.
- The pinned revision, config/tokenizer blobs, weights size and SHA-256 are checked before load. Wrong revision, blob and hash controls were rejected.

## Findings

| Severity | Finding | Smallest follow-up |
|---|---|---|
| 3 · Low | If model B weights are missing, `renderStructure()` reads parameter groups before the UI checks `weights_present`, so the missing-weights state can throw instead of displaying its intended banner. This does not affect this machine now that the pinned checkpoint is cached. | Check `weights_present` before rendering weight-dependent sections. |
| 3 · Low | Malformed POST JSON (non-object bodies or invalid `Content-Length`) and non-string system values are not consistently rejected as a clean 400; a malformed request can fail in the background job. | Validate object/body field types and content length before starting a job. |
| 4 · Informational | Per-layer reference metrics are rounded to 3 significant figures for chart output, while the verdict uses unrounded maxima. A value just above tolerance could be rounded to the tolerance and appear “all within tolerance” beside a failing global row. This did not occur in the observed run. | Preserve enough chart precision or mark the worst layer from the unrounded maximum. |
| 4 · Informational | `selfcheck_compare.py` docstring says both reference checks must PASS, but the script records PASS/FAIL without failing on model B's known numerical mismatch. | Align the docstring with the actual reporting behavior. |

## Evidence limits

The review was code and report inspection only. The reviewer did not rerun producer checks or browser flows. Runtime, peak memory and browser evidence are therefore Claude's reported results, not independent reproductions.
