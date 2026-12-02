# I7c: frozen manifest + WRONG-SUBJ exclusion fix (Grok)

**Why:** Codex I7 QC (`docs/reports/I7-QC.md`, a30fdb0) is PENDING-RERUN on three findings:
(1) Stage 1 output lacks VAL/fit/bg/preserve/DKN IDs and fact records, so nothing can be independently
rerun; (2) the 28/105 strictly-absent hits can't be identified (only dataset indices); (3)
`extra_ids_for_batches` excludes VAL/TEST subjects only, not fit/bg/preserve/DKN/swap-fit, the same class
of leak we fixed at 1.5B (I4d).

**Allowed files:** `kaggle/i7/**`, `interp/i7_*.py`, `results/i7/**`, `docs/reports/I7-scale-7b-kaggle.md`
(append an I7c section). Don't touch `qc/`.

## Steps
1. **Local, no GPU first.** Map every saved TEST dataset index (both directions) to its CounterFact
   record: case_id, subject, relation_id, prompt, target_true first token (recipient tokenizer). Write
   `results/i7/test_facts.json`. List the 28 Mistral→Qwen FULL-absent hits and the BARE-D overlap with
   those fields. Check whether `kaggle kernels output` for stage1 v2 contains anything beyond the JSON
   (recall vectors?) that lets you rebuild the split without GPU. If so, rebuild and verify it
   reproduces the saved TEST indices exactly, then emit the full manifest locally and skip the recall
   part of step 2.
2. **One private Kaggle kernel `i7c`** (≤ 2 wall-clock hours = 4 device-hours on 2×T4; current tally
   9.154/20; hard stop if it would exceed 13.5):
   - replay the exact Stage 1 split (same seeds/code); assert TEST indices equal the saved ones, else
     stop and report;
   - dump `manifest.json`: for each direction, case_ids + dataset indices for VAL, 3 TEST batches, fit,
     bg, preserve, DKN, swap-fit, swap targets, wrong-subj extras; plus prompt/subject/relation/target
     per fact;
   - fix `extra_ids_for_batches` to exclude subjects in every other pool (VAL, TEST, fit, bg, preserve,
     DKN, swap-fit); record the realized overlap of the OLD extras with each pool;
   - rerun only WRONG-SUBJ-DONOR, both directions, at the frozen λ (0.5 / 5.0), three TEST batches.
     Don't rerun other arms.
3. Report old vs new WRONG-SUBJ counts and the FULL − WRONG McNemar per direction; overlap table;
   updated GPU tally. Commit; end with AGENT_COMPLETE / BLOCKED.

Credentials: never print or commit. Kernels private. Never use Gemini.
