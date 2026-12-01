# I2b-QC: Independent review of I2b (scaled-fit cross-model transfer)

**Owner:** Codex (independent QC) · **PM:** Claude · **Worktree:** `<qc-worktree>`, branch `interp/i2b-qc` at I2b head `19fe255`.
Read-only on producer files. Write only `docs/process/13-report-I2b-QC.md`. The PM commits it, because your sandbox can't write the shared git index.

## Environment (verified by the PM; don't conclude it's missing)

- Python with every dependency: `<repo>/.venv-interp/bin/python`. Read-only use is fine; don't pip-install into it. If you need anything else, make a venv under `/tmp`.
- Model weights ARE cached. Snapshot files are symlinks into `~/.cache/huggingface/hub/models--*/blobs/` (xet layout), so `du` under-reports them; check with `ls -lL`. Use `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.
- Key caches from the producer run (fp16 `.npz`): `<repo>/results/i2b/cache/`. These let you refit maps and redo the learning curve without inference. Patching still needs a forward pass (CPU fp32 is fine; MPS is unavailable in your sandbox).
- Scratch: `/tmp/i2bqc/`.

## Checks

1. **Probe facts:** sample 60 non-blank answers from `data/probes_v2.jsonl` (stratified across relations, seeded) and check them against your knowledge. Flag wrong or contested ones. Estimate the error rate.
2. **Split integrity:** fit/val/test are disjoint; I1's 31 test subjects are in test; I1/I2 fit subjects aren't in test; fit keys include no val/test subjects in any template.
3. **Learning curve from cache:** using the cached keys, refit the P2 q15→smol and smol→q15 maps at the selected cells for nested n (the producer's order), and confirm the map's train-side stats match (n, s, orthogonality). Recompute **validation** transfer for at least 3 n-points on CPU and compare with `results.json`. State the tolerance.
4. **Test cell reproduction:** on CPU fp32, reproduce the P2 q15→smol test numbers (rotation, self-swap, B-lex, C1–C3), or a seeded ≥200-pair subset if the full set is too slow. Compare and explain any MPS-fp16 vs CPU-fp32 drift.
5. **B-lex in the multi-token stratum:** B-lex is 0.66–0.80 for multi-token A-side subjects. Confirm it's computed at B's last subject token of the bare-subject prompt at l_B, with the same leading-space convention, and isn't accidentally B's clean template key. Explain why it's so high (for example, B's bare-subject state carries full subject identity).
6. **Reading:** check that `not_shared_key` follows from the stored thresholds, and that the bootstrap is clustered by source subject as stated.
7. **Claims:** every number in `docs/process/11-report-I2b-scaled-fit.md` must be in `results.json` or labelled as a run-log observation.

## Deliverable

`docs/process/13-report-I2b-QC.md`: verdict (`PASS` / `PASS-WITH-FIXES` / `FAIL`), findings by severity with file:line and a reproduction for each, the fact-error estimate, the reproduction diffs and tolerances, and your interpretation of the multi-token B-lex result. Don't push.
