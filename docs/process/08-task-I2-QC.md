# I2-QC: Independent review of I2 (cross-model Procrustes key transfer)

**Owner:** Codex (independent QC) · **PM:** Claude · **Worktree:** `<qc-worktree>`, branch `interp/i2-qc` at I2 head `4a92c06`.
Read-only on producer code. Write only `docs/process/09-report-I2-QC.md`.

## Checks

1. **Map correctness:** read `interp/procrustes.py`. Check the centering and fit means (no test leakage), the SVD orientation (Z_Bᵀ Z_A → R maps A→B), the scale, the application to z_A, and that the mapped key is written at B's last subject token in B's own tokenization. Run `interp/test_procrustes.py`.
2. **Leakage:** map-fit, validation and test subjects are disjoint. Selection uses validation only. Test is evaluated once.
3. **Baselines:**
   - B-lex is B's bare-subject state at l_B, with the leading-space convention.
   - Self-swap uses the same test pairs.
   - C1–C3 are implemented as specified.
   - Success is B's own answer token for X.
4. **Reproduce:** on CPU fp32, reproduce at least the P2 q15→smol test cell and one P1 direction, with outputs in a scratch folder. State the tolerance.
5. **PM hypothesis (key question):** the map is fit on only 57–90 keys (`n_map_fit`), in 896–2048 dimensions. The Plato's Key paper fit on up to about 5,000 facts. With n ≪ d, the Procrustes rotation is determined only on an ≤n-dimensional subspace. Is the weak transfer (rotation/self-swap 0.09–0.24) plausibly an artifact of fit size rather than evidence against a shared key? Test it cheaply with a read-only experiment:
   - (a) a learning curve: refit on subsets of n = 15/30/45/max on one P1 and one P2 direction at the selected cell, then score test, to see whether transfer is still rising at max n;
   - (b) optionally, fit using keys from additional subject strings (for example, all probe subjects under every relation's template, including items the models get wrong, since fitting does not need correctness). Report whether test transfer improves.
   Write any scratch code outside `interp/`.
6. **Claims:** every number in `docs/process/07-report-I2-procrustes-swap.md` must be in `results.json` or labelled as a log observation. Check that the "mixed" reading is applied faithfully to the pre-registered thresholds.

## Deliverable

`docs/process/09-report-I2-QC.md`: verdict (`PASS` / `PASS-WITH-FIXES` / `FAIL`), findings by severity with file:line and a reproduction for each, results of the fit-size experiment, and a recommendation for the follow-up (I2b) design: target fit n, probe expansion, validation size. Commit only that report and this brief on `interp/i2-qc`. Don't push.
