# I3/I4 deep QC (Codex), adversarial, not superficial

**Owner:** Codex (independent QC) · **PM:** Claude · **Worktree:** `<qc-worktree>`, branch `interp/i3-qc`
**Scope:** I3 (sink-safe B-lex), I4 (Plato's Imprint identity test), and I4b (SmolLM2 edit fix) once it lands.
**Status:** ASSIGNED 2026-12-01. These results will be made **public** and used to reply to the method's author,
so the standard is "would a hostile expert reviewer find a hole?". Re-deriving numbers from the producer's
JSON is necessary but nowhere near sufficient.

## Environment

- Python: `<repo>/.venv-interp/bin/python` (torch, transformers, numpy installed).
- Producer worktree (read-only for you): `<repo>`. Caches: `results/i2b/cache`,
  `results/i3/cache`, `results/i4/cache`. CounterFact: `data/counterfact.json`.
- Upstream Imprint source at 26f53a1:
  `<local path>
- HF weights are in `~/.cache/huggingface/hub` and do exist (symlinks into a xet blob store, so `du` looks
  tiny; check with `ls -lL`). Load with `local_files_only=True` from the snapshot dirs. Your sandbox has
  no MPS, so use CPU fp32.
- You probably can't `git commit` (sandbox); leave files uncommitted and the PM commits.

## Phase A: no model loading (start now; Grok is using GPU/RAM)

1. **Independent re-implementation, not re-reading.** Write your own minimal versions (in `qc/`) of:
   centred scaled orthogonal Procrustes; the whitened variant (α, γ); the sequential Woodbury
   down-proj update (Eq. 2–3 of their paper). Compare on synthetic data with known answers against
   (a) the producer's `vendor_imprint/stage2.py` and (b) upstream `scripts/run_h60.py`
   functions. Report max relative differences. Diff vendored vs upstream line by line and list
   every semantic change (device, dtype, defaults, prefixes, masking).
2. **Data hygiene in I4.** From the code and results.json: confirm VAL, TEST batches, the fit set
   (1,200), background (600) and preservation (200) are **subject-disjoint**. CounterFact repeats
   subjects across records, so check subjects, not record ids. Confirm the donor-right/recipient-wrong
   filter is applied with the same prompt formatting (sink prefix) used at evaluation. Confirm the
   65/35 dark/absent stratification and what happened when the pool was short (batch 3 has 97/3 in
   q15→smol and 272/28 overall in smol→q15; is that a bug or pool exhaustion?).
3. **The arms really differ only in their targets.** Prove BARE-D / SELF-BARE prompts contain no
   relation text (inspect the actual strings), BARE-D's map is fit on bare↔bare states of the
   *fit* subjects only, and every arm uses the same edit layers, λ, β, background keys and facts.
   Check λ was selected on VAL using FULL only, and that TEST was evaluated once (look for any loop
   over TEST with varying settings).
4. **Statistics.** Recompute from the per-fact hit arrays: pooled rates, McNemar (exact), paired
   bootstrap CIs (stratified by batch), and the pre-registered reading logic, and check it matches the
   brief's definitions *exactly*. Is pooling three batches drawn from overlapping pools valid (are any
   facts or subjects shared across TEST batches)?
5. **I3 audit.** lex_encode default unchanged; with nl/eot the subject's last token is never at position
   0; same B layer, pairs and patch position as I2b; recompute all rates, CIs and clustered bootstraps;
   B-lex(none) equals I2b. Check the claim framing: B-lex(nl) is within-model, so "rotation < B-lex"
   is expected for any lossy map. The real claim is B-lex(nl) ≈ self-swap; check it per stratum. Is
   the I2b-selected B layer early enough that selection favours identity?
6. **Claims audit.** List every sentence in both producer reports that makes a claim. Mark each
   supported / overstated / unsupported, with the evidence.

## Phase B: model runs (start only after `docs/process/22-report-I4-imprint-identity.md` in the producer worktree has an I4b section with AGENT_COMPLETE/BLOCKED; the PM will tell you)

7. **Independent reproduction on CPU fp32** for smol→q15 TEST batch 1 (100 facts), arms FULL, SHUF,
   BARE-D, SELF-BARE at the producer's VAL-selected λ: report hit-level agreement (Cohen's κ and
   discordant counts) with the producer's MPS fp16 arrays. If CPU time is too long, do 50 facts and say so.
8. **Adversarial controls the producer did not run** (same batch, same λ):
   - **RAND-DIR:** targets = recipient current state + a random direction with the same per-layer norm
     as FULL's residual gap. Does *any* perturbation of that size "unlock" dark memories?
   - **WRONG-SUBJ-DONOR:** FULL-style targets from the donor's full prompt for a *different* subject with
     the same relation (a relation-preserving shuffle; SHUF shuffles the map, not the subject).
   - **DONOR-KNOWS-NOTHING:** facts the donor also gets wrong. FULL should not beat SHUF there; if it
     does, the gain isn't donor knowledge.
9. **I3 spot reproduction:** recompute B-lex(nl) and self-swap for 100 P2 q15→smol test pairs on CPU
   from scratch (your own hook code) and compare hits.
10. **I4b review:** is the fix minimal and principled? Did the sanity gate run before any TEST look
    (check timestamps/logs)? Re-run the q15→smol preservation check for one λ on CPU fp32.

## Deliverable

`docs/reports/I34-QC.md`: a verdict at the top (PASS / PASS-WITH-FIXES / FAIL) **per task** (I3, I4
smol→q15, I4b q15→smol), findings ranked Critical/High/Medium/Low with file:line evidence, the claims
table, the reproduction tables, the adversarial-control results, and a short "what a hostile reviewer
would say and whether it holds". Put your code in `qc/` (new files only). Do not edit producer files.
