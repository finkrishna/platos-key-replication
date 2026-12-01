# I4c: Split hygiene and full re-run of I4 (both directions), from Codex QC Phase A

**Owner:** Grok · **QC:** Codex Phase B · **PM:** Claude · **Branch:** `interp/i3-identity`
**Start condition:** I4b reported (AGENT_COMPLETE or BLOCKED). Use I4b's numerics fix if it passed.

QC (`docs/reports/I34-QC.md` on `interp/i3-qc`, Critical finding): `run_i4.py:584` slices fit (1,200) and
preservation (200) from shuffled both-known *records* without deduplicating *subjects*, and
`results.json` doesn't serialize fit/preservation/background ids. The public claim "subject-disjoint
splits" is therefore unproven.

1. Build fit, preservation and background from both-known records with **one record per subject**,
   and make fit ∩ preservation = ∅ by subject. Background stays a subset of fit (as upstream), and the
   report says so explicitly. Keep VAL/TEST selection exactly as I4 (same seeds), so TEST facts are
   unchanged where pools allow; report any change.
2. Serialize every split's record ids and subjects in `results.json`, plus remaining-pool counts
   (dark/absent) after each batch is drawn.
3. Add assertions for all pairwise subject-disjointness claims you make.
4. Re-run **both directions**, all arms, VAL-only λ, with the I4b-fixed numerics for SmolLM2 as
   recipient. Keep the I4 results under `superseded_i4` in `results.json`.
5. Report wording fixes from QC:
   - say "sink prefix materially changes B-lex", not "the gap was entirely a sink artifact";
   - give "B-lex(nl) ≈ self-swap" with the actual gaps and CIs per stratum;
   - describe a collapsed edit as collapsed, never as `no_replication`.

Acceptance: assertions pass; ids serialized; pre-registered readings recomputed; every number traces to
results.json. Status at the top of `docs/process/22-report-I4-imprint-identity.md` (add an "I4c" section). Commit.
Model jobs in the foreground, one at a time.

## PM amendment after I4b (2026-12-01)

I4b is accepted as `BLOCKED` with a valid diagnosis: the closed-form edit fails with SmolLM2 as the
recipient in fp32 too (layer-5 ‖ΔW‖/‖W‖ ≈ 14.6, background leak 0.81). SELF-BARE, which uses no
cross-model map, also wiped preservation in I4, so the failure is the edit on this recipient, not the
map. Don't tune the method to make it work; that would stop being their method.

- Step 4 changes: re-run **smol → q15 only** (fp16 Qwen recipient, as in I4). For q15 → smol, keep
  the I4b diagnostics and the reading `invalid: closed-form edit does not preserve SmolLM2 recipient`.
- Add one cheap diagnostic for the report, with no TEST scoring: for q15 → smol at VAL λ = 2, the
  per-layer relative residual gap ‖H_tgt − H_curr‖/‖H_curr‖ and the background leak for FULL, SHUF
  and SELF-BARE. Compare with smol → q15 at its selected λ, to show what differs between the
  recipients.
