# I7 PM acceptance

**Decision: ACCEPTED with caveats.** Evidence: producer report `docs/reports/I7-scale-7b-kaggle.md`
(7de26e4, I7c 7d89575); independent QC `docs/reports/I7-QC.md`, rounds 1–6: PASS-WITH-CAVEATS.
Independent 7B rerun (Codex's own extraction, pairing, maps, targets, scoring, plus Imprint's own stage2 edit math;
validated locally on I4c, κ FULL 1.00) of M→Q batch 1: FULL 34 vs 34 (κ 0.96), BARE-D 29 vs 27 (κ 0.85),
RAND-DIR 8 vs 6 (κ 0.69).

May be said publicly:
- At 7B (Mistral-7B ↔ Qwen2.5-7B) Stage 0 reproduces Imprint's reported transfer within our ±8 pp gate (33% vs 39%).
- Swap: rotated key ≈ self-swap (0.99 M→Q; 0.79 Q→M); bare-subject baseline ≈ self-swap (1.00; 0.90). Fit 2,157 < 3,000.
- Imprint beats the same-size random push and the corrected wrong-subject donor in both directions.
  The donor's bare state accounts for ~87% (M→Q, CI 0.71–1.05) / ~59% (Q→M, CI 0.36–0.78) of FULL's gain over the random push.
- M→Q: 28/105 facts the recipient ranked outside its top 10 were recovered (shuffled map 0, random push 0 on the
  same targets; bare donor 24). Some are guessable from the name; it's a count, not a causal claim.
- Donor-doesn't-know: no detectable effect (n = 100 each; not proof of zero).

Caveats to state: one 7B pair; first-token scoring; Q→M λ chosen by a tie rule (all λ tied on VAL); the tie rule and
the layer pair were fixed in Stage 1 code, not in the brief; preservation compared only in aggregate (producer didn't save per-fact).
Process lessons to record: missing manifest (fixed in I7c), WRONG-SUBJ extra-pool leak recurred (fixed), and the
first QC kernel was invalid (caught by PM review before GPU spend).
GPU used ≈ 10.7 of the 20 device-hours budgeted.
