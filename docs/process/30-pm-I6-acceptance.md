# I6 PM acceptance

**Decision: ACCEPTED with caveats (Part A); Part B reported descriptively only.**

Evidence: producer report `docs/reports/I6-relation-swap.md` (f438656), independent QC
`docs/reports/I6-QC.md` (round 2, 4711f33): PASS-WITH-CAVEATS. Counts, Clopper–Pearson, all seven
subject-cluster bootstraps reproduce exactly; CPU fp32 rerun κ = 1.00 (MATCHED), 0.987 (MISMATCHED);
20 sampled trials decode correctly; MATCHED vs MISMATCHED keys distinct (mean cos 0.92).

What may be said publicly:
- At the pre-registered cross-model cells, a key taken from a *different relation* prompt for the same
  subject transfers 93–98% as often as the matched key and leaks the source answer in ≤ 1/325 trials.
  This meets the pre-registered `identity_sufficient` rule *at those cells*.
- VAL showed larger matched–mismatched gaps (~16–18 pp) at late source layers; on TEST these shrank to
  1.5–3 pp. Say so; do not claim identity-only representations in general.

What may not be said:
- Part B (Imprint DONOR-OTHER-REL) is not evidence of cross-relation transfer: 272/300 donors are an
  `X is` fallback (close to, not equal to, bare-subject states; cos 0.94) and use a different map from
  BARE-D. Genuine other-relation donors: 7/28 vs BARE-D 8/28, descriptive only.

Co-signed by PM (Claude). Public-repo update waits for I7.
