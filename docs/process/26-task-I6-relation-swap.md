# I6: A test where identity alone can't succeed (relation swap), small models, local

**Owner:** Grok · **QC:** Codex · **PM:** Claude · **Branch:** `interp/next` · **Status:** ASSIGNED 2026-12-01

## Question

Our public write-up (this repository) reads the swapped subject key as
mostly an *entity vector*. If that's right, a key taken from a prompt about relation r_s should work just
as well when patched into a prompt asking relation r_t about another subject. If the key also carries
relation-specific content, a mismatched-relation key should do worse, or leak the *source* relation's
answer.

## Data

Use `interp/data/probes_v2.jsonl` (country relations: capital, currency, central bank, main exchange
city; company: HQ country, sector). Use subjects with ≥ 2 relations that the relevant models answer
correctly. **Exclude** (subject, r_s, r_t) triples where r_s(X) and r_t(X) share the first answer token
(e.g. capital = exchange city), and target pairs where r_t(X) and r_t(Y) share a first token. Use the I2b
subject split (`split_v2.json`): VAL subjects for layer choice, TEST subjects scored once.

## Part A: activation swap (I2b machinery; same cells, maps and sink-safe prompts as I3's `nl` robustness arm)

For target prompt "r_t about Y", patch at Y's last subject token one of:
- **MATCHED:** key(X) from the r_t prompt (= the usual swap)
- **MISMATCHED:** key(X) from an r_s prompt (r_s ≠ r_t)
- **BARE:** key(X) from the sink-safe bare subject
- controls: random same-norm vector; key from a different subject with the same r_s

Score three outcomes per patch: **HIT** (greedy first token = r_t(X)), **LEAK** (= r_s(X)), **STAY**
(= r_t(Y)). Run **within-model** (q15, smol: self keys) and **cross-model** (q15↔smol with the I2b maps
refit on the `nl` keys, as I3). Also run a **layer sweep on VAL** (the I2b grid), because relation content
may enter the subject token later than identity. Report curves by layer from VAL only; TEST at the I2b
cell **and** at the VAL-argmax of (MATCHED − MISMATCHED) for each direction, both stated in advance.

## Part B: Imprint with an other-relation donor (smol → q15; I4c setup, λ = 2, frozen)

Add arm **DONOR-OTHER-REL**: donor full-prompt states for the same subject X, but from a CounterFact
prompt or a template of a *different relation* than the test fact. Use the I4c TEST facts where such a
prompt exists for X (from CounterFact's other records for X, or a neutral template "X is" if none, and
say which). Compare with FULL, BARE-D and RAND-DIR from I4c/I4d on the same facts.

## Pre-registered readings (TEST, cross-model, at each of the two pre-stated cells)

- `identity_sufficient`: MISMATCHED HIT ≥ 0.9 × MATCHED HIT (bootstrap lower bound of the ratio ≥ 0.8)
  and LEAK ≤ 5%.
- `relation_carried`: MISMATCHED HIT ≤ 0.8 × MATCHED HIT (bootstrap upper bound < 0.9), **or** LEAK ≥ 10%
  with exact-binomial lower bound above the same-relation-other-subject control's LEAK.
- otherwise `inconclusive`. Part B is reported descriptively (post-hoc-style, n permitting) with McNemar.

## Rules

Memory ≤ 8 GB, one model at a time, checkpoints per arm, model jobs in the foreground. Subject-clustered
bootstrap. Every number traces to `results/i6/results.json`. Report: `docs/reports/I6-relation-swap.md`,
with the status line at the top. Don't edit earlier results, `PlatosKey/`, or `docs/tasks/**`.
