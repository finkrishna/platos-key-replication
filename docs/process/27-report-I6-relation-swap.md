**Status: AGENT_COMPLETE**

# I6: Does a swapped subject key carry the relation?

Every number is copied from `results/i6/results.json`. Within-model rows use the same reading function and are not the pre-registered labels. The pre-registered labels are the cross-model TEST cells only.

## Pre-registered readings (TEST, cross-model)

- `q15_to_smol` i2b L23→L10: **identity_sufficient**. ratio=0.9761904761904762 bootstrap low=0.888888888888889 high=1.0694073089883025 LEAK=0/325 CP lower=0.0 control LEAK=0/325.
- `smol_to_q15` i2b L13→L12: **identity_sufficient**. ratio=0.9719101123595506 bootstrap low=0.897586499845536 high=1.0372859740689135 LEAK=1/325 CP lower=0.000157813067400067 control LEAK=0/325.
- `smol_to_q15` val_argmax L20→L15: **identity_sufficient**. ratio=0.9333333333333333 bootstrap low=0.8333015267175572 high=1.0393269485977175 LEAK=1/325 CP lower=0.000157813067400067 control LEAK=0/325.

## Protocol

- prompts: primary template_index=1, newline sink prefix, last subject token
- max_targets_per_relation: 40
- seed_val: 0
- seed_test: 1
- i2b_cross: {'q15_to_smol': {'l_A': 23, 'l_B': 10}, 'smol_to_q15': {'l_A': 13, 'l_B': 12}}
- i2b_within_layer: {'q15': 12, 'smol': 10}
- grid: layer_grid n_points=8, the I2b grid
- argmax: VAL MATCHED-MISMATCHED on the grid only; ties smaller l_B then l_A
- test_cells: I2b cell and VAL argmax, scored once
- readings: pre-registered on TEST cross-model only. Within-model uses the same function and is not a pre-registered label.
- memory_cap: torch.mps.set_per_process_memory_fraction(0.5) on a 16 GiB machine = 8 GiB
- correctness: Primary template_index 1 only. A relation counts as known when the greedy first token of the newline-prefixed prompt is the answer. Within-model requires that model. Cross-model requires both models on every relation the trial uses.
- extra_exclusion: Trials are dropped when the r_s(X) first token equals the r_t(Y) first token, and when the HIT, LEAK, and STAY token ids are not three distinct ids. HIT, LEAK, and STAY are then mutually exclusive.
- sampling: At most 40 targets per relation, drawn independently on VAL (numpy seed 0) and TEST (numpy seed 1), relations in RELATIONS order. One source X per (target Y, r_s).
- other_subject: Same split, correct on r_s, different from X and Y, and r_s(Z) answer token different from r_s(X). The trial is dropped if no such Z exists.
- val_arms: VAL scores MATCHED, MISMATCHED, and BARE. RAND and the other-subject control are scored on TEST only.
- clopper_pearson: One-sided 95 percent Clopper-Pearson lower bound by binary search on the binomial survival (alpha 0.05, math.lgamma). Zero successes give a lower bound of 0. The bound is compared with the other-subject control LEAK point rate.
- bootstrap: Source-subject clusters, 1000 resamples, numpy seed 70, percentile 2.5 and 97.5 of the mismatched/matched HIT ratio.
- maps: Cross-model Procrustes maps are fit on fit-split primary-template newline keys paired by probe id, including items the model gets wrong. Within-model uses the source key with no map.
- part_b_protocol: smol to q15, lambda 2 frozen, I4c beta and Woodbury, three TEST batches of 100, the I4c FULL map. Donor state is the other CounterFact record for X with the lowest case_id and a different relation, else the template 'X is'.

## Validation curves

VAL only. Gap is MATCHED HIT minus MISMATCHED HIT.

### within_q15

n_val=140 n_test=362. Argmax {'l_A': 8, 'l_B': 8, 'gap': 0.042857142857142816}. I2b cell {'l_A': 12, 'l_B': 12}.

| l_A | l_B | grid | MATCHED | MISMATCHED | BARE | gap |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | True | 78/140 | 79/140 | 77/140 | -0.0071 |
| 4 | 4 | True | 107/140 | 102/140 | 103/140 | 0.0357 |
| 8 | 8 | True | 107/140 | 101/140 | 99/140 | 0.0429 |
| 12 | 12 | True | 97/140 | 98/140 | 96/140 | -0.0071 |
| 15 | 15 | True | 95/140 | 93/140 | 90/140 | 0.0143 |
| 19 | 19 | True | 93/140 | 92/140 | 91/140 | 0.0071 |
| 23 | 23 | True | 0/140 | 0/140 | 0/140 | 0.0 |
| 27 | 27 | True | 0/140 | 0/140 | 0/140 | 0.0 |

TEST:

- i2b L12→L12: MATCHED HIT 321/362 LEAK 2/362 STAY 14/362; MISMATCHED HIT 313/362 LEAK 3/362 STAY 13/362; BARE HIT 314/362 LEAK 1/362 STAY 20/362; OTHER HIT 15/362 LEAK 0/362 STAY 37/362; RAND HIT 25/362 LEAK 2/362 STAY 72/362
- val_argmax L8→L8: MATCHED HIT 332/362 LEAK 2/362 STAY 11/362; MISMATCHED HIT 329/362 LEAK 2/362 STAY 8/362; BARE HIT 331/362 LEAK 0/362 STAY 13/362; OTHER HIT 14/362 LEAK 0/362 STAY 30/362; RAND HIT 20/362 LEAK 0/362 STAY 75/362

### within_smol

n_val=190 n_test=397. Argmax {'l_A': 13, 'l_B': 13, 'gap': 0.052631578947368474}. I2b cell {'l_A': 10, 'l_B': 10}.

| l_A | l_B | grid | MATCHED | MISMATCHED | BARE | gap |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | True | 109/190 | 112/190 | 109/190 | -0.0158 |
| 3 | 3 | True | 140/190 | 134/190 | 130/190 | 0.0316 |
| 7 | 7 | True | 150/190 | 151/190 | 146/190 | -0.0053 |
| 10 | 10 | True | 157/190 | 149/190 | 139/190 | 0.0421 |
| 13 | 13 | True | 152/190 | 142/190 | 131/190 | 0.0526 |
| 16 | 16 | True | 109/190 | 111/190 | 93/190 | -0.0105 |
| 20 | 20 | True | 1/190 | 1/190 | 1/190 | 0.0 |
| 23 | 23 | True | 0/190 | 0/190 | 0/190 | 0.0 |

TEST:

- i2b L10→L10: MATCHED HIT 341/397 LEAK 0/397 STAY 17/397; MISMATCHED HIT 334/397 LEAK 0/397 STAY 19/397; BARE HIT 314/397 LEAK 0/397 STAY 31/397; OTHER HIT 13/397 LEAK 1/397 STAY 39/397; RAND HIT 22/397 LEAK 0/397 STAY 91/397
- val_argmax L13→L13: MATCHED HIT 323/397 LEAK 0/397 STAY 25/397; MISMATCHED HIT 319/397 LEAK 0/397 STAY 24/397; BARE HIT 298/397 LEAK 0/397 STAY 43/397; OTHER HIT 12/397 LEAK 1/397 STAY 44/397; RAND HIT 21/397 LEAK 2/397 STAY 105/397

### q15_to_smol

n_val=95 n_test=325. Argmax {'l_A': 23, 'l_B': 10, 'gap': 0.17894736842105263}. I2b cell {'l_A': 23, 'l_B': 10}.

| l_A | l_B | grid | MATCHED | MISMATCHED | BARE | gap |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | True | 31/95 | 31/95 | 31/95 | 0.0 |
| 0 | 3 | True | 41/95 | 43/95 | 42/95 | -0.0211 |
| 0 | 7 | True | 34/95 | 34/95 | 32/95 | 0.0 |
| 0 | 10 | True | 39/95 | 44/95 | 45/95 | -0.0526 |
| 0 | 13 | True | 25/95 | 28/95 | 30/95 | -0.0316 |
| 0 | 16 | True | 27/95 | 28/95 | 29/95 | -0.0105 |
| 0 | 20 | True | 2/95 | 2/95 | 2/95 | 0.0 |
| 0 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 4 | 0 | True | 38/95 | 35/95 | 36/95 | 0.0316 |
| 4 | 3 | True | 40/95 | 44/95 | 44/95 | -0.0421 |
| 4 | 7 | True | 51/95 | 55/95 | 52/95 | -0.0421 |
| 4 | 10 | True | 56/95 | 57/95 | 46/95 | -0.0105 |
| 4 | 13 | True | 63/95 | 64/95 | 57/95 | -0.0105 |
| 4 | 16 | True | 40/95 | 40/95 | 38/95 | 0.0 |
| 4 | 20 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 4 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 8 | 0 | True | 47/95 | 44/95 | 38/95 | 0.0316 |
| 8 | 3 | True | 69/95 | 65/95 | 57/95 | 0.0421 |
| 8 | 7 | True | 71/95 | 72/95 | 61/95 | -0.0105 |
| 8 | 10 | True | 76/95 | 77/95 | 69/95 | -0.0105 |
| 8 | 13 | True | 77/95 | 71/95 | 67/95 | 0.0632 |
| 8 | 16 | True | 49/95 | 48/95 | 40/95 | 0.0105 |
| 8 | 20 | True | 0/95 | 1/95 | 0/95 | -0.0105 |
| 8 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 12 | 0 | True | 45/95 | 44/95 | 23/95 | 0.0105 |
| 12 | 3 | True | 65/95 | 67/95 | 59/95 | -0.0211 |
| 12 | 7 | True | 79/95 | 75/95 | 72/95 | 0.0421 |
| 12 | 10 | True | 82/95 | 81/95 | 62/95 | 0.0105 |
| 12 | 13 | True | 78/95 | 80/95 | 68/95 | -0.0211 |
| 12 | 16 | True | 52/95 | 50/95 | 42/95 | 0.0211 |
| 12 | 20 | True | 0/95 | 1/95 | 0/95 | -0.0105 |
| 12 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 15 | 0 | True | 41/95 | 33/95 | 36/95 | 0.0842 |
| 15 | 3 | True | 66/95 | 65/95 | 57/95 | 0.0105 |
| 15 | 7 | True | 75/95 | 73/95 | 64/95 | 0.0211 |
| 15 | 10 | True | 79/95 | 75/95 | 62/95 | 0.0421 |
| 15 | 13 | True | 78/95 | 76/95 | 67/95 | 0.0211 |
| 15 | 16 | True | 55/95 | 48/95 | 39/95 | 0.0737 |
| 15 | 20 | True | 0/95 | 1/95 | 0/95 | -0.0105 |
| 15 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 19 | 0 | True | 41/95 | 40/95 | 29/95 | 0.0105 |
| 19 | 3 | True | 65/95 | 65/95 | 53/95 | 0.0 |
| 19 | 7 | True | 79/95 | 73/95 | 68/95 | 0.0632 |
| 19 | 10 | True | 77/95 | 78/95 | 64/95 | -0.0105 |
| 19 | 13 | True | 79/95 | 74/95 | 63/95 | 0.0526 |
| 19 | 16 | True | 49/95 | 46/95 | 37/95 | 0.0316 |
| 19 | 20 | True | 0/95 | 1/95 | 2/95 | -0.0105 |
| 19 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 23 | 0 | True | 35/95 | 32/95 | 31/95 | 0.0316 |
| 23 | 3 | True | 60/95 | 52/95 | 46/95 | 0.0842 |
| 23 | 7 | True | 70/95 | 61/95 | 46/95 | 0.0947 |
| 23 | 10 | True | 71/95 | 54/95 | 62/95 | 0.1789 |
| 23 | 13 | True | 70/95 | 55/95 | 54/95 | 0.1579 |
| 23 | 16 | True | 45/95 | 41/95 | 38/95 | 0.0421 |
| 23 | 20 | True | 0/95 | 1/95 | 0/95 | -0.0105 |
| 23 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 27 | 0 | True | 14/95 | 10/95 | 3/95 | 0.0421 |
| 27 | 3 | True | 38/95 | 24/95 | 26/95 | 0.1474 |
| 27 | 7 | True | 33/95 | 32/95 | 26/95 | 0.0105 |
| 27 | 10 | True | 38/95 | 25/95 | 20/95 | 0.1368 |
| 27 | 13 | True | 26/95 | 25/95 | 22/95 | 0.0105 |
| 27 | 16 | True | 22/95 | 25/95 | 12/95 | -0.0316 |
| 27 | 20 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 27 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |

TEST:

- i2b L23→L10: MATCHED HIT 210/325 LEAK 0/325 STAY 27/325; MISMATCHED HIT 205/325 LEAK 0/325 STAY 20/325; BARE HIT 210/325 LEAK 0/325 STAY 36/325; OTHER HIT 18/325 LEAK 0/325 STAY 29/325; RAND HIT 22/325 LEAK 0/325 STAY 77/325
- val_argmax coincides with the other cell at L23→L10.

### smol_to_q15

n_val=95 n_test=325. Argmax {'l_A': 20, 'l_B': 15, 'gap': 0.15789473684210525}. I2b cell {'l_A': 13, 'l_B': 12}.

| l_A | l_B | grid | MATCHED | MISMATCHED | BARE | gap |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | True | 12/95 | 10/95 | 9/95 | 0.0211 |
| 0 | 4 | True | 24/95 | 23/95 | 28/95 | 0.0105 |
| 0 | 8 | True | 22/95 | 25/95 | 21/95 | -0.0316 |
| 0 | 12 | True | 24/95 | 25/95 | 20/95 | -0.0105 |
| 0 | 15 | True | 22/95 | 29/95 | 20/95 | -0.0737 |
| 0 | 19 | True | 18/95 | 15/95 | 17/95 | 0.0316 |
| 0 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 0 | 27 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 3 | 0 | True | 19/95 | 18/95 | 10/95 | 0.0105 |
| 3 | 4 | True | 36/95 | 38/95 | 31/95 | -0.0211 |
| 3 | 8 | True | 26/95 | 26/95 | 22/95 | 0.0 |
| 3 | 12 | True | 24/95 | 24/95 | 21/95 | 0.0 |
| 3 | 15 | True | 21/95 | 23/95 | 20/95 | -0.0211 |
| 3 | 19 | True | 22/95 | 19/95 | 19/95 | 0.0316 |
| 3 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 3 | 27 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 7 | 0 | True | 19/95 | 18/95 | 20/95 | 0.0105 |
| 7 | 4 | True | 33/95 | 38/95 | 36/95 | -0.0526 |
| 7 | 8 | True | 33/95 | 37/95 | 35/95 | -0.0421 |
| 7 | 12 | True | 28/95 | 28/95 | 31/95 | 0.0 |
| 7 | 15 | True | 34/95 | 34/95 | 30/95 | 0.0 |
| 7 | 19 | True | 28/95 | 28/95 | 19/95 | 0.0 |
| 7 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 7 | 27 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 10 | 0 | True | 23/95 | 17/95 | 22/95 | 0.0632 |
| 10 | 4 | True | 35/95 | 46/95 | 40/95 | -0.1158 |
| 10 | 8 | True | 41/95 | 40/95 | 28/95 | 0.0105 |
| 10 | 12 | True | 34/95 | 32/95 | 36/95 | 0.0211 |
| 10 | 15 | True | 41/95 | 46/95 | 36/95 | -0.0526 |
| 10 | 19 | True | 42/95 | 34/95 | 26/95 | 0.0842 |
| 10 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 10 | 27 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 13 | 0 | True | 19/95 | 16/95 | 16/95 | 0.0316 |
| 13 | 4 | True | 49/95 | 45/95 | 33/95 | 0.0421 |
| 13 | 8 | True | 48/95 | 47/95 | 37/95 | 0.0105 |
| 13 | 12 | True | 30/95 | 33/95 | 34/95 | -0.0316 |
| 13 | 15 | True | 37/95 | 45/95 | 37/95 | -0.0842 |
| 13 | 19 | True | 31/95 | 42/95 | 31/95 | -0.1158 |
| 13 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 13 | 27 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 16 | 0 | True | 20/95 | 19/95 | 21/95 | 0.0105 |
| 16 | 4 | True | 40/95 | 44/95 | 35/95 | -0.0421 |
| 16 | 8 | True | 37/95 | 42/95 | 32/95 | -0.0526 |
| 16 | 12 | True | 27/95 | 33/95 | 31/95 | -0.0632 |
| 16 | 15 | True | 34/95 | 37/95 | 30/95 | -0.0316 |
| 16 | 19 | True | 35/95 | 37/95 | 30/95 | -0.0211 |
| 16 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 16 | 27 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 20 | 0 | True | 17/95 | 14/95 | 26/95 | 0.0316 |
| 20 | 4 | True | 46/95 | 36/95 | 36/95 | 0.1053 |
| 20 | 8 | True | 40/95 | 34/95 | 34/95 | 0.0632 |
| 20 | 12 | True | 43/95 | 36/95 | 29/95 | 0.0737 |
| 20 | 15 | True | 48/95 | 33/95 | 33/95 | 0.1579 |
| 20 | 19 | True | 42/95 | 35/95 | 26/95 | 0.0737 |
| 20 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 20 | 27 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 23 | 0 | True | 7/95 | 8/95 | 12/95 | -0.0105 |
| 23 | 4 | True | 26/95 | 25/95 | 22/95 | 0.0105 |
| 23 | 8 | True | 28/95 | 20/95 | 18/95 | 0.0842 |
| 23 | 12 | True | 17/95 | 28/95 | 20/95 | -0.1158 |
| 23 | 15 | True | 20/95 | 28/95 | 22/95 | -0.0842 |
| 23 | 19 | True | 18/95 | 22/95 | 20/95 | -0.0421 |
| 23 | 23 | True | 0/95 | 0/95 | 0/95 | 0.0 |
| 23 | 27 | True | 0/95 | 0/95 | 0/95 | 0.0 |

TEST:

- i2b L13→L12: MATCHED HIT 178/325 LEAK 0/325 STAY 38/325; MISMATCHED HIT 173/325 LEAK 1/325 STAY 33/325; BARE HIT 158/325 LEAK 3/325 STAY 40/325; OTHER HIT 16/325 LEAK 0/325 STAY 38/325; RAND HIT 16/325 LEAK 1/325 STAY 67/325
- val_argmax L20→L15: MATCHED HIT 150/325 LEAK 0/325 STAY 43/325; MISMATCHED HIT 140/325 LEAK 1/325 STAY 35/325; BARE HIT 142/325 LEAK 0/325 STAY 42/325; OTHER HIT 20/325 LEAK 0/325 STAY 36/325; RAND HIT 18/325 LEAK 0/325 STAY 77/325

## Part B

DONOR-OTHER-REL is descriptive. It is not one of the pre-registered Part A labels.

n=300 hits=97 rate=0.3233333333333333. CounterFact other-relation donors=28. Template 'X is' donors=272.
Stored comparators on the same 300 ids: FULL 101, BARE-D 80, RAND-DIR 49.
McNemar vs FULL: {'n01': 18, 'n10': 14, 'n_discordant': 32, 'p': 0.5966148958541453}.
McNemar vs BARE-D: {'n01': 21, 'n10': 38, 'n_discordant': 59, 'p': 0.036343179957053884}.
McNemar vs RAND-DIR: {'n01': 19, 'n10': 67, 'n_discordant': 86, 'p': 1.9409574271727468e-07}.

Same facts split by donor source. Counts are hits, not rates.

- `counterfact_other` n=28: DONOR-OTHER-REL 7, FULL 7, BARE-D 8, RAND-DIR 5.
- `template_X_is` n=272: DONOR-OTHER-REL 90, FULL 94, BARE-D 72, RAND-DIR 44.

