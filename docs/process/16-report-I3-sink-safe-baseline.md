**AGENT_COMPLETE**

# I3: Sink-safe bare-subject baseline (B-lex)

**Owner:** Grok (producer) · **QC:** Codex (I3/I4-QC, combined) · **PM:** Claude
**Branch / worktree:** `interp/i3-identity` in `<repo>`
**Status:** AGENT_COMPLETE

## Reading

The I2b identity reading **strengthens**. The sink prefix materially changes B-lex: on single-token subjects, B-lex(none) stays near 3–9% and B-lex(nl) rises to about 70–89%. Overall B-lex(nl) is at or above rotation on every direction. The pre-registered shared-key bar is unchanged and still fails (`not_shared_key`). Substituting B-lex(nl) into that bar does not make it pass; on P2 q15→smol the overall point check that passed with B-lex(none) fails with B-lex(nl), because rotation now sits 22 pp below the sink-safe identity baseline.

B-lex(nl) is within-model, so rotation falling below it is what a lossy map does. The comparison that matters is B-lex(nl) against self-swap. Self-swap minus B-lex(nl), from the stored hit arrays, with the same subject-clustered bootstrap as the rotation gap (1,000 resamples, seed 70 overall and seed 71 inside a stratum):

| direction | stratum | self-swap − B-lex(nl) | bootstrap 95% |
| --- | --- | ---: | --- |
| P2 q15→smol | overall | 0.044068 | [0.006035, 0.081968] |
| P2 q15→smol | single-token A | 0.079585 | [0.026206, 0.131582] |
| P2 q15→smol | multi-token A | 0.009967 | [−0.041560, 0.064534] |
| P2 smol→q15 | overall | 0.047458 | [0.001639, 0.102041] |
| P2 smol→q15 | single-token A | 0.054795 | [−0.007092, 0.125990] |
| P2 smol→q15 | multi-token A | 0.040268 | [−0.026630, 0.111128] |
| P1 q05→q15 | overall | 0.003876 | [−0.048361, 0.050886] |
| P1 q05→q15 | single-token A | 0.016878 | [−0.028439, 0.058615] |
| P1 q05→q15 | multi-token A | −0.007168 | [−0.091557, 0.070677] |
| P1 q15→q05 | overall | 0.058140 | [−0.009795, 0.127143] |
| P1 q15→q05 | single-token A | 0.101266 | [−0.003920, 0.226620] |
| P1 q15→q05 | multi-token A | 0.021505 | [−0.046073, 0.099670] |
| Popt q15→q15i | overall | 0.001748 | [−0.035179, 0.035215] |
| Popt q15→q15i | single-token A | 0.007547 | [−0.048517, 0.059056] |
| Popt q15→q15i | multi-token A | −0.003257 | [−0.056252, 0.042263] |

On P2 the overall gap is about 4–5 pp, with the bootstrap interval above 0, and the multi-token intervals include 0. On P1 q05→q15 and on Popt the gap is about 0. B-lex(nl) tracks self-swap. It is not equal to it on every stratum: P2 q15→smol single-token is still 8.0 pp below self-swap, and that interval stays above 0.

## Protocol (as run)

I2b selected cells, maps, pairs and split were reused. They were not recomputed. `sink_prefix` ∈ {`none`, `nl` = `"\n"`, `eot` = tokenizer `<|endoftext|>`} was prepended to the bare-subject prompt. The subject's last-token position is 0 for many `none` encodings and ≥ 1 for every `nl`/`eot` test item (unit-tested). B-lex was scored on the same I2b test pairs at the same selected B layer. Rotation, self-swap and C1–C3 in the main tables are the I2b test hit arrays. B-lex(none) was re-patched from the I2b lex-key cache; hit arrays match `results/i2b/results.json` exactly on all five directions (n_diff = 0).

P2 full-prompt robustness: prepend `"\n"` to every template, re-extract last-subject keys for q15 and smol (3,380 fit+test ids), refit the map at the I2b-selected cell on the same 3,219 fit ids, and re-score rotation, self-swap and C1–C3 on the same test pairs. No layer grid. That choice is the brief's allowed cut when a grid would dominate the MPS budget; extract+selected-cell eval was well under 3 h.

Environment: `.venv-interp` Python 3.11.15, torch 2.15.0, transformers 5.24.1, numpy 2.4.6, macOS arm64, MPS fp16, `HF_HUB_OFFLINE=1`. Patch-phase wall 272.1 s (extract of four models is additional, sequential, one GPU at a time). No downloads. I1/I2/I2b result files, `PlatosKey/`, and `docs/tasks/**` were not edited.

Commands:

```text
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-interp/bin/python interp/test_i3.py
PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-interp/bin/python interp/run_i3.py
```

`test_i3 passed`. Runner status `AGENT_COMPLETE`, identity label `strengthens`. Every number below is copied from `results/i3/results.json`.

## Sink residual norms

Mean L2 residual norm on 64 nl-prefixed bare subjects per model. Position 0 is the newline; positions ≥ 1 include the subject. Mid-depth position 0 is two orders of magnitude larger than the mean of later positions.

| model | n | layer 0 pos0 / pos≥1 | mid layer pos0 / pos≥1 | last layer pos0 / pos≥1 | mid ratio |
| --- | ---: | --- | --- | --- | ---: |
| q05 | 64 | 4.5 / 7.5 | 1683.5 / 19.6 | 129.1 / 87.4 | 86.1 |
| q15 | 64 | 15.1 / 22.4 | 11301.5 / 69.5 | 891.1 / 345.5 | 162.6 |
| q15i | 64 | 14.2 / 22.0 | 11089.4 / 68.2 | 598.3 / 326.0 | 162.6 |
| smol | 64 | 82.0 / 24.3 | 25435.8 / 248.3 | 2070.8 / 1901.4 | 102.4 |

## Test results (I2b pairs and selected cell)

Wilson 95% intervals. Clustered bootstrap is 1,000 resamples of source subjects, percentile 2.5/97.5, seed+70, for rotation − B-lex(nl). Single/multi is A's subject token count.

### P2 q15 → smol (decisive)

Selected l_A=23 → l_B=10. Test pairs 590. none regression: 220/590, n_diff=0.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation (I2b) | 358/590 | 0.606780 | [0.566796, 0.645382] |
| self-swap (I2b) | 512/590 | 0.867797 | [0.838071, 0.892763] |
| B-lex none | 220/590 | 0.372881 | [0.334802, 0.412605] |
| B-lex nl | 486/590 | 0.823729 | [0.790916, 0.852354] |
| B-lex eot | 232/590 | 0.393220 | [0.354618, 0.433204] |
| C1 (I2b) | 15/590 | 0.025424 | [0.015467, 0.041521] |
| C2 (I2b) | 15/590 | 0.025424 | [0.015467, 0.041521] |
| C3 (I2b) | 17/590 | 0.028814 | [0.018066, 0.045657] |

rotation − B-lex(none) = +0.233898. rotation − B-lex(nl) = −0.216949. Bootstrap of rotation − B-lex(nl): low −0.289037, high −0.146732, mean −0.216498.

I2b bar with B-lex(none): overall `holds=true`, `holds_with_multi=false`. Same bar with B-lex(nl) substituted: `holds=false`, `holds_with_multi=false`.

| stratum | n | rotation | self-swap | B-lex none | B-lex nl | B-lex eot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single-token A | 289 | 189/289=0.6540 | 268/289=0.9273 | 22/289=0.0761 | 245/289=0.8478 | 24/289=0.0830 |
| multi-token A | 301 | 169/301=0.5615 | 244/301=0.8106 | 198/301=0.6578 | 241/301=0.8007 | 208/301=0.6910 |

On SmolLM2, `eot` does not raise single-token B-lex (`<|endoftext|>` is token id 0, the same id as bos/eos). `nl` does.

P2 nl-prefix full-prompt robustness (selected cell only, n_fit=3219):

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | ---: |
| rotation | 406/590 | 0.688136 | [0.649640, 0.724198] |
| self-swap | 515/590 | 0.872881 | [0.843570, 0.897369] |
| C1 | 22/590 | 0.037288 | [0.024752, 0.055811] |
| C2 | 16/590 | 0.027119 | [0.016760, 0.043595] |
| C3 | 18/590 | 0.030508 | [0.019384, 0.047707] |

Headline rotation moves 0.606780 → 0.688136 (delta +0.081356). Transfer is not a sink artifact of the unprefixed relation prompt. Controls stay ≤ 5%.

### P2 smol → q15 (decisive)

Selected l_A=13 → l_B=12. Test pairs 590. none regression: 240/590, n_diff=0.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation (I2b) | 266/590 | 0.450847 | [0.411144, 0.491186] |
| self-swap (I2b) | 471/590 | 0.798305 | [0.764044, 0.828706] |
| B-lex none | 240/590 | 0.406780 | [0.367869, 0.446897] |
| B-lex nl | 443/590 | 0.750847 | [0.714400, 0.784050] |
| B-lex eot | 447/590 | 0.757627 | [0.721455, 0.790466] |
| C1 (I2b) | 19/590 | 0.032203 | [0.020712, 0.049747] |
| C2 (I2b) | 14/590 | 0.023729 | [0.014186, 0.039433] |
| C3 (I2b) | 13/590 | 0.022034 | [0.012921, 0.037330] |

rotation − B-lex(none) = +0.044068. rotation − B-lex(nl) = −0.300000. Bootstrap of rotation − B-lex(nl): low −0.387370, high −0.216966, mean −0.299085.

I2b bar with B-lex(none): `holds=false`, `holds_with_multi=false`. With B-lex(nl): `holds=false`, `holds_with_multi=false`.

| stratum | n | rotation | self-swap | B-lex none | B-lex nl | B-lex eot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single-token A | 292 | 147/292=0.5034 | 243/292=0.8322 | 25/292=0.0856 | 227/292=0.7774 | 225/292=0.7705 |
| multi-token A | 298 | 119/298=0.3993 | 228/298=0.7651 | 215/298=0.7215 | 216/298=0.7248 | 222/298=0.7450 |

nl-prefix full-prompt robustness (n_fit=3219):

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation | 347/590 | 0.588136 | [0.547977, 0.627154] |
| self-swap | 519/590 | 0.879661 | [0.850922, 0.903488] |
| C1 | 27/590 | 0.045763 | [0.031639, 0.065763] |
| C2 | 22/590 | 0.037288 | [0.024752, 0.055811] |
| C3 | 16/590 | 0.027119 | [0.016760, 0.043595] |

Headline rotation moves 0.450847 → 0.588136 (delta +0.137288). Controls stay ≤ 5%.

### P1 q05 → q15

Selected l_A=13 → l_B=4. Test pairs 516. none regression: 233/516, n_diff=0.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation (I2b) | 260/516 | 0.503876 | [0.460867, 0.546828] |
| self-swap (I2b) | 427/516 | 0.827519 | [0.792532, 0.857666] |
| B-lex none | 233/516 | 0.451550 | [0.409128, 0.494689] |
| B-lex nl | 425/516 | 0.823643 | [0.788402, 0.854102] |
| B-lex eot | 412/516 | 0.798450 | [0.761689, 0.830799] |
| C1 (I2b) | 7/516 | 0.013566 | [0.006587, 0.027734] |
| C2 (I2b) | 4/516 | 0.007752 | [0.003019, 0.019760] |
| C3 (I2b) | 6/516 | 0.011628 | [0.005340, 0.025134] |

rotation − B-lex(nl) = −0.319767. Bootstrap low −0.404729, high −0.230443. Bar with none: `holds=false`. With nl: `holds=false`.

| stratum | n | rotation | self-swap | B-lex none | B-lex nl | B-lex eot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single-token A | 237 | 130/237=0.5485 | 214/237=0.9030 | 9/237=0.0380 | 210/237=0.8861 | 197/237=0.8312 |
| multi-token A | 279 | 130/279=0.4659 | 213/279=0.7634 | 224/279=0.8029 | 215/279=0.7706 | 215/279=0.7706 |

### P1 q15 → q05

Selected l_A=19 → l_B=3. Test pairs 516. none regression: 149/516, n_diff=0.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation (I2b) | 203/516 | 0.393411 | [0.352198, 0.436199] |
| self-swap (I2b) | 346/516 | 0.670543 | [0.628859, 0.709706] |
| B-lex none | 149/516 | 0.288760 | [0.251332, 0.329309] |
| B-lex nl | 316/516 | 0.612403 | [0.569683, 0.653462] |
| B-lex eot | 308/516 | 0.596899 | [0.554010, 0.638356] |
| C1 (I2b) | 8/516 | 0.015504 | [0.007877, 0.030292] |
| C2 (I2b) | 3/516 | 0.005814 | [0.001979, 0.016952] |
| C3 (I2b) | 8/516 | 0.015504 | [0.007877, 0.030292] |

rotation − B-lex(none) = +0.104651 (I2b overall point check held on this non-decisive direction). rotation − B-lex(nl) = −0.218992. Bootstrap low −0.330226, high −0.106913. Bar with nl: `holds=false`.

| stratum | n | rotation | self-swap | B-lex none | B-lex nl | B-lex eot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single-token A | 237 | 88/237=0.3713 | 190/237=0.8017 | 7/237=0.0295 | 166/237=0.7004 | 163/237=0.6878 |
| multi-token A | 279 | 115/279=0.4122 | 156/279=0.5591 | 142/279=0.5090 | 150/279=0.5376 | 145/279=0.5197 |

### Popt q15 → q15i (positive control)

Selected l_A=8 → l_B=8. Test pairs 572. none regression: 273/572, n_diff=0.

| condition | k/n | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| rotation (I2b) | 487/572 | 0.851399 | [0.819908, 0.878201] |
| self-swap (I2b) | 491/572 | 0.858392 | [0.827424, 0.884577] |
| B-lex none | 273/572 | 0.477273 | [0.436628, 0.518221] |
| B-lex nl | 490/572 | 0.856643 | [0.825543, 0.882985] |
| B-lex eot | 466/572 | 0.814685 | [0.780781, 0.844391] |
| C1 (I2b) | 25/572 | 0.043706 | [0.029777, 0.063723] |
| C2 (I2b) | 25/572 | 0.043706 | [0.029777, 0.063723] |
| C3 (I2b) | 19/572 | 0.033217 | [0.021367, 0.051295] |

rotation − B-lex(nl) = −0.005245. Bootstrap low −0.044682, high 0.032258, mean −0.005113. Same-family transfer sits on top of sink-safe B-lex and self-swap. Bar with none: overall `holds=true`, `holds_with_multi=false`. With nl: `holds=false` (gap under 10 pp).

| stratum | n | rotation | self-swap | B-lex none | B-lex nl | B-lex eot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single-token A | 265 | 233/265=0.8792 | 233/265=0.8792 | 11/265=0.0415 | 231/265=0.8717 | 216/265=0.8151 |
| multi-token A | 307 | 254/307=0.8274 | 258/307=0.8404 | 262/307=0.8534 | 259/307=0.8436 | 250/307=0.8143 |

## Counterfactual bar (thresholds unmoved)

The official I2b bar still requires `holds_with_multi` on either P2 direction. That remains false.

| direction | I2b overall holds (B-lex none) | overall holds with B-lex(nl) | holds_with_multi none | holds_with_multi nl |
| --- | --- | --- | --- | --- |
| P2 q15→smol | true | false | false | false |
| P2 smol→q15 | false | false | false | false |
| P1 q05→q15 | false | false | false | false |
| P1 q15→q05 | true | false | false | false |
| Popt q15→q15i | true | false | false | false |

The bar was not changed. Substituting B-lex(nl) removes every overall point-check pass. The multi-token clause already failed in I2b because multi-token B-lex(none) was already a strong identity baseline.

## Limitations

- P2 full-prompt robustness ran at the I2b-selected cell only (no layer grid).
- Main-table B-lex vectors are sink-prefixed; they are still patched into the original unprefixed I2b target prompt. The robustness arm prefixes the target prompt as well.
- `eot` is a weak sink-fix on SmolLM2. `nl` is the prefix that matches the Plato's Imprint Qwen finding.
- MPS fp16, 1.5B/1.7B models. No new downloads.

## Files

- `interp/run_i3.py`, `interp/test_i3.py`
- `interp/run_i2.py`: optional `sink_prefix` on `lex_encode` (default `None`, encodings unchanged)
- `results/i3/results.json` (per-pair hit arrays for every B-lex prefix and for P2 robustness)
- `results/i3/summary.md` (machine copy of this report)
- `docs/process/16-report-I3-sink-safe-baseline.md`
- `.gitignore`: `results/i3/cache/`

I1/I2/I2b result files were not edited. `PlatosKey/` and `docs/tasks/**` were not edited.
