# Reproduce each experiment

Commands are from the repository root, with the packages in `requirements.txt` installed. Python 3.11 is the version that produced the shipped results (torch 2.15.0, transformers 5.24.1, numpy 2.4.6).

Models load by Hugging Face id and pinned revision. The cache is the normal Hugging Face cache (`HF_HOME`, or the default under the user cache directory). A missing revision is downloaded. Nothing in the code points at a local checkout of the weights.

The recorded runs were on an Apple M4 with 16 GB of memory, MPS, fp16 except where a note says fp32. A CPU rerun will not match token outcomes bit for bit. `python scripts/verify_results.py` checks the JSON already in `results/` and does not need the weights.

Peak resident memory was not written into the I1, I2, I2b, or I3 JSON. The I4 figures below are process RSS plus the MPS driver, as recorded by the producer.

| Step | Models | Recorded time | Peak memory | Command |
| --- | --- | --- | --- | --- |
| I1 inspection | Qwen2.5-0.5B, Qwen2.5-1.5B-Instruct | about 57 minutes (`runtime_sec` 961 and 2468 in the producer log; the shipped JSON has no single wall-clock field) | not recorded | `python interp/run_all.py` |
| I2 small fit | those two, plus Qwen2.5-1.5B, Qwen3-1.7B, SmolLM2-1.7B | 1242 seconds (about 21 minutes) | not recorded | `python interp/run_i2.py` |
| I2b scaled fit | Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen2.5-1.5B-Instruct, SmolLM2-1.7B | 2341 seconds (about 39 minutes) | not recorded | `python interp/run_i2b.py` |
| I3 sink baseline | same four as I2b | 272 seconds | not recorded | `python interp/run_i3.py` |
| I4 / I4c imprint | Qwen2.5-1.5B and SmolLM2-1.7B, plus CounterFact | the JSON `timing.wall_sec` is 688 seconds and is the last writer of that field; the producer log recorded about 2065 seconds for the main patch-and-eval | Qwen recipient at or below 6.6 GB; SmolLM2 fp32 diagnostic 8.5 GB | `sh scripts/get_counterfact.sh` then `python interp/run_i4.py` |
| I4d controls | Qwen2.5-1.5B recipient, SmolLM2 donor, same CounterFact file | included in the I4 JSON timing above | 5.8 GB, and 5.7 GB on the wrong-subject rescore | `python interp/run_i4d.py` |

I3 reads `results/i2b/results.json` and the I2b activation cache under `results/i2b/cache/` (gitignored, rebuilt by I2b). I4d reads `results/i4/results.json` and the I4 activation cache under `results/i4/cache/` (also gitignored).

I1 writes `data/probes.jsonl`, `data/split.json`, and `results/i1/`. The v2 probe build does not load weights:

```text
python interp/build_probes_v2.py
```

That rewrites `data/probes_v2.jsonl` and `data/split_v2.json`. The shipped files are the ones the results were scored on.

Smoke runs (one direction, tiny caps) write a temporary directory and do not touch `results/`:

```text
python interp/run_i2b.py --smoke
python interp/run_i3.py --smoke
python interp/run_i4.py --smoke
```

Tests that do not need weights:

```text
python interp/test_procrustes.py
python interp/test_i2b_protocol.py
python interp/test_i4.py
```

`python interp/test_hooks.py` and `python interp/test_i3.py` use a cached tokenizer or the 0.5B weights when those files are already in the Hugging Face cache, and skip those checks when they are not. `pytest interp` collects the same tests.

## I6, relation swap

Same laptop as the earlier steps (Apple M4, 16 GB, MPS fp16). The runner caps the MPS memory fraction at half of 16 GiB. Wall time was not written into `results/i6/results.json`. Part B also needs the I4 activation cache, which is gitignored and rebuilt by `python interp/run_i4.py`.

`python interp/run_i6.py` with no arguments runs a CPU self-test and does not load weights. A full rerun is phased:

```text
python interp/run_i6.py --phase extract --model q15
python interp/run_i6.py --phase extract --model smol
python interp/run_i6.py --phase pairs
python interp/run_i6.py --phase eval --direction within_q15
python interp/run_i6.py --phase eval --direction within_smol
python interp/run_i6.py --phase eval --direction q15_to_smol
python interp/run_i6.py --phase eval --direction smol_to_q15
python interp/run_i6.py --phase part-b
python interp/run_i6.py --phase report
```

The report phase writes `results/i6/results.json` and `results/i6/summary.md`. Activation caches under `results/i6/cache/` are gitignored.

## I7, 7B on Kaggle

The notebook code is `kaggle/i7/stage0.py`, `kaggle/i7/stage1/stage1.py`, and `kaggle/i7/i7c/i7c.py`. Each one ran as a private Kaggle notebook (code in `kaggle/i7/`), on 2× Tesla T4, with internet on so the pinned weights could download. Mistral-7B-v0.3 is not a gated model. Do not put a token, a username, or a key in the notebook. CounterFact is the same file as `scripts/get_counterfact.sh`, checked against the same sha256.

A device-hour is `2 × wall_seconds / 3600`. The saved tally in `results/i7/results.json` is:

| Piece | Wall seconds | Device-hours |
| --- | ---: | ---: |
| Stage 0, attempt 1 | 885.39 | 0.492 |
| Stage 0, attempt 2 | 1058.54 | 0.588 |
| Stage 1, attempt 1 | 601.35 | 0.334 |
| Stage 1, version 2 | 13931.5 | 7.740 |
| I7c manifest and wrong-subject rerun | 1564.82 | 0.869 |
| Producer total | 18041.6 | 10.023 |

The independent first-batch rerun is `qc/i7_kernel/bundle/qc_rerun_bundled.py`. Its saved output, `results/qc/i7-kaggle-qc-rerun.json`, records 1178.76 seconds. At two T4s that is 0.655 device-hours. Producer time plus that rerun is about 10.7 device-hours, inside a budget of 20. The article quotes that combined figure.
