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
