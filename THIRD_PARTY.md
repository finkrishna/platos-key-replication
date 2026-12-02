# Third-party material

Our code in `interp/` is under the MIT license in `LICENSE`. The pieces below are not.

## Plato's Imprint

`vendor_imprint/` is Stage 2 of [Plato's Imprint](https://github.com/divergentlabsxyz/platos-imprint), commit `26f53a1`, MIT License, copyright (c) 2026 Nick Vernij. Their license is `vendor_imprint/LICENSE`. `vendor_imprint/SOURCE.txt` lists the changes we made (device and dtype). The blog post is [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint).

## CounterFact

The I4 edit uses the CounterFact prompts released with ROME (Meng et al., "Locating and Editing Factual Associations in GPT", NeurIPS 2022):

https://rome.baulab.info/data/dsets/counterfact.json

This repository does not redistribute that file. `scripts/get_counterfact.sh` downloads it and checks sha256 `d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f`. The download is gitignored.

## Models

Weights are not in this repository. Runners load these Hugging Face ids at the pinned revisions, through the standard Hugging Face cache:

| Id | Revision | License on the model card |
| --- | --- | --- |
| `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | Apache-2.0 |
| `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` | Apache-2.0 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | Apache-2.0 |
| `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache-2.0 |
| `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | Apache-2.0 |
| `mistralai/Mistral-7B-v0.3` | `caa1feb0e54d415e2df31207e5f4e273e33509b1` | Apache-2.0 |
| `Qwen/Qwen2.5-7B` | `d149729398750b98c0af14eb82c78cfe92750796` | Apache-2.0 |

Qwen3 is only in the earlier I2 runner. Findings 1–4 use the Qwen2.5 and SmolLM2 revisions above. Finding 5 uses Mistral-7B-v0.3 and Qwen2.5-7B. The Mistral model card lists Apache-2.0, and the notebook downloads that revision with no token.
