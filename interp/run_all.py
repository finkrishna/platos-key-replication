"""Reproduce the I1 inspection artifacts.

    python interp/run_all.py

Writes data/probes.jsonl, data/split.json, results/i1/results.json,
results/i1/summary.md, and the logit-lens and causal-trace plots.
Loads pinned Hugging Face revisions through the standard HF cache and
downloads a revision only when it is not already cached.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

getattr(os, "environ").setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from attribution import evaluate as evaluate_attribution
from causal_trace import NonFinite, evaluate as evaluate_trace
from hooks import roundtrip_logits
from logit_lens import evaluate as evaluate_lens
from plotting import plot_logit_lens, plot_trace
from probes import CURRENCIES, annotate, build_records, currency_prompt, select_currency_names, write_jsonl, write_split
from subject_swap import evaluate as evaluate_swap
from test_hooks import test_stats

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    {
        "name": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "slug": "qwen2.5-0.5b",
    },
    {
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "slug": "qwen2.5-1.5b-instruct",
    },
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return value
    return value


def package_versions() -> dict[str, str]:
    import importlib.metadata as metadata

    names = ["torch", "transformers", "captum", "matplotlib", "numpy"]
    return {name: metadata.version(name) for name in names}


def load_tokenizer(spec: dict, local_files_only: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(
        spec["name"],
        revision=spec["revision"],
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(spec: dict, dtype: torch.dtype, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        spec["name"],
        revision=spec["revision"],
        local_files_only=False,
        dtype=dtype,
    )
    model.to(device)
    model.eval()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _finite_forward(model, tokenizer, device: str) -> bool:
    ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    return bool(torch.isfinite(logits).all())


def choose_runtime(spec: dict, tokenizer):
    """Prefer fp16 on MPS. Fall back if the hook test fails or logits are nonfinite."""
    candidates = []
    if torch.backends.mps.is_available():
        candidates.append((torch.float16, "mps"))
        candidates.append((torch.float32, "mps"))
    candidates.append((torch.float32, "cpu"))
    notes = []
    for dtype, device in candidates:
        model = load_model(spec, dtype, device)
        finite = _finite_forward(model, tokenizer, device)
        ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(device)
        metrics = roundtrip_logits(model, ids)
        passed = (
            finite
            and metrics["max_abs_logit_diff"] <= 1e-3
            and metrics["zero_last_token_max_abs_logit_diff"] >= 1e-2
        )
        notes.append({"dtype": str(dtype).replace("torch.", ""), "device": device, "finite": finite, **metrics, "passed": passed})
        if passed:
            return model, dtype, device, metrics, notes
        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    raise RuntimeError(f"no runtime passed the hook round-trip for {spec['name']}: {notes}")


def greedy_ids_for_prompts(spec: dict, tokenizer, prompts: list[str]) -> list[int]:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    model = load_model(spec, dtype, device)
    predicted = []
    batch_size = 16
    try:
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            encoded = tokenizer(chunk, return_tensors="pt", padding=True)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = model(**encoded).logits
            if not torch.isfinite(logits).all():
                raise NonFinite("nonfinite logits while choosing currency names")
            last = encoded["attention_mask"].sum(dim=1) - 1
            predicted.extend(logits[torch.arange(len(chunk), device=device), last].argmax(dim=-1).tolist())
    finally:
        _release(model)
    return [int(token_id) for token_id in predicted]


def prepare_items(tokenizer, records: list[dict]) -> list[dict]:
    items = []
    for record in records:
        encoded = tokenizer(record["template"], add_special_tokens=True)
        ids = list(encoded["input_ids"])
        items.append(
            {
                "id": record["id"],
                "relation": record["relation"],
                "subject": record["subject"],
                "answer": record["answer"],
                "template": record["template"],
                "input_ids": ids,
                "subject_positions": list(record["subject_positions"]),
                "answer_id": int(record["answer_first_token_id"]),
            }
        )
    return items


def filter_correct(model, items: list[dict], batch_size: int) -> list[dict]:
    device = next(model.parameters()).device
    kept = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        width = max(len(item["input_ids"]) for item in chunk)
        ids = torch.zeros(len(chunk), width, dtype=torch.long, device=device)
        mask = torch.zeros(len(chunk), width, dtype=torch.long, device=device)
        for row, item in enumerate(chunk):
            ids[row, : len(item["input_ids"])] = torch.tensor(item["input_ids"], dtype=torch.long, device=device)
            mask[row, : len(item["input_ids"])] = 1
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        if not torch.isfinite(logits).all():
            raise NonFinite("nonfinite logits while filtering probes")
        last = mask.sum(dim=1) - 1
        pred = logits[torch.arange(len(chunk), device=device), last].argmax(dim=-1).tolist()
        for row, item in enumerate(chunk):
            if int(pred[row]) == int(item["answer_id"]):
                kept.append(item)
    return kept


def _counts(items: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(item["relation"] for item in items).items()))


def _release(model) -> None:
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_model(spec: dict, tokenizer, records: list[dict], args) -> dict:
    started = time.perf_counter()
    model, dtype, device, hook_metrics, runtime_notes = choose_runtime(spec, tokenizer)
    items = prepare_items(tokenizer, records)
    try:
        retained = filter_correct(model, items, args.batch_size)
    except NonFinite:
        if device != "cpu":
            _release(model)
            model = load_model(spec, torch.float32, "cpu")
            dtype, device = torch.float32, "cpu"
            ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(device)
            hook_metrics = roundtrip_logits(model, ids)
            runtime_notes.append({"fallback": "cpu-fp32 after nonfinite filter", **hook_metrics})
            retained = filter_correct(model, items, args.batch_size)
        else:
            raise
    retained = sorted(retained, key=lambda item: item["id"])
    if args.limit:
        retained = retained[: args.limit]
    payload = {
        "name": spec["name"],
        "revision": spec["revision"],
        "slug": spec["slug"],
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "runtime_attempts": runtime_notes,
        "hook_roundtrip": hook_metrics,
        "n_probe_items": len(items),
        "n_retained": len(retained),
        "retained_by_relation": _counts(retained),
        "retained_ids": [item["id"] for item in retained],
    }
    print(
        f"{spec['slug']} retained {len(retained)} / {len(items)} on {device} {payload['dtype']}",
        flush=True,
    )
    if args.stage == "filter":
        payload["runtime_sec"] = time.perf_counter() - started
        _release(model)
        return payload

    def _work():
        lens = evaluate_lens(model, retained, args.batch_size)
        print(f"  lens done {spec['slug']}", flush=True)
        trace = evaluate_trace(model, retained, args.batch_size, args.seed, variants=not args.skip_variants)
        print(f"  trace done {spec['slug']}", flush=True)
        swap = evaluate_swap(model, retained, args.batch_size, args.max_pairs, args.seed)
        print(f"  swap done {spec['slug']}", flush=True)
        ig_dtype = next(model.parameters()).dtype
        if ig_dtype != torch.float32:
            # fp16 integrated gradients were nonfinite on this machine.
            model.float()
        try:
            attribution = evaluate_attribution(
                model,
                retained,
                trace["token_importance_max_over_layers"],
                n_steps=args.ig_steps,
            )
        except (FloatingPointError, RuntimeError) as exc:
            print(f"  IG retry on CPU fp32 after {type(exc).__name__}: {exc}", flush=True)
            model.to(device="cpu", dtype=torch.float32)
            attribution = evaluate_attribution(
                model,
                retained,
                trace["token_importance_max_over_layers"],
                n_steps=args.ig_steps,
                internal_batch_size=1,
            )
            attribution["device"] = "cpu"
            attribution["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        attribution["dtype"] = "float32"
        if ig_dtype != torch.float32 and attribution.get("device") != "cpu":
            attribution["dtype_note"] = "Computed in fp32. The rest of the run used the model dtype above."
        return lens, trace, swap, attribution

    try:
        lens, trace, swap, attribution = _work()
    except NonFinite:
        if device == "cpu":
            raise
        print(f"  nonfinite on {device}; restarting {spec['slug']} on CPU fp32", flush=True)
        _release(model)
        model = load_model(spec, torch.float32, "cpu")
        device = "cpu"
        dtype = torch.float32
        ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to("cpu")
        hook_metrics = roundtrip_logits(model, ids)
        payload["device"] = "cpu"
        payload["dtype"] = "float32"
        payload["hook_roundtrip"] = hook_metrics
        payload["cpu_fallback"] = "nonfinite activations during analysis"
        retained = filter_correct(model, prepare_items(tokenizer, records), args.batch_size)
        retained = sorted(retained, key=lambda item: item["id"])
        if args.limit:
            retained = retained[: args.limit]
        payload["n_retained"] = len(retained)
        payload["retained_by_relation"] = _counts(retained)
        payload["retained_ids"] = [item["id"] for item in retained]
        lens, trace, swap, attribution = _work()

    payload["logit_lens"] = lens
    payload["causal_trace"] = trace
    payload["subject_swap"] = swap
    payload["attribution"] = attribution
    payload["runtime_sec"] = time.perf_counter() - started
    _release(model)
    return payload


def render_summary(results: dict) -> str:
    lines = [
        "# I1 inspection summary",
        "",
        "Numbers in this file are copied from `results.json` by `interp/run_all.py`.",
        "",
        f"Seed: {results['seed']}",
        f"Device notes are per model. Python {results['python']}.",
        "",
    ]
    for name, block in results["models"].items():
        lines.append(f"## {name}")
        lines.append("")
        lines.append(
            f"Revision `{block['revision']}` on {block['device']} {block['dtype']}. "
            f"Retained {block['n_retained']} of {block['n_probe_items']}."
        )
        lines.append("")
        lines.append("Retained by relation:")
        lines.append("")
        for relation, count in block["retained_by_relation"].items():
            lines.append(f"- {relation}: {count}")
        lines.append("")
        hook = block["hook_roundtrip"]
        lines.append(
            f"Hook round-trip max abs logit diff: {hook['max_abs_logit_diff']}. "
            f"Zero-last-token max abs diff: {hook['zero_last_token_max_abs_logit_diff']}."
        )
        if "logit_lens" not in block:
            lines.append("")
            continue
        lens = block["logit_lens"]
        lines.append(
            f"Logit lens last-layer vs model probability max abs diff: "
            f"{lens['max_abs_last_layer_prob_minus_model_prob']}."
        )
        lines.append("")
        lines.append("| layer | depth | median rank | median P |")
        lines.append("| --- | --- | --- | --- |")
        n_layers = lens["n_layers"]
        for layer, rank, prob in zip(lens["layer_index"], lens["median_rank"], lens["median_probability"]):
            lines.append(f"| {layer} | {(layer + 1) / n_layers:.4f} | {rank:.4f} | {prob:.6f} |")
        lines.append("")
        trace = block["causal_trace"]
        lines.append(
            f"Embedding std {trace['embedding_std_population']:.6g}, sigma {trace['noise_sigma']:.6g}. "
            f"Mean clean P {trace['clean_probability_mean']:.6f}, mean corrupt P {trace['corrupt_probability_mean']:.6f}."
        )
        lines.append("")
        swap = block["subject_swap"]
        lines.append(
            f"Subject-swap pairs {swap['n_pairs']} "
            f"(same-answer ordered pairs excluded: {swap['n_same_answer_ordered_pairs_excluded']}). "
            f"Peak layer {swap['peak_layer_index']} at depth {swap['peak_depth_fraction']}. "
            f"Peak main rate {swap['peak_main_rate']}. Margins {json.dumps(swap['peak_margins'])}. "
            f"Beats each control by 0.20: {swap['beats_each_control_by_0.20']}."
        )
        lines.append("")
        lines.append("| layer | depth | main | cross | random | non-subject |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for row in swap["by_layer"]:
            lines.append(
                f"| {row['layer_index']} | {row['depth_fraction']:.4f} | {row['main']:.4f} | "
                f"{row['control_cross_relation']:.4f} | {row['control_random_same_norm']:.4f} | "
                f"{row['control_non_subject_position']:.4f} |"
            )
        lines.append("")
        attr = block["attribution"]
        lines.append(
            f"IG n={attr['n_items']}, defined Spearman n={attr['n_defined_spearman']}, "
            f"steps={attr['n_steps']}, baseline={attr['baseline']}. "
            f"Mean Spearman {attr['spearman_mean']}. Median Spearman {attr['spearman_median']}. "
            f"Mean abs convergence delta {attr['convergence_abs_delta_mean']}. "
            f"Max abs convergence delta {attr['convergence_abs_delta_max']}. "
            f"IG last-subject strict-first rate {attr['ig_subject_last_strict_first_rate']}. "
            f"Trace last-subject strict-first rate {attr['trace_subject_last_strict_first_rate']}."
        )
        lines.append("")
        lines.append(attr["agreement"])
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=100)
    parser.add_argument("--ig-steps", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Debug cap on retained items per model. 0 means all.")
    parser.add_argument("--stage", choices=["all", "filter"], default="all")
    parser.add_argument("--skip-variants", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "i1")
    args = parser.parse_args()
    if args.ig_steps < 32:
        raise SystemExit("--ig-steps must be at least 32")

    set_seed(args.seed)
    test_stats()
    tokenizers = [load_tokenizer(spec) for spec in MODELS]
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
        raise SystemExit("the two Qwen tokenizers differ; refuse to share one probe tokenization")
    currency_subjects = [subject for subject, _options in CURRENCIES]
    currency_prompts = [currency_prompt(subject) for subject in currency_subjects]
    predicted_ids = {}
    for spec, tokenizer in zip(MODELS, tokenizers):
        token_ids = greedy_ids_for_prompts(spec, tokenizer, currency_prompts)
        predicted_ids[spec["name"]] = {
            subject: token_id for subject, token_id in zip(currency_subjects, token_ids)
        }
    currency_names = select_currency_names(tokenizers[0], predicted_ids)
    records = build_records(currency_names)
    kept, dropped = annotate(tokenizers[0], records)
    if dropped:
        print(f"dropped {len(dropped)} probes at tokenization", flush=True)
        for row in dropped:
            print(f"  {row['id']} {row['drop_reason']} n={row['n_subject_tokens']}", flush=True)
    counts = Counter(row["relation"] for row in kept)
    for relation, count in sorted(counts.items()):
        if not 25 <= count <= 40:
            raise SystemExit(f"{relation} has {count} items after tokenization; expected 25-40")
    write_jsonl(args.data_dir / "probes.jsonl", kept)
    split = write_split(args.data_dir / "split.json", kept, seed=args.seed)
    print(f"wrote {len(kept)} probes; fit {len(split['fit_subjects'])} / test {len(split['test_subjects'])} subjects", flush=True)

    results = {
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_pairs_per_relation": args.max_pairs,
        "ig_steps": args.ig_steps,
        "limit": args.limit,
        "skip_variants": args.skip_variants,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "prompt_protocol": (
            "Plain completion prompts, no chat template, for both the base and instruct models. "
            "Greedy next-token id must equal the first token of the answer completion."
        ),
        "dropped_tokenization": [
            {"id": row["id"], "reason": row["drop_reason"], "n_subject_tokens": row["n_subject_tokens"]}
            for row in dropped
        ],
        "currency_name_rule": (
            "For each country, one name is chosen from a fixed list of standard English "
            "currency names. The name whose first token matches the most models is kept. "
            "Ties prefer the shorter name, then the greater Unicode string."
        ),
        "currency_names": currency_names,
        "n_probes": len(kept),
        "probes_by_relation": dict(sorted(counts.items())),
        "split_fit_subjects": len(split["fit_subjects"]),
        "split_test_subjects": len(split["test_subjects"]),
        "models": {},
    }
    for spec, tokenizer in zip(MODELS, tokenizers):
        print(f"running {spec['name']}", flush=True)
        results["models"][spec["name"]] = run_model(spec, tokenizer, kept, args)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        for spec in MODELS:
            block = results["models"][spec["name"]]
            plot_logit_lens(
                args.out_dir / f"logit_lens_{spec['slug']}.png",
                block["logit_lens"],
                f"Logit lens {spec['name']}",
            )
            plot_trace(
                args.out_dir / f"trace_{spec['slug']}.png",
                block["causal_trace"],
                f"Causal trace {spec['name']}",
            )
    results_path = args.out_dir / "results.json"
    results_path.write_text(json.dumps(json_safe(results), indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "summary.md").write_text(render_summary(results), encoding="utf-8")
    print(f"wrote {results_path}", flush=True)


if __name__ == "__main__":
    main()
