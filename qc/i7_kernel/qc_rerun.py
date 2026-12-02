#!/usr/bin/env python3
"""Independent Mistral -> Qwen I7 Stage-2 rerun kernel.

Inputs are the frozen fact records in ids.json. Hidden states are captured at
the final subtoken overlapping each subject, over the 20%-80% layer band.
This implementation deliberately imports no experiment-producer code.
"""
import argparse
import gc
import json
import os
import resource
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import AutoConfig
from imprint_stage2 import WhitenedProcrustesMap, paired_layers

HERE = Path(__file__).resolve().parent
IDS_PATH = HERE / "ids.json"
OUT = Path("/kaggle/working/qc_rerun.json")
LOCAL_OUT = HERE / "qc_rerun_dry_run.json"
_DEFAULT_ACTS = "/kaggle/working/qc_source_acts.pt" if Path("/kaggle/working").is_dir() else "/tmp/qc_source_acts.pt"
ACTS_CACHE = Path(os.environ.get("I7_ACTS_CACHE", _DEFAULT_ACTS))
LAMBDA = 0.5
BETA = 0.8
ALPHA = 0.5
GAMMA_FRAC = 0.02
LOCAL_ONLY = os.environ.get("I7_LOCAL_ONLY", "0") == "1"
SOURCE_REVISION = "caa1feb0e54d415e2df31207e5f4e273e33509b1"
RECIPIENT_REVISION = "d149729398750b98c0af14eb82c78cfe92750796"


def load_model(model_path, dtype, device, revision=None):
    """Load locally as requested; on Kaggle shard fp16 weights across both T4s."""
    kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True,
              "local_files_only": LOCAL_ONLY, "revision": revision}
    if str(device).startswith("cuda"):
        ndev = torch.cuda.device_count()
        if ndev < 1:
            raise RuntimeError("CUDA requested but no CUDA device is available")
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {i: "13GiB" for i in range(ndev)}
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval()
    if not str(device).startswith("cuda"):
        model.to(device)
    return model


def input_device(model):
    return model.get_input_embeddings().weight.device


def release_cuda_check():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i)
            if allocated >= 1024 ** 3:
                raise RuntimeError(f"GPU {i} still has {allocated / 1024**3:.2f} GiB allocated before next model")


def log_stage(name, started):
    cuda = []
    if torch.cuda.is_available():
        cuda = [round(torch.cuda.memory_allocated(i) / 1024**3, 3)
                for i in range(torch.cuda.device_count())]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)
    print(json.dumps({"stage": name, "elapsed_seconds": round(time.time() - started, 2),
                      "peak_rss_gib": round(rss, 3), "cuda_allocated_gib": cuda}), flush=True)


def render_prompt(tokenizer, rec, bare=False):
    """Render CounterFact-style prompt; BARE-D prepends a space to prompt."""
    text = (" " + rec["subject"]) if bare else rec["prompt"]
    # Imprint Stage 2 uses eot_bos: tokenizer's automatically inserted BOS wins;
    # otherwise explicitly prepend BOS (Mistral), while Qwen has no BOS token.
    auto_bos = (len(tokenizer.encode("Hello", add_special_tokens=True)) >
                len(tokenizer.encode("Hello", add_special_tokens=False)))
    prefix = "" if auto_bos else (tokenizer.bos_token or tokenizer.eos_token or "")
    # Catch the Mistral double-BOS regression before extracting any activations.
    ids = tokenizer.encode(prefix + text, add_special_tokens=True)
    sink_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if sink_id is not None and ids.count(sink_id) != 1:
        raise AssertionError(f"expected exactly one sink token, found {ids.count(sink_id)} for {text[:80]!r}")
    return prefix + text, prefix


def subject_position(tokenizer, rec, bare=False):
    text, prefix = render_prompt(tokenizer, rec, bare)
    subject = rec["subject"]
    start = text.find(subject)
    if start < 0:
        raise ValueError(f"subject {subject!r} not found in prompt {text!r}")
    encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
    offsets = encoded["offset_mapping"]
    s0, s1 = start, start + len(subject)
    overlap = [i for i, (a, b) in enumerate(offsets) if b > s0 and a < s1 and b > a]
    if overlap:
        return encoded["input_ids"], overlap[-1]
    # Imprint fallback for tokenizers whose offsets do not overlap a boundary.
    pos = [i for i, (a, b) in enumerate(offsets) if b <= s1]
    return encoded["input_ids"], (pos[-1] if pos else len(encoded["input_ids"]) - 1)


def get_layers(model):
    for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("Could not locate transformer blocks")


@torch.inference_mode()
def extract(model_path, records, device="cpu", dtype=torch.float32, bare=False, layer_ids=None, revision=None):
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=LOCAL_ONLY, revision=revision)
    model = load_model(model_path, dtype, device, revision)
    layers = get_layers(model)
    n = len(layers)
    lo, hi = int(n * .2), max(int(n * .8), int(n * .2) + 1)
    chosen = list(layer_ids) if layer_ids is not None else list(range(lo, hi))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    all_keys, all_resids = [], []
    batch_size = 8
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        rendered = [render_prompt(tok, rec, bare=bare)[0] for rec in batch]
        enc = tok(rendered, padding=True, return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")
        positions = []
        for rec, text, off in zip(batch, rendered, offsets):
            subject_start = text.find(rec["subject"])
            if subject_start < 0:
                raise ValueError(f"subject {rec['subject']!r} not in rendered prompt")
            subject_end = subject_start + len(rec["subject"])
            overlap = [i for i, (a, b) in enumerate(off.tolist())
                       if b > subject_start and a < subject_end and b > a]
            if not overlap:
                raise ValueError(f"no subject token offsets for {rec['subject']!r}")
            positions.append(overlap[-1])
        rows = torch.arange(len(batch))
        pos = torch.tensor(positions, dtype=torch.long)
        captured = {"keys": {}, "resids": {}}
        hooks = []
        for li in chosen:
            def capture_key(_module, inp, index=li):
                captured["keys"][index] = inp[0][rows.to(inp[0].device), pos.to(inp[0].device)].detach().float().cpu()
            def capture_resid(_module, _inp, output, index=li):
                h = output[0] if isinstance(output, tuple) else output
                captured["resids"][index] = h[rows.to(h.device), pos.to(h.device)].detach().float().cpu()
            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(capture_key))
            hooks.append(layers[li].register_forward_hook(capture_resid))
        try:
            dev = input_device(model)
            model(input_ids=enc["input_ids"].to(dev),
                  attention_mask=enc["attention_mask"].to(dev), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        all_keys.extend(torch.stack([captured["keys"][i] for i in chosen], dim=1).unbind(0))
        all_resids.extend(torch.stack([captured["resids"][i] for i in chosen], dim=1).unbind(0))
    del hooks, captured, layers, model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i)
            if allocated >= 1024 ** 3:
                raise RuntimeError(f"GPU {i} still has {allocated / 1024**3:.2f} GiB allocated before next model")
    return {"keys": torch.stack(all_keys), "resids": torch.stack(all_resids)}, chosen


def relative_pairs(n_source, n_recipient):
    """Imprint relative-depth pairing; return original block IDs in each 20-80% band."""
    return paired_layers(n_source, n_recipient, .20, .80)


def get_layers_from_config(model_path, revision=None):
    return AutoConfig.from_pretrained(model_path, local_files_only=LOCAL_ONLY, revision=revision).num_hidden_layers


def imprinted_map(x, y):
    """Use vendored third-party Imprint's own whitened Procrustes map math."""
    return WhitenedProcrustesMap(x, y, rank=None, alpha=ALPHA,
                                 gamma_frac=GAMMA_FRAC)


def sequential_edit(model, layer_ids, records, bg_keys, targets, tok, lam, beta=BETA):
    """Imprint sequential Woodbury update; recompute current keys/resids each layer."""
    blocks = get_layers(model)
    saved = {li: blocks[li].mlp.down_proj.weight.detach().cpu().clone() for li in layer_ids}
    for j, li in enumerate(layer_ids):
        keys, curr = [], []
        active_pos = [0]
        key_hook = blocks[li].mlp.down_proj.register_forward_pre_hook(
            lambda _m, inp: keys.append(inp[0][0, min(active_pos[0], inp[0].shape[1]-1)].detach().float().cpu()))
        res_hook = blocks[li].register_forward_hook(
            lambda _m, _i, out: curr.append((out[0] if isinstance(out, tuple) else out)[0, min(active_pos[0], (out[0] if isinstance(out, tuple) else out).shape[1]-1)].detach().float().cpu()))
        try:
            for rec in records:
                ids, pos = subject_position(tok, rec)
                active_pos[0] = pos
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=input_device(model)), use_cache=False)
        finally:
            key_hook.remove(); res_hook.remove()
        # Use the full prompt batch as in Imprint; per-record forwards above preserve exact last-token semantics.
        ke = torch.stack(keys).T.contiguous()
        hc = torch.stack(curr).T.contiguous()
        residual = (beta * (targets[j].float().cpu().T - hc)).contiguous()
        kb = bg_keys[j].float().cpu().T.contiguous()
        n_bg = kb.shape[1]
        bmat = kb / (n_bg ** .5)
        energy = float(bmat.square().sum() / bmat.shape[0]) + 1e-6
        mu = max(1e-4, float(lam) * energy * 0.05)
        a = torch.cat((ke, float(lam) ** .5 * bmat), dim=1)
        gram = a.T @ a; gram.diagonal().add_(mu)
        solved = torch.linalg.solve(gram, a.T @ ke)
        z = (ke - a @ solved) / mu
        delta = residual @ z.T
        blocks[li].mlp.down_proj.weight.data.add_(delta.to(
            device=blocks[li].mlp.down_proj.weight.device,
            dtype=blocks[li].mlp.down_proj.weight.dtype))
    return saved


def resolve_records(data, name):
    if name == "test":
        return data["facts"]["test_batches"][0]
    return data["facts"][name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--source", default="mistralai/Mistral-7B-v0.3")
    ap.add_argument("--recipient", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--source-revision", default=SOURCE_REVISION)
    ap.add_argument("--recipient-revision", default=RECIPIENT_REVISION)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", default=None)
    ap.add_argument("--ids-file", default=str(IDS_PATH))
    ap.add_argument("--lambda", dest="lam", type=float, default=LAMBDA)
    ap.add_argument("--keep-acts", action="store_true")
    args = ap.parse_args()
    if args.source_revision == "none":
        args.source_revision = None
    if args.recipient_revision == "none":
        args.recipient_revision = None
    started = time.time()
    log_stage("start", started)
    data = json.loads(Path(args.ids_file).read_text())
    acts_cache = ACTS_CACHE
    sets = {k: resolve_records(data, k) for k in ("fit", "bg", "test", "preserve")}
    if args.dry_run:
        acts_cache = HERE / "qc_source_acts_dry_run.pt"
        for k, count in (("fit", 20), ("bg", 10), ("test", 5), ("preserve", 5)):
            sets[k] = sets[k][:count]
        args.source = os.environ.get("I7_DRY_SOURCE", "Qwen/Qwen2.5-0.5B")
        args.recipient = os.environ.get("I7_DRY_RECIPIENT", "Qwen/Qwen2.5-0.5B-Instruct")
        args.device = "cpu"
    model_dtype = torch.float16 if str(args.device).startswith("cuda") else torch.float32
    layer_pairs = relative_pairs(get_layers_from_config(args.source, args.source_revision),
                                 get_layers_from_config(args.recipient, args.recipient_revision))
    src_band = [a for a, _ in layer_pairs]
    rec_band = [b for _, b in layer_pairs]
    # Only one model is resident at a time; CPU fp32 tensors are persisted between stages.
    source_fit, src_layers = extract(args.source, sets["fit"], args.device, dtype=model_dtype, layer_ids=src_band, revision=args.source_revision)
    source_fit_bare, _ = extract(args.source, sets["fit"], args.device, dtype=model_dtype, bare=True, layer_ids=src_band, revision=args.source_revision)
    source_test, _ = extract(args.source, sets["test"], args.device, dtype=model_dtype, layer_ids=src_band, revision=args.source_revision)
    source_bare, _ = extract(args.source, sets["test"], args.device, dtype=model_dtype, bare=True, layer_ids=src_band, revision=args.source_revision)
    acts_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"fit": source_fit, "fit_bare": source_fit_bare,
                "test": source_test, "bare": source_bare}, acts_cache)
    log_stage("source_extraction_complete", started)
    del source_fit, source_fit_bare, source_test, source_bare
    gc.collect()
    recip_fit, rec_layers = extract(args.recipient, sets["fit"], args.device, dtype=model_dtype, layer_ids=rec_band, revision=args.recipient_revision)
    recip_fit_bare, _ = extract(args.recipient, sets["fit"], args.device, dtype=model_dtype, bare=True, layer_ids=rec_band, revision=args.recipient_revision)
    recip_bg, _ = extract(args.recipient, sets["bg"], args.device, dtype=model_dtype, layer_ids=rec_band, revision=args.recipient_revision)
    recip_test, _ = extract(args.recipient, sets["test"], args.device, dtype=model_dtype, layer_ids=rec_band, revision=args.recipient_revision)
    recip_bare, _ = extract(args.recipient, sets["test"], args.device, dtype=model_dtype, bare=True, layer_ids=rec_band, revision=args.recipient_revision)
    recip_preserve, _ = extract(args.recipient, sets["preserve"], args.device, dtype=model_dtype, layer_ids=rec_band, revision=args.recipient_revision)
    log_stage("recipient_extraction_complete", started)
    source_acts = torch.load(acts_cache, map_location="cpu", weights_only=True)
    # Pair independently selected 20%-80% bands by relative depth. Do not
    # truncate unequal bands and pair their first elements by array index.
    src_index = {layer: j for j, layer in enumerate(src_layers)}
    rec_index = {layer: j for j, layer in enumerate(rec_layers)}
    si = [src_index[x] for x in src_band]
    ri = [rec_index[x] for x in rec_band]
    count = len(layer_pairs)
    source_acts = {k: {q: v[q][:, si] for q in ("keys", "resids")}
                   for k, v in source_acts.items()}
    recip_fit, recip_bg, recip_test, recip_bare, recip_preserve = [
        {q: x[q][:, ri] for q in ("keys", "resids")}
        for x in (recip_fit, recip_bg, recip_test, recip_bare, recip_preserve)]
    recip_fit_bare = {q: x[:, ri] for q, x in recip_fit_bare.items()}
    source_acts["fit_bare"] = {q: x[:, si] for q, x in source_acts["fit_bare"].items()}
    maps = [imprinted_map(source_acts["fit"]["resids"][:, j], recip_fit["resids"][:, j])
            for j in range(count)]
    log_stage("maps_fit_complete", started)
    bare_maps = [imprinted_map(source_acts["fit_bare"]["resids"][:, j], recip_fit_bare["resids"][:, j])
                 for j in range(count)]
    pred_src = torch.stack([maps[j].map_full(source_acts["test"]["resids"][:, j])
                            for j in range(count)], dim=1)
    pred_bare = torch.stack([bare_maps[j].map_full(source_acts["bare"]["resids"][:, j])
                             for j in range(count)], dim=1)
    targets = {"FULL": pred_src, "BARE-D": pred_bare}
    gap = pred_src - recip_test["resids"]
    rand_layers = []
    for j, recipient_layer in enumerate(rec_band):
        rng = torch.Generator(device="cpu").manual_seed(3408 + recipient_layer)
        direction = torch.randn(gap[:, j].shape, generator=rng, dtype=torch.float32)
        norm = direction.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        rand_layers.append(recip_test["resids"][:, j] + direction / norm * gap[:, j].norm(dim=-1, keepdim=True))
    targets["RAND-DIR"] = torch.stack(rand_layers, dim=1)
    updated = {}
    for arm, target in targets.items():
        updated[arm] = target
    # Probe LM head behavior after edits with a temporary low-rank residual hook.
    # Scores report top-1 factual-token recovery and preservation on frozen facts.
    tok = AutoTokenizer.from_pretrained(args.recipient, use_fast=True, local_files_only=LOCAL_ONLY,
                                        revision=args.recipient_revision)
    model = load_model(args.recipient, model_dtype, args.device, args.recipient_revision)
    layers = get_layers(model)
    n = len(layers); lo, hi = int(n*.2), max(int(n*.8), int(n*.2)+1)
    layer_ids = rec_band
    def score(records):
        out = {}
        for rec in records:
            text, _ = render_prompt(tok, rec)
            enc = tok(text, return_tensors="pt").to(input_device(model))
            with torch.inference_mode():
                logits = model(**enc, use_cache=False).logits[0, -1].float()
            target = tok.encode(" " + rec["target_true"], add_special_tokens=False)
            wanted = int(target[0]) if target else -1
            out[str(rec["case_id"])] = {"target_token_id": wanted,
                "top1_token_id": int(logits.argmax()), "hit": int(logits.argmax()) == wanted}
        return out
    # Each arm is applied sequentially with Imprint's Woodbury update. Later-layer
    # keys and residuals are recomputed after earlier layers have changed.
    results = {}
    base = {li: layers[li].mlp.down_proj.weight.detach().cpu().clone() for li in layer_ids}
    for arm, target in targets.items():
        current_targets = [target[:, j] for j in range(count)]
        bg_by_layer = [recip_bg["keys"][:, j] for j in range(count)]
        saved = sequential_edit(model, layer_ids, sets["test"], bg_by_layer,
                                current_targets, tok, args.lam)
        results[arm] = {"hits": score(sets["test"]),
                        "preservation": score(sets["preserve"]),
                        "target_norm_mean": float(target.norm(dim=2).mean())}
        for li, weight in base.items():
            layers[li].mlp.down_proj.weight.data.copy_(weight.to(
                device=layers[li].mlp.down_proj.weight.device,
                dtype=layers[li].mlp.down_proj.weight.dtype))
        log_stage(f"arm_{arm}_complete", started)
    comparison = {}
    for arm, producer in data.get("producer_hits", {}).items():
        local = [int(results[arm]["hits"][str(rec["case_id"])]["hit"]) for rec in sets["test"]]
        n = min(len(local), len(producer))
        a, b = local[:n], [int(x) for x in producer[:n]]
        po = sum(x == y for x, y in zip(a, b)) / max(1, n)
        pa = sum(a) / max(1, n); pb = sum(b) / max(1, n)
        pe = pa * pb + (1-pa) * (1-pb)
        comparison[arm] = {"n": n, "local_hits": sum(a), "producer_hits": sum(b),
                           "agreement": po, "cohens_kappa": (po-pe)/(1-pe) if pe < 1 else 1.0}
    payload = {"status": "DRY_RUN_COMPLETE" if args.dry_run else "RERUN_COMPLETE",
        "direction": data["direction"], "lambda": args.lam, "beta": BETA,
        "source_model": args.source, "recipient_model": args.recipient,
        "counts": {k: len(v) for k, v in sets.items()}, "layer_band_count": count,
        "source_layer_band": src_band, "recipient_layer_band": rec_band,
        "elapsed_seconds": round(time.time()-started, 2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3), 3),
        "runtime_estimate_2xt4_hours": 2.2,
        "notes": "Model activations are extracted one model at a time and cached as CPU fp32 tensors. See kernel comments for eot_bos and subject-offset convention.",
        "arms": results, "producer_comparison": comparison}
    target = Path(args.output) if args.output else (LOCAL_OUT if args.dry_run else OUT)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n")
    if not args.keep_acts:
        acts_cache.unlink(missing_ok=True)
    print(json.dumps({k: payload[k] for k in ("status", "counts", "layer_band_count", "elapsed_seconds", "runtime_estimate_2xt4_hours")}))


if __name__ == "__main__":
    main()
