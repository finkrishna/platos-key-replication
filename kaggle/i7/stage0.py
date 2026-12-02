"""I7 Stage 0 kernel. Stage 2 math is vendored from platos-imprint commit 26f53a1
(scripts/run_h60.py). Copyright (c) 2026 Nick Vernij. MIT.

Kaggle adaptations, and only these, on top of the OWE vendor port:
- fp16 weights on CUDA (T4 has no native bf16)
- device_map='auto' so a 7B model can span 2xT4
- index tensors are moved onto the activation's device before gather
- Woodbury G solve stays fp32 on CPU. The fp32 weight add also runs on CPU,
  then the fp16 result is copied back. A resident fp16 7B fills one T4, and a
  second fp32 copy of down_proj is about 260 MiB, which attempt 1 could not allocate.
"""

from __future__ import annotations

import gc
import json
import os
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def at(tensor, rows, cols):
    """Gather rows/cols after moving the index onto the activation device."""
    return tensor[rows.to(device=tensor.device), cols.to(device=tensor.device)]


def head_logits(lm_head, hidden_rows):
    dev = next(lm_head.parameters()).device
    weight_dtype = next(lm_head.parameters()).dtype
    return lm_head(hidden_rows.to(device=dev, dtype=weight_dtype)).float()

BATCH = 8
SEED = 20261130


@dataclass(frozen=True)
class Prompt:
    before: str
    subject: str
    after: str
    answer: str
    rel: str
    case_id: int
    paraphrases: tuple = ()
    neighbors: tuple = ()

    @property
    def text(self):
        return self.before + self.subject + self.after


class LM:
    def __init__(
        self,
        path,
        name,
        sink_mode="eot_bos",
        device="mps",
        dtype=torch.float16,
        revision=None,
        local_files_only=True,
        batch_size=BATCH,
    ):
        self.name = name
        self.path = path
        self.revision = revision
        self.dtype = dtype
        self.batch_size = int(batch_size)
        kw = {"local_files_only": local_files_only}
        if revision:
            kw["revision"] = revision
        self.tok = AutoTokenizer.from_pretrained(path, **kw)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        self.has_auto_bos = len(self.tok.encode("Hello", add_special_tokens=True)) > len(
            self.tok.encode("Hello", add_special_tokens=False)
        )
        self.set_sink_mode(sink_mode)
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        max_memory = None
        if n_gpu:
            max_memory = {
                i: f"{max(1, int(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)) - 1)}GiB"
                for i in range(n_gpu)
            }
        model_kw = dict(kw)
        model_kw["low_cpu_mem_usage"] = True
        if n_gpu:
            model_kw["device_map"] = "auto"
            model_kw["max_memory"] = max_memory
        load_errors = []
        self.model = None
        for attn in ("sdpa", None):
            for dtype_key in ("dtype", "torch_dtype"):
                attempt = dict(model_kw)
                attempt[dtype_key] = dtype
                if attn:
                    attempt["attn_implementation"] = attn
                try:
                    self.model = AutoModelForCausalLM.from_pretrained(path, **attempt)
                    break
                except Exception as exc:
                    load_errors.append(f"{attn}/{dtype_key}: {type(exc).__name__}: {exc}")
            if self.model is not None:
                break
        if self.model is None:
            raise RuntimeError("model load failed: " + " | ".join(load_errors[-4:]))
        self.model.eval()
        if n_gpu == 0:
            self.model.to(torch.device(device))
        self.model.config.use_cache = False
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.blocks = self.model.model.layers
        self.n_layers = len(self.blocks)
        self.d_model = self.model.config.hidden_size
        print(
            f"[LM] {name} layers={self.n_layers} d={self.d_model} "
            f"input_device={self.device} batch={self.batch_size}",
            flush=True,
        )

    def set_sink_mode(self, sink_mode):
        self.sink_mode = sink_mode
        if self.has_auto_bos or sink_mode == "no_bos":
            self.sink_prefix = ""
        elif sink_mode == "eot_bos":
            self.sink_prefix = self.tok.bos_token or self.tok.eos_token or ""
        elif sink_mode == "nl_bos":
            self.sink_prefix = "\n"
        else:
            raise ValueError(f"Unknown sink_mode={sink_mode}")

    def full_text(self, text):
        return self.sink_prefix + text

    def answer_id_text(self, text, answer):
        txt = self.full_text(text)
        prefix = self.tok.encode(txt, add_special_tokens=True)
        full = self.tok.encode(txt + " " + answer, add_special_tokens=True)
        if len(full) == len(prefix) + 1 and full[:-1] == prefix:
            return full[-1]
        return -1

    def answer_id(self, prompt):
        return self.answer_id_text(prompt.text, prompt.answer)

    def subject_span(self, prompt, off):
        s0 = len(self.sink_prefix) + len(prompt.before)
        s1 = s0 + len(prompt.subject)
        ov = ((off[:, 1] > s0) & (off[:, 0] < s1) & (off[:, 1] > off[:, 0])).nonzero()
        if len(ov) >= 1:
            return int(ov[0]), int(ov[-1])
        hits = ((off[:, 0] < s1) & (off[:, 1] >= s1)).nonzero()
        pos = int(hits[0]) if len(hits) >= 1 else int((off[:, 1] <= s1).nonzero()[-1])
        return pos, pos

    def _to_device(self, enc):
        return {k: v.to(self.device) if hasattr(v, "to") else v for k, v in enc.items()}

    @torch.inference_mode()
    def eval_texts_top1(self, texts, target_ids):
        n = len(texts)
        if n == 0:
            return np.zeros(0, dtype=bool)
        top1 = np.zeros(n, dtype=np.int64)
        step = self.batch_size * 2
        for st in range(0, n, step):
            batch = texts[st : st + step]
            enc = self.tok([self.full_text(t) for t in batch], padding=True, return_tensors="pt")
            enc = self._to_device(enc)
            rows_t = torch.arange(len(batch), device=self.device)
            last_t = enc["attention_mask"].sum(1) - 1
            h = self.model.model(**enc, use_cache=False).last_hidden_state
            logits = head_logits(self.model.lm_head, at(h, rows_t, last_t))
            top1[st : st + len(batch)] = logits.argmax(-1).cpu().numpy()
        return top1 == np.asarray(target_ids, dtype=np.int64)

    @torch.inference_mode()
    def check_recall_only(self, prompts):
        n = len(prompts)
        top1 = np.zeros(n, dtype=np.int64)
        ranks = np.zeros(n, dtype=np.int32)
        ans_ids = np.array([self.answer_id(p) for p in prompts], dtype=np.int64)
        step = self.batch_size * 2
        for st in range(0, n, step):
            batch = prompts[st : st + step]
            enc = self.tok([self.full_text(p.text) for p in batch], padding=True, return_tensors="pt")
            enc = self._to_device(enc)
            rows_t = torch.arange(len(batch), device=self.device)
            last_t = enc["attention_mask"].sum(1) - 1
            h = self.model.model(**enc, use_cache=False).last_hidden_state
            logits = head_logits(self.model.lm_head, at(h, rows_t, last_t))
            top1[st : st + len(batch)] = logits.argmax(-1).cpu().numpy()
            for j in range(len(batch)):
                aid = ans_ids[st + j]
                ranks[st + j] = int((logits[j] > logits[j, aid]).sum().item()) + 1 if aid >= 0 else 999999
            if st == 0 or st + len(batch) >= n or (st // step) % 25 == 0:
                print(f"  [recall {self.name}] {min(st + len(batch), n)}/{n}", flush=True)
        return (top1 == ans_ids), ranks, ans_ids

    @torch.inference_mode()
    def extract_subset(self, prompts, indices):
        sub = [prompts[i] for i in indices]
        n = len(sub)
        ntoks = np.zeros(n, dtype=np.int32)
        H = torch.empty((n, self.n_layers, self.d_model), dtype=self.dtype)
        for st in range(0, n, self.batch_size):
            batch = sub[st : st + self.batch_size]
            enc = self.tok(
                [self.full_text(p.text) for p in batch],
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")
            subj_pos = []
            for j, (p, off) in enumerate(zip(batch, offsets)):
                s_st, s_en = self.subject_span(p, off)
                subj_pos.append(s_en)
                ntoks[st + j] = max(1, s_en - s_st + 1)
            pos_t = torch.tensor(subj_pos, device=self.device, dtype=torch.long)
            rows_t = torch.arange(len(batch), device=self.device)
            enc = self._to_device(enc)
            out = self.model.model(**enc, output_hidden_states=True, use_cache=False)
            for l in range(self.n_layers):
                H[st : st + len(batch), l] = at(out.hidden_states[l + 1], rows_t, pos_t).to(self.dtype).cpu()
        return H, ntoks

    @torch.inference_mode()
    def extract_mlp_keys(self, prompts, layer_indices):
        n = len(prompts)
        d_ff = self.blocks[layer_indices[0]].mlp.down_proj.in_features
        K = {l: torch.empty((n, d_ff), dtype=self.dtype) for l in layer_indices}
        for st in range(0, n, self.batch_size):
            batch = prompts[st : st + self.batch_size]
            bsz = len(batch)
            enc = self.tok(
                [self.full_text(p.text) for p in batch],
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")
            pos_t = torch.tensor(
                [self.subject_span(p, off)[1] for p, off in zip(batch, offsets)],
                device=self.device,
                dtype=torch.long,
            )
            rows_t = torch.arange(bsz, device=self.device)
            enc = self._to_device(enc)
            handles = []

            def make_pre(l_idx):
                def pre(_mod, inp):
                    x = inp[0]
                    K[l_idx][st : st + bsz] = at(x, rows_t, pos_t).to(self.dtype).cpu()

                return pre

            try:
                for l_idx in layer_indices:
                    handles.append(self.blocks[l_idx].mlp.down_proj.register_forward_pre_hook(make_pre(l_idx)))
                self.model.model(**enc, use_cache=False)
            finally:
                for hd in handles:
                    hd.remove()
        return K

    @torch.inference_mode()
    def extract_layer_key_and_resid(self, prompts, l_idx):
        n = len(prompts)
        d_ff = self.blocks[l_idx].mlp.down_proj.in_features
        K = torch.empty((n, d_ff), dtype=torch.float32)
        H = torch.empty((n, self.d_model), dtype=torch.float32)
        for st in range(0, n, self.batch_size):
            batch = prompts[st : st + self.batch_size]
            bsz = len(batch)
            enc = self.tok(
                [self.full_text(p.text) for p in batch],
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")
            pos_t = torch.tensor(
                [self.subject_span(p, off)[1] for p, off in zip(batch, offsets)],
                device=self.device,
                dtype=torch.long,
            )
            rows_t = torch.arange(bsz, device=self.device)
            enc = self._to_device(enc)
            handles = []

            def pre(_mod, inp):
                K[st : st + bsz] = at(inp[0], rows_t, pos_t).float().cpu()

            def post(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                H[st : st + bsz] = at(h, rows_t, pos_t).float().cpu()

            try:
                handles.append(self.blocks[l_idx].mlp.down_proj.register_forward_pre_hook(pre))
                handles.append(self.blocks[l_idx].register_forward_hook(post))
                self.model.model(**enc, use_cache=False)
            finally:
                for hd in handles:
                    hd.remove()
        return K, H

    @torch.inference_mode()
    def eval_patch(self, prompts, target_ans_ids, layer_ops, prefix_mask=False, allow_mask_pos0=False):
        n = len(prompts)
        top1 = np.zeros(n, dtype=np.int64)
        for st in range(0, n, self.batch_size):
            batch = prompts[st : st + self.batch_size]
            bsz = len(batch)
            enc = self.tok(
                [self.full_text(p.text) for p in batch],
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")
            spans = [self.subject_span(p, off) for p, off in zip(batch, offsets)]
            pos_t = torch.tensor([s_en for _, s_en in spans], device=self.device, dtype=torch.long)
            rows_t = torch.arange(bsz, device=self.device)
            enc = self._to_device(enc)
            last_t = enc["attention_mask"].sum(1) - 1
            seq_len = enc["input_ids"].shape[1]
            position_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
            if prefix_mask:
                attn_mask = enc["attention_mask"].clone()
                for j, (s_st, s_en) in enumerate(spans):
                    m_st = s_st if allow_mask_pos0 else max(1, s_st)
                    if s_en > m_st:
                        attn_mask[j, m_st:s_en] = 0
                enc["attention_mask"] = attn_mask

            handles = []

            def make_hook(payload):
                def apply(_mod, _inp, output):
                    is_tup = isinstance(output, tuple)
                    h = (output[0] if is_tup else output).clone()
                    rows = rows_t.to(device=h.device)
                    pos = pos_t.to(device=h.device)
                    h[rows, pos] = payload[st : st + bsz].to(device=h.device, dtype=h.dtype)
                    return (h,) + output[1:] if is_tup else h

                return apply

            try:
                for l_idx, payload in layer_ops.items():
                    handles.append(self.blocks[l_idx].register_forward_hook(make_hook(payload)))
                out = self.model.model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    position_ids=position_ids,
                    use_cache=False,
                ).last_hidden_state
                logits = head_logits(self.model.lm_head, at(out, rows_t, last_t))
                top1[st : st + bsz] = logits.argmax(-1).cpu().numpy()
            finally:
                for hd in handles:
                    hd.remove()
        return top1 == target_ans_ids


class WhitenedProcrustesMap:
    def __init__(self, X, Y, rank=None, alpha=0.0, gamma_frac=0.05, shuffle=False, seed=42, device=None):
        # Fit in fp32 on CPU. MPS/CUDA SVD of 1200×d is unnecessary GPU memory.
        X = X.detach().to(dtype=torch.float32, device="cpu")
        Y = Y.detach().to(dtype=torch.float32, device="cpu")
        self.mu_A = X.mean(0)
        self.mu_B = Y.mean(0)
        Xc = X - self.mu_A
        Yc = Y - self.mu_B
        if shuffle:
            g = torch.Generator(device="cpu").manual_seed(seed)
            Yc = Yc[torch.randperm(len(Yc), generator=g)]

        max_r = min(Xc.shape[0] - 1, Xc.shape[1], Yc.shape[1])
        r = max_r if (rank is None or rank >= max_r) else rank
        _, sA, VtA = torch.linalg.svd(Xc, full_matrices=False)
        _, sB, VtB = torch.linalg.svd(Yc, full_matrices=False)
        VA = VtA[:r].T.contiguous()
        VB = VtB[:r].T.contiguous()
        sA_r = sA[:r]
        sB_r = sB[:r]

        if alpha == 0.0:
            A = Xc @ VA
            B = Yc @ VB
            U, _, Vt = torch.linalg.svd(A.T @ B, full_matrices=False)
            R = U @ Vt
            scale = float((B.norm() / (A.norm() + 1e-8)).item())
            self.M = (scale * (VA @ R)) @ VB.T
            self.whitened_err = float(((B - scale * (A @ R)).norm() / (B.norm() + 1e-8)).item())
        else:
            gA = gamma_frac * (sA_r.pow(2).mean())
            gB = gamma_frac * (sB_r.pow(2).mean())
            wA = (sA_r.pow(2) + gA).pow(-alpha / 2.0)
            wB_inv = (sB_r.pow(2) + gB).pow(-alpha / 2.0)
            wB_fwd = (sB_r.pow(2) + gB).pow(+alpha / 2.0)
            Aw = (Xc @ VA) * wA
            Bw = (Yc @ VB) * wB_inv
            U, _, Vt = torch.linalg.svd(Aw.T @ Bw, full_matrices=False)
            R = U @ Vt
            M_raw = ((VA * wA) @ R) @ (VB * wB_fwd).T
            pred_tr = Xc @ M_raw
            scale = float((Yc.norm() / (pred_tr.norm() + 1e-8)).item())
            self.M = scale * M_raw
            self.whitened_err = float(((Bw - Aw @ R).norm() / (Bw.norm() + 1e-8)).item())

    def map_full(self, H_A):
        H_A = H_A.detach().to(dtype=torch.float32, device="cpu")
        return self.mu_B + (H_A - self.mu_A) @ self.M


def load_cf_prompts(cf_path, tok_list):
    raw = json.loads(Path(cf_path).read_text())
    out = []
    for rec in raw:
        rw = rec["requested_rewrite"]
        subj = rw["subject"]
        ans = rw["target_true"]["str"]
        tmpl = rw["prompt"]
        if "{}" not in tmpl:
            continue
        before, after = tmpl.split("{}", 1)
        p = Prompt(
            before=before,
            subject=subj,
            after=after,
            answer=ans,
            rel=rw["relation_id"],
            case_id=rec["case_id"],
            paraphrases=tuple(rec.get("paraphrase_prompts", [])),
            neighbors=tuple(rec.get("neighborhood_prompts", [])),
        )
        ok = True
        for tok in tok_list:
            prefix = tok.encode(p.text, add_special_tokens=True)
            full = tok.encode(p.text + " " + p.answer, add_special_tokens=True)
            if not (len(full) == len(prefix) + 1 and full[:-1] == prefix):
                ok = False
                break
        if ok:
            out.append(p)
    return out


def paired_layers(L_A, L_B, frac_lo, frac_hi):
    l_lo = max(0, round((L_B - 1) * frac_lo))
    l_hi = min(L_B - 1, round((L_B - 1) * frac_hi))
    res = []
    for lb in range(l_lo, l_hi + 1):
        la = round(lb * (L_A - 1) / (L_B - 1))
        res.append((la, lb))
    return res


def boot_ci(hits, seed=42, n_boot=2000):
    arr = np.asarray(hits, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(arr.mean()), float(lo), float(hi)]


def woodbury_consolidation_apply(
    B,
    transfer_prompts,
    target_H_by_layer,
    K_bg_by_layer,
    edit_layers,
    lam=5.0,
    beta=0.8,
    eye_frac=0.05,
    on_delta=None,
):
    """Sequential closed-form Woodbury/AlphaEdit null-space MLP weight consolidation.

    Math matches commit 26f53a1. The  (m+N_bg)×(m+N_bg)  solve is fp32 on CPU.
    The fp32 add of dW onto the weight also runs on CPU, then the fp16 result is
    copied into the parameter. `on_delta(layer, phase, weight, dW)` is optional
    instrumentation. `phase` is \"pre\" before the add (dW is the fp32 update on
    CPU) and \"post\" after it (dW is None).
    """
    saved_w = {}
    for l in edit_layers:
        w = B.blocks[l].mlp.down_proj.weight
        saved_w[l] = w.detach().cpu().clone()

    for l in edit_layers:
        K_edit, H_curr = B.extract_layer_key_and_resid(transfer_prompts, l)
        H_tgt = target_H_by_layer[l].float().cpu()
        R = (beta * (H_tgt - H_curr)).T.contiguous()
        Ke = K_edit.float().cpu().T.contiguous()
        Kbg = K_bg_by_layer[l].float().cpu().T.contiguous()
        n_bg = Kbg.shape[1]
        B_mat = Kbg / np.sqrt(float(n_bg))
        bg_energy = float((B_mat.pow(2).sum() / B_mat.shape[0]).item()) + 1e-6
        mu = max(1e-4, lam * bg_energy * eye_frac)
        A = torch.cat([Ke, np.sqrt(lam) * B_mat], dim=1)
        G = A.T @ A
        G.diagonal().add_(mu)
        rhs = A.T @ Ke
        X = torch.linalg.solve(G, rhs)
        Z = (Ke - A @ X) / mu
        dW = R @ Z.T
        w_param = B.blocks[l].mlp.down_proj.weight
        # fp32 add on CPU. Same values as a GPU fp32 add; the T4 has no room for it.
        dW_fp32 = dW.detach().to(device="cpu", dtype=torch.float32)
        if on_delta is not None:
            on_delta(l, "pre", w_param, dW_fp32)
        w_cpu = w_param.data.detach().to(device="cpu", dtype=torch.float32)
        updated = w_cpu.add(dW_fp32)
        w_param.data.copy_(updated.to(dtype=w_param.dtype))
        if on_delta is not None:
            on_delta(l, "post", w_param, None)
        del updated, w_cpu, dW_fp32
        del Ke, Kbg, B_mat, A, G, rhs, X, Z, dW, R
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return saved_w


@torch.inference_mode()
def restore_weights(B, saved_w):
    for l, w_cpu in saved_w.items():
        w_param = B.blocks[l].mlp.down_proj.weight
        w_param.data.copy_(w_cpu.to(device=w_param.device, dtype=w_param.dtype))


# --- I7 Stage 0 driver. Their selection and λ=2, Mistral-7B → Qwen2.5-7B only. ---

import random

MISTRAL_REPO = "mistralai/Mistral-7B-v0.3"
MISTRAL_SHA = "caa1feb0e54d415e2df31207e5f4e273e33509b1"
QWEN_REPO = "Qwen/Qwen2.5-7B"
QWEN_SHA = "d149729398750b98c0af14eb82c78cfe92750796"
CF_SHA256 = "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
CF_URLS = (
    "https://rome.baulab.info/data/dsets/counterfact.json",
    "https://huggingface.co/datasets/azhx/counterfact/resolve/main/counterfact.json",
)
WORKING = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/tmp/i7-stage0")
LAM = 2.0
BETA = 0.8
HEADLINE_FULL = 0.39


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def gpu_report() -> dict:
    rows = []
    if not torch.cuda.is_available():
        return {"n_gpu": 0, "total_bytes": 0, "devices": rows}
    total = 0
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        total += int(props.total_memory)
        rows.append({"index": i, "name": props.name, "total_bytes": int(props.total_memory)})
    return {"n_gpu": len(rows), "total_bytes": total, "devices": rows}


def download_counterfact(dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in CF_URLS:
        try:
            print(f"[cf] GET {url}", flush=True)
            urllib.request.urlretrieve(url, dest)
            return
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            if dest.exists():
                dest.unlink()
    raise RuntimeError("counterfact download failed: " + " | ".join(errors))


def file_sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release(lm) -> None:
    if lm is None:
        return
    del lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def their_selection(prompts, ok_A, ok_B, ranks_B):
    """Exact split from run_h60.run_consolidation, seed 20261130, one direction."""
    rng = random.Random(SEED)
    both = np.where(ok_A & ok_B)[0].tolist()
    both_shuf = list(both)
    rng.shuffle(both_shuf)
    preserve_idx = both_shuf[:200]
    train_idx = both_shuf[200:1400]
    bg_idx = train_idx[:600]
    cand_tr = np.where(ok_A & (~ok_B))[0].tolist()
    dark_cand = [i for i in cand_tr if int(ranks_B[i]) <= 10]
    abs_cand = [i for i in cand_tr if int(ranks_B[i]) > 10]
    rng.shuffle(dark_cand)
    rng.shuffle(abs_cand)
    n_abs = min(35, len(abs_cand))
    n_dark = min(100 - n_abs, len(dark_cand))
    transfer_idx = dark_cand[:n_dark] + abs_cand[:n_abs]
    rng.shuffle(transfer_idx)
    return {
        "preserve_idx": preserve_idx,
        "train_idx": train_idx,
        "bg_idx": bg_idx,
        "transfer_idx": transfer_idx,
        "n_both": len(both),
        "n_cand": len(cand_tr),
        "n_dark_cand": len(dark_cand),
        "n_absent_cand": len(abs_cand),
    }


def pack_rate(hits) -> dict:
    arr = np.asarray(hits, dtype=bool)
    stats = boot_ci(arr, seed=SEED, n_boot=2000)
    return {"k": int(arr.sum()), "n": int(arr.size), "rate": stats[0], "ci95": [stats[1], stats[2]], "hits": arr.astype(int).tolist()}


def side_metrics(B, prompts, transfer_idx):
    para_texts, para_tgts = [], []
    for i in transfer_idx:
        prompt = prompts[i]
        for text in prompt.paraphrases:
            if prompt.subject in text:
                aid = B.answer_id_text(text, prompt.answer)
                if aid >= 0:
                    para_texts.append(text)
                    para_tgts.append(aid)
    nb_texts, nb_tgts = [], []
    for i in transfer_idx:
        prompt = prompts[i]
        for text in prompt.neighbors[:3]:
            aid = B.answer_id_text(text, prompt.answer)
            if aid >= 0:
                nb_texts.append(text)
                nb_tgts.append(aid)
    nb_base = B.eval_texts_top1(nb_texts, nb_tgts) if nb_texts else np.zeros(0, dtype=bool)
    kept_t = [t for t, ok in zip(nb_texts, nb_base) if ok][:200]
    kept_a = [a for a, ok in zip(nb_tgts, nb_base) if ok][:200]
    return para_texts, np.array(para_tgts, dtype=np.int64), kept_t, np.array(kept_a, dtype=np.int64)


def eval_edited(B, tr_prompts, tr_tgt, dark_mask, nonprior_mask, pr_prompts, pr_tgt, para_texts, para_tgts, nb_texts, nb_tgts):
    ht = B.eval_texts_top1([p.text for p in tr_prompts], tr_tgt)
    hp = B.eval_texts_top1([p.text for p in pr_prompts], pr_tgt)
    hpa = B.eval_texts_top1(para_texts, para_tgts) if len(para_texts) else np.zeros(0, dtype=bool)
    hnb = B.eval_texts_top1(nb_texts, nb_tgts) if len(nb_texts) else np.zeros(0, dtype=bool)
    return {
        "transfer_all": pack_rate(ht),
        "transfer_dark": pack_rate(ht[dark_mask]) if dark_mask.any() else pack_rate([]),
        "transfer_absent": pack_rate(ht[~dark_mask]) if (~dark_mask).any() else pack_rate([]),
        "transfer_nonprior": pack_rate(ht[nonprior_mask]) if nonprior_mask.any() else pack_rate([]),
        "paraphrase": pack_rate(hpa),
        "neighborhood": pack_rate(hnb),
        "preserve": pack_rate(hp),
    }


def apply_gate(full_block, shuf_block) -> dict:
    full_rate = float(full_block["transfer_all"]["rate"])
    shuf_rate = float(shuf_block["transfer_all"]["rate"])
    preserve = float(full_block["preserve"]["rate"])
    # Their published SHUF preservation is 87%, so the ≥90% bar is the FULL edit.
    checks = {
        "full_within_8pp_of_0.390": abs(full_rate - HEADLINE_FULL) <= 0.08 + 1e-12,
        "shuf_le_0.15": shuf_rate <= 0.15 + 1e-12,
        "full_preserve_ge_0.90": preserve >= 0.90 - 1e-12,
    }
    return {**checks, "pass": all(checks.values()), "full_rate": full_rate, "shuf_rate": shuf_rate, "full_preserve": preserve}


def load_lm(repo, sha, name, batch_size):
    return LM(
        repo,
        name,
        sink_mode="eot_bos",
        device="cuda",
        dtype=torch.float16,
        revision=sha,
        local_files_only=False,
        batch_size=batch_size,
    )


def main() -> None:
    t0 = time.time()
    WORKING.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HOME", str(WORKING / "hf"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    out_path = WORKING / "i7_stage0_results.json"
    gpus = gpu_report()
    print("[gpu]", json.dumps(gpus), flush=True)
    base = {
        "task": "I7",
        "stage": 0,
        "direction": "mistral_to_qwen7b",
        "models": {
            "donor": {"repo": MISTRAL_REPO, "revision": MISTRAL_SHA},
            "recipient": {"repo": QWEN_REPO, "revision": QWEN_SHA},
        },
        "lambda": LAM,
        "beta": BETA,
        "sink_mode": "eot_bos",
        "dtype": "fp16",
        "woodbury": "fp32 solve on CPU, fp32 weight add, stored fp16",
        "seed": SEED,
        "gpu": gpus,
        "status": "RUNNING",
    }
    if gpus["total_bytes"] < 28 * (1024 ** 3):
        base["status"] = "BLOCKED"
        base["blocked_reason"] = (
            "Stage 0 needs about 30 GB of GPU memory for fp16 7B weights. "
            f"This session has {gpus['total_bytes']} bytes across {gpus['n_gpu']} GPU(s)."
        )
        base["elapsed_sec"] = round(time.time() - t0, 2)
        write_json(out_path, base)
        print(base["blocked_reason"], flush=True)
        return

    try:
        cf_path = WORKING / "counterfact.json"
        download_counterfact(cf_path)
        digest = file_sha256(cf_path)
        base["counterfact_sha256"] = digest
        if digest != CF_SHA256:
            base["counterfact_sha256_expected"] = CF_SHA256
            print(f"[cf] sha256 {digest} differs from the I4 pin {CF_SHA256}", flush=True)
        batch = 8 if gpus["n_gpu"] == 1 else 4
        print(f"[stage0] batch_size={batch}", flush=True)
        tok_m = AutoTokenizer.from_pretrained(MISTRAL_REPO, revision=MISTRAL_SHA)
        tok_q = AutoTokenizer.from_pretrained(QWEN_REPO, revision=QWEN_SHA)
        prompts = load_cf_prompts(cf_path, [tok_m, tok_q])
        print(f"[stage0] single-token prompts={len(prompts)}", flush=True)
        del tok_m, tok_q

        donor = load_lm(MISTRAL_REPO, MISTRAL_SHA, "mistral", batch)
        ok_m, ranks_m, ans_m = donor.check_recall_only(prompts)
        print(f"[stage0] mistral correct={int(ok_m.sum())}", flush=True)
        release(donor)
        donor = None

        recip = load_lm(QWEN_REPO, QWEN_SHA, "qwen7b", batch)
        ok_q, ranks_q, ans_q = recip.check_recall_only(prompts)
        print(f"[stage0] qwen correct={int(ok_q.sum())}", flush=True)
        release(recip)
        recip = None

        split = their_selection(prompts, ok_m, ok_q, ranks_q)
        transfer_idx = split["transfer_idx"]
        train_idx = split["train_idx"]
        preserve_idx = split["preserve_idx"]
        bg_idx = split["bg_idx"]
        print(
            f"[stage0] both={split['n_both']} cand={split['n_cand']} "
            f"transfer={len(transfer_idx)} train={len(train_idx)} bg={len(bg_idx)} preserve={len(preserve_idx)}",
            flush=True,
        )
        if len(transfer_idx) != 100 or len(train_idx) < 1200 or len(bg_idx) < 600 or len(preserve_idx) < 200:
            base["status"] = "BLOCKED"
            base["blocked_reason"] = "Their 100/1200/600/200 selection did not fit the fp16 recall pools."
            base["split_sizes"] = {k: (len(v) if isinstance(v, list) else v) for k, v in split.items()}
            base["recall"] = {"mistral": int(ok_m.sum()), "qwen": int(ok_q.sum()), "prompts": len(prompts)}
            base["elapsed_sec"] = round(time.time() - t0, 2)
            write_json(out_path, base)
            return

        dark_mask = np.array([int(ranks_q[i]) <= 10 for i in transfer_idx])
        rel_top = {
            rel: Counter(p.answer for p in prompts if p.rel == rel).most_common(1)[0][0]
            for rel in set(p.rel for p in prompts)
        }
        nonprior_mask = np.array([prompts[i].answer != rel_top[prompts[i].rel] for i in transfer_idx])
        need_A = sorted(set(train_idx + transfer_idx + preserve_idx))

        donor = load_lm(MISTRAL_REPO, MISTRAL_SHA, "mistral", batch)
        H_A, _ = donor.extract_subset(prompts, need_A)
        release(donor)
        donor = None
        index_of = {item: k for k, item in enumerate(need_A)}
        H_A_tr = H_A[[index_of[i] for i in train_idx]]
        H_A_t = H_A[[index_of[i] for i in transfer_idx]]

        recip = load_lm(QWEN_REPO, QWEN_SHA, "qwen7b", batch)
        H_B, _ = recip.extract_subset(prompts, train_idx)
        lp = paired_layers(H_A.shape[1], recip.n_layers, 0.20, 0.80)
        edit_layers = [lb for _, lb in lp]
        print(f"[stage0] edit layers {edit_layers}", flush=True)
        K_bg = recip.extract_mlp_keys([prompts[i] for i in bg_idx], edit_layers)
        maps = {
            lb: WhitenedProcrustesMap(H_A_tr[:, la], H_B[:, lb], rank=None, alpha=0.5, gamma_frac=0.02)
            for la, lb in lp
        }
        shuf_maps = {
            lb: WhitenedProcrustesMap(
                H_A_tr[:, la], H_B[:, lb], rank=None, alpha=0.5, gamma_frac=0.02, shuffle=True, seed=SEED + lb
            )
            for la, lb in lp
        }
        tgt_full = {lb: maps[lb].map_full(H_A_t[:, la]) for la, lb in lp}
        tgt_shuf = {lb: shuf_maps[lb].map_full(H_A_t[:, la]) for la, lb in lp}
        del H_A, H_A_tr, H_A_t, H_B

        tr_prompts = [prompts[i] for i in transfer_idx]
        tr_tgt = np.array([ans_q[i] for i in transfer_idx], dtype=np.int64)
        pr_prompts = [prompts[i] for i in preserve_idx]
        pr_tgt = np.array([ans_q[i] for i in preserve_idx], dtype=np.int64)
        para_texts, para_tgts, nb_texts, nb_tgts = side_metrics(recip, prompts, transfer_idx)
        baseline = eval_edited(
            recip, tr_prompts, tr_tgt, dark_mask, nonprior_mask, pr_prompts, pr_tgt, para_texts, para_tgts, nb_texts, nb_tgts
        )
        print(
            f"[stage0] baseline transfer={baseline['transfer_all']['rate']:.3f} "
            f"preserve={baseline['preserve']['rate']:.3f}",
            flush=True,
        )

        layer_health = []

        def on_delta(layer, phase, weight, dW, rows=layer_health):
            if phase != "pre":
                return
            w = weight.detach().to(device="cpu", dtype=torch.float32)
            d = dW.detach().to(device="cpu", dtype=torch.float32)
            rows.append(
                {
                    "layer": int(layer),
                    "max_abs_dW": float(d.abs().max().item()),
                    "rel_fro": float((d.norm() / (w.norm() + 1e-8)).item()),
                    "n_nonfinite_dW": int((~torch.isfinite(d)).sum().item()),
                    "n_nonfinite_weight_before": int((~torch.isfinite(w)).sum().item()),
                }
            )

        saved = woodbury_consolidation_apply(
            recip, tr_prompts, tgt_full, K_bg, edit_layers, lam=LAM, beta=BETA, on_delta=on_delta
        )
        full = eval_edited(
            recip, tr_prompts, tr_tgt, dark_mask, nonprior_mask, pr_prompts, pr_tgt, para_texts, para_tgts, nb_texts, nb_tgts
        )
        restore_weights(recip, saved)
        print(f"[stage0] FULL {full['transfer_all']['k']}/{full['transfer_all']['n']} preserve {full['preserve']['k']}/{full['preserve']['n']}", flush=True)
        saved = woodbury_consolidation_apply(
            recip, tr_prompts, tgt_shuf, K_bg, edit_layers, lam=LAM, beta=BETA
        )
        shuf = eval_edited(
            recip, tr_prompts, tr_tgt, dark_mask, nonprior_mask, pr_prompts, pr_tgt, para_texts, para_tgts, nb_texts, nb_tgts
        )
        restore_weights(recip, saved)
        print(f"[stage0] SHUF {shuf['transfer_all']['k']}/{shuf['transfer_all']['n']} preserve {shuf['preserve']['k']}/{shuf['preserve']['n']}", flush=True)
        gate = apply_gate(full, shuf)
        base.update(
            {
                "status": "GATE_PASS" if gate["pass"] else "GATE_FAIL",
                "n_prompts": len(prompts),
                "recall": {"mistral": int(ok_m.sum()), "qwen": int(ok_q.sum())},
                "n_train": len(train_idx),
                "n_bg": len(bg_idx),
                "m_transfer": len(transfer_idx),
                "n_dark": int(dark_mask.sum()),
                "n_absent": int((~dark_mask).sum()),
                "n_nonprior": int(nonprior_mask.sum()),
                "n_paraphrase": len(para_texts),
                "n_neighborhood": len(nb_texts),
                "n_preserve": len(preserve_idx),
                "edit_layers": edit_layers,
                "transfer_case_ids": [int(prompts[i].case_id) for i in transfer_idx],
                "transfer_subjects": [prompts[i].subject for i in transfer_idx],
                "baseline": baseline,
                "FULL": full,
                "SHUF": shuf,
                "layer_health_full": layer_health,
                "gate": gate,
                "elapsed_sec": round(time.time() - t0, 2),
            }
        )
        write_json(out_path, base)
        print("[stage0] gate", json.dumps(gate), flush=True)
        release(recip)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        gated = any(token in message.lower() for token in ("gated", "401", "403", "access"))
        base["status"] = "BLOCKED" if gated else "ERROR"
        base["blocked_reason" if gated else "error"] = message
        base["elapsed_sec"] = round(time.time() - t0, 2)
        write_json(out_path, base)
        print(base["status"], message, flush=True)
        raise


if __name__ == "__main__":
    main()
