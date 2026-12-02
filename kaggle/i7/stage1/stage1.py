"""I7 Stage 1 kernel. Imprint math is vendored from platos-imprint commit 26f53a1.
Copyright (c) 2026 Nick Vernij. MIT.

Stage 0 passed, so this kernel runs our protocol in both directions.
fp16 weights. The Woodbury solve and the fp32 weight add run on CPU, then the
fp16 result is copied back. One model is resident at a time.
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



# --- I7 Stage 1. Our protocol, both directions, after the Stage 0 gate. ---

import math
import random
from collections import defaultdict

from transformers import AutoConfig

MISTRAL_REPO = "mistralai/Mistral-7B-v0.3"
MISTRAL_SHA = "caa1feb0e54d415e2df31207e5f4e273e33509b1"
QWEN_REPO = "Qwen/Qwen2.5-7B"
QWEN_SHA = "d149729398750b98c0af14eb82c78cfe92750796"
CF_SHA256 = "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
CF_URLS = (
    "https://rome.baulab.info/data/dsets/counterfact.json",
    "https://huggingface.co/datasets/azhx/counterfact/resolve/main/counterfact.json",
)
WORKING = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/tmp/i7-stage1")
SEED = 20261130
LAMBDAS = (0.5, 2.0, 5.0, 20.0)
BETA = 0.8
ALPHA = 0.5
GAMMA = 0.02
N_FIT = 1200
N_BG = 600
N_PRESERVE = 200
N_VAL = 100
N_TEST = 100
TEST_SEEDS = (1, 2, 3)
VAL_SEED = 0
N_SWAP = 200
RAND_DIR_SEED = 3408
WRONG_SUBJ_SEED = 3409
DKN_SEED = 3410
REFERENCE_SHARE = 10.4 / 17.4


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


def release(lm):
    """Drop the resident model. `del` of the argument does not drop the caller's name.

    Stage 1 attempt 1 kept both 7B models alive that way: Qwen recall finished, then
    the next Mistral load asked for 6.73 GiB with 13.85 GiB already taken.
    """
    if lm is None:
        return None
    model = getattr(lm, "model", None)
    lm.model = None
    lm.blocks = None
    if model is not None:
        try:
            from accelerate.hooks import remove_hook_from_module
            remove_hook_from_module(model, recurse=True)
        except Exception as exc:
            print(f"[release] hook remove skipped: {type(exc).__name__}", flush=True)
        try:
            model.to("cpu")
        except Exception as exc:
            print(f"[release] cpu move skipped: {type(exc).__name__}: {exc}", flush=True)
        del model
    del lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            print(f"[release] gpu{index} free={free} total={total}", flush=True)
    return None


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


def load_tokenizer(repo, sha):
    return AutoTokenizer.from_pretrained(repo, revision=sha)


def bare_prompt(prompt: Prompt, before: str) -> Prompt:
    return Prompt(
        before=before,
        subject=prompt.subject,
        after="",
        answer=prompt.answer,
        rel=prompt.rel,
        case_id=prompt.case_id,
    )


def mcnemar_exact(a, b) -> dict:
    a = [bool(x) for x in a]
    b = [bool(x) for x in b]
    n01 = sum((not x) and y for x, y in zip(a, b))
    n10 = sum(x and (not y) for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return {"n01": n01, "n10": n10, "n_discordant": 0, "p": 1.0}
    k = min(n01, n10)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"n01": n01, "n10": n10, "n_discordant": n, "p": float(min(1.0, p))}


def stratified_diff_bootstrap(hits_a, hits_b, batch_ids, n_boot=1000, seed=SEED + 99):
    hits_a = np.asarray(hits_a, dtype=np.float64)
    hits_b = np.asarray(hits_b, dtype=np.float64)
    batch_ids = np.asarray(batch_ids)
    groups = {int(g): np.where(batch_ids == g)[0] for g in sorted(set(batch_ids.tolist()))}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = []
        for _g, rows in groups.items():
            draw = rng.choice(rows, size=len(rows), replace=True)
            idx.extend(draw.tolist())
        idx = np.asarray(idx)
        diffs.append(float(hits_a[idx].mean() - hits_b[idx].mean()))
    arr = np.asarray(diffs)
    return {"n": int(arr.size), "low": float(np.percentile(arr, 2.5)), "high": float(np.percentile(arr, 97.5)), "mean": float(arr.mean())}


def share_bootstrap(full, bare, rand, batch_ids, n_boot=1000, seed=SEED + 99):
    full = np.asarray(full, dtype=np.float64)
    bare = np.asarray(bare, dtype=np.float64)
    rand = np.asarray(rand, dtype=np.float64)
    batch_ids = np.asarray(batch_ids)
    point_den = float(full.mean() - rand.mean())
    point = None if abs(point_den) < 1e-12 else float((bare.mean() - rand.mean()) / point_den)
    groups = {int(g): np.where(batch_ids == g)[0] for g in sorted(set(batch_ids.tolist()))}
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n_boot):
        idx = []
        for _g, rows in groups.items():
            draw = rng.choice(rows, size=len(rows), replace=True)
            idx.extend(draw.tolist())
        idx = np.asarray(idx)
        den = float(full[idx].mean() - rand[idx].mean())
        if abs(den) < 1e-12:
            continue
        ratios.append(float((bare[idx].mean() - rand[idx].mean()) / den))
    arr = np.asarray(ratios, dtype=np.float64)
    ci = None if arr.size == 0 else {"n": int(arr.size), "low": float(np.percentile(arr, 2.5)), "high": float(np.percentile(arr, 97.5)), "mean": float(arr.mean())}
    return {"point": point, "reference_1_5b": REFERENCE_SHARE, "bootstrap": ci}


def select_lambda(sweep: dict) -> float:
    best = None
    for lam, row in sweep.items():
        lam_f = float(lam)
        rate = row["overall"]["rate"]
        cand = (rate, 1 if abs(lam_f - 5.0) < 1e-12 else 0, lam_f)
        if best is None or cand > best[0]:
            best = (cand, lam_f)
    return float(best[1])


def pick_facts(prompts, pool, ranks, n, seed, exclude_subjects, n_absent=35):
    rng = random.Random(seed)
    used = set(exclude_subjects)

    def take(candidates, k):
        rng.shuffle(candidates)
        out = []
        for i in candidates:
            subj = prompts[i].subject
            if subj in used:
                continue
            out.append(i)
            used.add(subj)
            if len(out) >= k:
                break
        return out

    dark = [i for i in pool if int(ranks[i]) <= 10]
    absent = [i for i in pool if int(ranks[i]) > 10]
    n_abs = min(n_absent, n, len(absent))
    chosen = take(absent, n_abs)
    chosen += take(dark, n - len(chosen))
    if len(chosen) < n:
        chosen += take(list(pool), n - len(chosen))
    rng.shuffle(chosen)
    return chosen[:n], used


def one_record_per_subject(prompts, indices, seed: int) -> list[int]:
    grouped = defaultdict(list)
    for i in indices:
        grouped[prompts[i].subject].append(int(i))
    rng = random.Random(seed)
    chosen = []
    for subj in sorted(grouped):
        recs = list(grouped[subj])
        rng.shuffle(recs)
        chosen.append(recs[0])
    return chosen


def direction_split(prompts, ok_A, ok_B, ranks_B):
    both = np.where(ok_A & ok_B)[0].tolist()
    cand = np.where(ok_A & (~ok_B))[0].tolist()
    val_idx, used = pick_facts(prompts, cand, ranks_B, N_VAL, VAL_SEED, set())
    test_batches = []
    for seed in TEST_SEEDS:
        idx, extra = pick_facts(prompts, cand, ranks_B, N_TEST, seed, used)
        used |= extra
        test_batches.append(idx)
    blocked = {prompts[i].subject for i in val_idx}
    for batch in test_batches:
        blocked.update(prompts[i].subject for i in batch)
    both_keep = [i for i in both if prompts[i].subject not in blocked]
    deduped = one_record_per_subject(prompts, both_keep, SEED)
    rng = random.Random(SEED)
    rng.shuffle(deduped)
    preserve_idx = deduped[:N_PRESERVE]
    train_idx = deduped[N_PRESERVE : N_PRESERVE + N_FIT]
    bg_idx = train_idx[: min(N_BG, len(train_idx))]
    return {
        "val_idx": val_idx,
        "test_batches": test_batches,
        "preserve_idx": preserve_idx,
        "train_idx": train_idx,
        "bg_idx": bg_idx,
        "both": both,
        "cand": cand,
        "n_both": len(both),
        "n_cand": len(cand),
        "n_deduped": len(deduped),
    }


def wrong_subject_source_indices(subjects, relations, seed):
    groups = defaultdict(list)
    for i, rel in enumerate(relations):
        groups[rel].append(i)
    out = np.arange(len(subjects))
    rng = random.Random(seed)
    for rel, ids in groups.items():
        if len(ids) < 2:
            raise ValueError(f"relation {rel!r} has fewer than two facts")
        order = list(ids)
        rng.shuffle(order)
        placed = False
        for shift in range(1, len(order)):
            candidate = order[shift:] + order[:shift]
            if all(subjects[dst] != subjects[src] for dst, src in zip(order, candidate)):
                for dst, src in zip(order, candidate):
                    out[dst] = src
                placed = True
                break
        if not placed:
            raise ValueError(f"no subject derangement for relation {rel!r}")
    return out


def extra_ids_for_batches(prompts, test_batches, blocked_subjects):
    blocked = set(blocked_subjects)
    by_rel = defaultdict(list)
    for i, prompt in enumerate(prompts):
        if prompt.subject not in blocked:
            by_rel[prompt.rel].append(i)
    rng = random.Random(WRONG_SUBJ_SEED + 17)
    extras = []
    used = set()
    used_subj = set()
    for batch in test_batches:
        have = defaultdict(int)
        for idx in batch:
            have[prompts[idx].rel] += 1
        for rel, count in have.items():
            if count >= 2:
                continue
            pool = [j for j in by_rel[rel] if j not in used and prompts[j].subject not in used_subj]
            rng.shuffle(pool)
            if not pool:
                raise RuntimeError(f"no extra {rel} fact disjoint from VAL/TEST")
            extras.append(pool[0])
            used.add(pool[0])
            used_subj.add(prompts[pool[0]].subject)
    return extras


def wrong_subject_sources(prompts, batch_ids, extra_ids):
    ids = [int(i) for i in batch_ids]
    counts = defaultdict(int)
    for i in ids:
        counts[prompts[i].rel] += 1
    extras = [int(i) for i in extra_ids if counts.get(prompts[int(i)].rel, 0) == 1]
    all_ids = ids + extras
    src_pos = wrong_subject_source_indices(
        [prompts[i].subject for i in all_ids],
        [prompts[i].rel for i in all_ids],
        seed=WRONG_SUBJ_SEED,
    )
    sources = [all_ids[int(src_pos[k])] for k in range(len(ids))]
    for dst, src in zip(ids, sources):
        if prompts[dst].rel != prompts[src].rel or prompts[dst].subject == prompts[src].subject:
            raise AssertionError("wrong-subject derangement broke relation or subject")
    return sources


def donor_knows_nothing(prompts, ok_A, ok_B, ranks_B, blocked):
    pool = np.where(~(ok_A | ok_B))[0].tolist()
    chosen, _used = pick_facts(prompts, pool, ranks_B, 100, DKN_SEED, set(blocked), n_absent=35)
    return chosen


def fit_procrustes(Z_A, Z_B):
    A = np.asarray(Z_A, dtype=np.float64)
    B = np.asarray(Z_B, dtype=np.float64)
    mu_A = A.mean(axis=0)
    mu_B = B.mean(axis=0)
    Ac = A - mu_A
    Bc = B - mu_B
    U, _singular, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    norm_A = float(np.linalg.norm(Ac, ord="fro"))
    norm_B = float(np.linalg.norm(Bc, ord="fro"))
    s = 0.0 if norm_A == 0.0 else norm_B / norm_A
    return {"R": R, "s": float(s), "mu_A": mu_A, "mu_B": mu_B, "n": int(A.shape[0])}


def apply_rotation(Z_A, fitted):
    A = np.asarray(Z_A, dtype=np.float64)
    return fitted["s"] * (A - fitted["mu_A"]) @ fitted["R"].T + fitted["mu_B"]


def random_same_norm(source, seed, pair_index, layer):
    generator = np.random.default_rng((seed + 17) * 1_000_003 + pair_index * 10_007 + layer)
    draw = generator.standard_normal(source.shape).astype(np.float64)
    draw_norm = float(np.linalg.norm(draw))
    source_norm = float(np.linalg.norm(np.asarray(source, dtype=np.float64)))
    if draw_norm == 0.0:
        return np.zeros_like(source, dtype=np.float64)
    return draw / draw_norm * source_norm


def random_orthogonal_map(vec, seed, pair_index, layer):
    rng = np.random.default_rng((seed + 19) * 1_000_003 + pair_index * 10_007 + layer)
    d = vec.shape[0]
    G = rng.standard_normal((d, d))
    U, _s, Vt = np.linalg.svd(G, full_matrices=False)
    R = U @ Vt
    return R @ np.asarray(vec, dtype=np.float64)


def rand_dir_targets(current, full, seed):
    gap = full.float() - current.float()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    direction = torch.randn(gap.shape, generator=gen, dtype=torch.float32)
    norms = torch.linalg.vector_norm(gap, dim=-1, keepdim=True)
    unit = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-12)
    return current.float() + unit * norms


def mid_pair(n_donor, n_recip):
    lb = int(round(0.50 * (n_recip - 1)))
    la = int(round(lb * (n_donor - 1) / (n_recip - 1)))
    return la, lb


def build_swap_pairs(prompts, both_idx):
    records = one_record_per_subject(prompts, both_idx, SEED)
    by_rel = defaultdict(list)
    for i in records:
        by_rel[prompts[i].rel].append(i)
    eligible = []
    for ids in by_rel.values():
        if len(ids) >= 2:
            eligible.extend(ids)
    rng = random.Random(SEED + 11)
    order = list(eligible)
    rng.shuffle(order)
    test = order[:N_SWAP]
    test_set = set(test)
    fit = [i for i in records if i not in test_set]
    pairs = []
    for y in test:
        cands = [
            x
            for x in test
            if x != y and prompts[x].rel == prompts[y].rel and prompts[x].answer != prompts[y].answer
        ]
        if not cands:
            continue
        rng_y = random.Random(SEED + int(prompts[y].case_id))
        rng_y.shuffle(cands)
        pairs.append({"source": cands[0], "target": y})
    return {"fit_ids": fit, "pairs": pairs, "n_both_subjects": len(records), "n_eligible_subjects": len(eligible)}


def cluster_ratio(num_hits, den_hits, subjects, seed=70, n_boot=1000):
    clusters = defaultdict(list)
    for i, subject in enumerate(subjects):
        clusters[subject].append(i)
    names = sorted(clusters)
    rng = np.random.default_rng(seed)
    ratios = []
    num = np.asarray(num_hits, dtype=np.float64)
    den = np.asarray(den_hits, dtype=np.float64)
    point = None if den.sum() == 0 else float(num.sum() / den.sum())
    for _ in range(n_boot):
        draw = rng.choice(len(names), size=len(names), replace=True)
        idx = []
        for slot in draw:
            idx.extend(clusters[names[int(slot)]])
        if den[idx].sum() == 0:
            continue
        ratios.append(float(num[idx].sum() / den[idx].sum()))
    arr = np.asarray(ratios, dtype=np.float64)
    ci = None if arr.size == 0 else {"n": int(arr.size), "low": float(np.percentile(arr, 2.5)), "high": float(np.percentile(arr, 97.5)), "mean": float(arr.mean())}
    return {"point": point, "bootstrap": ci, "num_k": int(num.sum()), "den_k": int(den.sum()), "n": int(num.size)}


@torch.inference_mode()
def extract_layers(lm, prompts, layers):
    layers = [int(x) for x in layers]
    n = len(prompts)
    store = {l: torch.empty((n, lm.d_model), dtype=torch.float16) for l in layers}
    for st in range(0, n, lm.batch_size):
        batch = prompts[st : st + lm.batch_size]
        bsz = len(batch)
        enc = lm.tok(
            [lm.full_text(p.text) for p in batch],
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")
        pos_t = torch.tensor(
            [lm.subject_span(p, off)[1] for p, off in zip(batch, offsets)],
            device=lm.device,
            dtype=torch.long,
        )
        rows_t = torch.arange(bsz, device=lm.device)
        enc = lm._to_device(enc)
        out = lm.model.model(**enc, output_hidden_states=True, use_cache=False)
        for layer in layers:
            store[layer][st : st + bsz] = at(out.hidden_states[layer + 1], rows_t, pos_t).to(dtype=torch.float16).cpu()
        del out
        if torch.cuda.is_available() and (st // lm.batch_size) % 20 == 0:
            torch.cuda.empty_cache()
        if st == 0 or st + bsz >= n or (st // lm.batch_size) % 25 == 0:
            print(f"  [extract {lm.name}] {min(st + bsz, n)}/{n}", flush=True)
    return store


def take_rows(store, ids, index_of, layer):
    rows = [index_of[i] for i in ids]
    return store[layer][rows]


def score_transfer(lm, prompts, ids, ans, ranks, preserve_idx):
    hits = lm.eval_texts_top1([prompts[i].text for i in ids], np.array([ans[i] for i in ids], dtype=np.int64))
    dark = np.array([int(ranks[i]) <= 10 for i in ids])
    before = np.array([bool(prompts[i].before.strip()) for i in ids])
    pres = lm.eval_texts_top1(
        [prompts[i].text for i in preserve_idx],
        np.array([ans[i] for i in preserve_idx], dtype=np.int64),
    )

    def pack(flags):
        flags = np.asarray(flags, dtype=bool)
        return {"k": int(flags.sum()), "n": int(flags.size), "rate": float(flags.mean()) if flags.size else None}

    return {
        "overall": pack(hits),
        "dark": pack(hits[dark]) if dark.any() else pack([]),
        "absent": pack(hits[~dark]) if (~dark).any() else pack([]),
        "before_nonempty": pack(hits[before]) if before.any() else pack([]),
        "preservation": pack(pres),
        "hits": hits.astype(int).tolist(),
        "ids": [int(i) for i in ids],
        "case_ids": [int(prompts[i].case_id) for i in ids],
        "dark_mask": dark.astype(int).tolist(),
        "before_mask": before.astype(int).tolist(),
    }


def targets_for(arm, lp, maps, donor_full, donor_bare, recip_bare, ids, index_of, source_ids=None):
    rows_ids = source_ids if source_ids is not None else ids
    if arm == "FULL":
        return {lb: maps["full"][lb].map_full(take_rows(donor_full, rows_ids, index_of, la).float()) for la, lb in lp}
    if arm == "SHUF":
        return {lb: maps["shuf"][lb].map_full(take_rows(donor_full, rows_ids, index_of, la).float()) for la, lb in lp}
    if arm == "BARE-D":
        return {lb: maps["bare"][lb].map_full(take_rows(donor_bare, rows_ids, index_of, la).float()) for la, lb in lp}
    if arm == "SELF-BARE":
        return {lb: take_rows(recip_bare, ids, index_of, lb).float() for _la, lb in lp}
    raise KeyError(arm)


def apply_score(lm, prompts, ids, targets, k_bg, edit_layers, lam, ans, ranks, preserve_idx):
    saved = woodbury_consolidation_apply(
        lm,
        [prompts[i] for i in ids],
        targets,
        k_bg,
        edit_layers,
        lam=lam,
        beta=BETA,
    )
    scored = score_transfer(lm, prompts, ids, ans, ranks, preserve_idx)
    restore_weights(lm, saved)
    del saved
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scored


def pool_batches(rows):
    hits, ids, dark, before, batch_ids, pres = [], [], [], [], [], []
    for batch_i, row in enumerate(rows):
        hits.extend(row["hits"])
        ids.extend(row["ids"])
        dark.extend(row["dark_mask"])
        before.extend(row["before_mask"])
        batch_ids.extend([batch_i] * len(row["hits"]))
        pres.append(row["preservation"])
    hits_a = np.asarray(hits, dtype=bool)
    dark_a = np.asarray(dark, dtype=bool)
    before_a = np.asarray(before, dtype=bool)

    def pack(flags):
        flags = np.asarray(flags, dtype=bool)
        return {"k": int(flags.sum()), "n": int(flags.size), "rate": float(flags.mean()) if flags.size else None}

    return {
        "overall": pack(hits_a),
        "dark": pack(hits_a[dark_a]) if dark_a.any() else pack([]),
        "absent": pack(hits_a[~dark_a]) if (~dark_a).any() else pack([]),
        "before_nonempty": pack(hits_a[before_a]) if before_a.any() else pack([]),
        "preservation_batches": pres,
        "hits": [int(x) for x in hits],
        "ids": ids,
        "dark_mask": dark,
        "before_mask": before,
        "batch_ids": batch_ids,
    }


def self_check() -> None:
    A = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]],
        dtype=np.float64,
    )
    Q = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    B = A @ Q
    fitted = fit_procrustes(A, B)
    pred = apply_rotation(A, fitted)
    if float(np.max(np.abs(pred - B))) > 1e-6:
        raise AssertionError("procrustes roundtrip")
    got = mcnemar_exact([1] * 8, [0] * 8)
    if not (got["n10"] == 8 and got["p"] < 0.05):
        raise AssertionError(got)
    subjects = ["a", "b", "c", "a", "b"]
    rels = ["r", "r", "r", "s", "s"]
    src = wrong_subject_source_indices(subjects, rels, seed=1)
    for i, j in enumerate(src.tolist()):
        if subjects[i] == subjects[j] or rels[i] != rels[j]:
            raise AssertionError("derange")
    chosen = select_lambda({"0.5": {"overall": {"rate": 0.1}}, "2.0": {"overall": {"rate": 0.4}}, "5.0": {"overall": {"rate": 0.4}}, "20.0": {"overall": {"rate": 0.2}}})
    if abs(chosen - 5.0) > 1e-12:
        raise AssertionError(chosen)
    la, lb = mid_pair(32, 28)
    if (la, lb) != (16, 14):
        raise AssertionError((la, lb))
    print("[stage1] self-check passed", flush=True)


def run_direction(name, prompts, ok_A, ok_B, ranks_B, ans_B, donor_repo, donor_sha, recip_repo, recip_sha, batch, out_path, payload):
    print(f"[stage1] direction {name}", flush=True)
    split = direction_split(prompts, ok_A, ok_B, ranks_B)
    sizes = {key: len(split[key]) if key != "test_batches" else [len(b) for b in split["test_batches"]] for key in ("val_idx", "test_batches", "preserve_idx", "train_idx", "bg_idx")}
    print(f"[stage1] {name} sizes {sizes} both={split['n_both']} cand={split['n_cand']} deduped={split['n_deduped']}", flush=True)
    block = {"direction": name, "sizes": sizes, "n_both": split["n_both"], "n_cand": split["n_cand"], "n_deduped": split["n_deduped"]}
    needed = [N_VAL, N_TEST, N_TEST, N_TEST]
    got = [len(split["val_idx"])] + [len(b) for b in split["test_batches"]]
    if got != needed or len(split["train_idx"]) < N_FIT or len(split["bg_idx"]) < N_BG or len(split["preserve_idx"]) < N_PRESERVE:
        block["status"] = "BLOCKED"
        block["blocked_reason"] = f"subject-deduped split did not reach 100/100/1200/600/200 (got val/test {got}, fit {len(split['train_idx'])})"
        payload["directions"][name] = block
        write_json(out_path, payload)
        return block
    blocked = {prompts[i].subject for i in split["val_idx"]}
    for batch_ids in split["test_batches"]:
        blocked.update(prompts[i].subject for i in batch_ids)
    blocked.update(prompts[i].subject for i in split["train_idx"])
    blocked.update(prompts[i].subject for i in split["preserve_idx"])
    dkn = donor_knows_nothing(prompts, ok_A, ok_B, ranks_B, blocked)
    val_test_blocked = {prompts[i].subject for i in split["val_idx"]}
    for batch_ids in split["test_batches"]:
        val_test_blocked.update(prompts[i].subject for i in batch_ids)
    extras = extra_ids_for_batches(prompts, split["test_batches"], val_test_blocked)
    swap = build_swap_pairs(prompts, split["both"])
    block["swap_plan"] = {
        "fit_n": len(swap["fit_ids"]),
        "n_pairs_before_token_filter": len(swap["pairs"]),
        "n_both_subjects": swap["n_both_subjects"],
        "fit_below_3000": len(swap["fit_ids"]) < 3000,
        "reason_if_below_3000": "Both-known subjects after one-record dedup are the whole intersection. The fit uses every both-known subject outside the 200 swap targets.",
    }
    block["dkn_n"] = len(dkn)
    block["wrong_subj_extra_ids"] = [int(i) for i in extras]
    if len(dkn) < 100:
        block["dkn_short"] = True
    payload["directions"][name] = block
    write_json(out_path, payload)

    # Layer counts from configs, before the weights, so the extract list is known.
    cfg_a = AutoConfig.from_pretrained(donor_repo, revision=donor_sha)
    cfg_b = AutoConfig.from_pretrained(recip_repo, revision=recip_sha)
    n_a = int(cfg_a.num_hidden_layers)
    n_b = int(cfg_b.num_hidden_layers)
    lp = paired_layers(n_a, n_b, 0.20, 0.80)
    edit_layers = [lb for _la, lb in lp]
    donor_layers = sorted({la for la, _lb in lp})
    la_swap, lb_swap = mid_pair(n_a, n_b)
    block["paired_layers"] = lp
    block["swap_layer"] = {
        "l_A": la_swap,
        "l_B": lb_swap,
        "rule": "pre-stated mid depth: l_B = round(0.50 * (L_B-1)), l_A = round(l_B * (L_A-1) / (L_B-1)). Not chosen from scores.",
    }
    if la_swap not in donor_layers or lb_swap not in edit_layers:
        donor_layers = sorted(set(donor_layers) | {la_swap})
        edit_layers = sorted(set(edit_layers) | {lb_swap})

    order = sorted(set(split["train_idx"]) | set(split["preserve_idx"]) | set(split["val_idx"]) | set(dkn) | set(extras) | set(swap["fit_ids"]) | {p["source"] for p in swap["pairs"]} | {p["target"] for p in swap["pairs"]} | {i for batch_ids in split["test_batches"] for i in batch_ids})
    index_of = {item: k for k, item in enumerate(order)}
    full_prompts = [prompts[i] for i in order]
    bare_space = [bare_prompt(prompts[i], " ") for i in order]
    print(f"[stage1] {name} extract n={len(order)} donor_layers={len(donor_layers)} recip_layers={len(edit_layers)}", flush=True)

    donor = load_lm(donor_repo, donor_sha, name.split("_to_")[0], batch)
    try:
        donor_full = extract_layers(donor, full_prompts, donor_layers)
        donor_bare = extract_layers(donor, bare_space, donor_layers)
    finally:
        donor = release(donor)

    recip = load_lm(recip_repo, recip_sha, name.split("_to_")[1], batch)
    try:
        recip_full = extract_layers(recip, full_prompts, edit_layers)
        recip_bare = extract_layers(recip, bare_space, edit_layers)
        # Swap. Token filter uses the recipient tokenizer. Fit excludes the swap targets.
        kept_pairs = []
        for pair in swap["pairs"]:
            src_id = recip.answer_id(prompts[pair["source"]])
            tgt_id = recip.answer_id(prompts[pair["target"]])
            if src_id >= 0 and tgt_id >= 0 and src_id != tgt_id:
                kept_pairs.append({**pair, "source_answer_id": int(src_id)})
        block["swap_plan"]["n_pairs"] = len(kept_pairs)
        fit_ids = swap["fit_ids"]
        if len(fit_ids) >= 2 and kept_pairs:
            ZA = take_rows(donor_full, fit_ids, index_of, la_swap).float().numpy()
            ZB = take_rows(recip_full, fit_ids, index_of, lb_swap).float().numpy()
            fitted = fit_procrustes(ZA, ZB)
            sources = [pair["source"] for pair in kept_pairs]
            targets = [pair["target"] for pair in kept_pairs]
            donor_src = take_rows(donor_full, sources, index_of, la_swap).float().numpy()
            recip_src = take_rows(recip_full, sources, index_of, lb_swap).float().numpy()
            rotation = apply_rotation(donor_src, fitted)
            nl_prompts = [bare_prompt(prompts[i], "\n") for i in sources]
            nl_store = extract_layers(recip, nl_prompts, [lb_swap])
            blex = nl_store[lb_swap].float().numpy()
            rand_vec = np.stack([random_same_norm(rotation[i], SEED, i, lb_swap) for i in range(len(kept_pairs))])
            rand_ort = np.stack([random_orthogonal_map(rotation[i], SEED, i, lb_swap) for i in range(len(kept_pairs))])
            y_prompts = [prompts[i] for i in targets]
            gold = np.array([pair["source_answer_id"] for pair in kept_pairs], dtype=np.int64)
            subjects = [prompts[i].subject for i in sources]
            arms = {
                "rotation": rotation,
                "self_swap": recip_src,
                "B-lex(nl)": blex,
                "RAND-VEC": rand_vec,
                "RAND-ORT": rand_ort,
            }
            swap_scores = {}
            for arm, vecs in arms.items():
                pred = recip.eval_patch(y_prompts, gold, {lb_swap: torch.from_numpy(np.asarray(vecs, dtype=np.float32))})
                swap_scores[arm] = {"k": int(pred.sum()), "n": int(pred.size), "rate": float(pred.mean()), "hits": pred.astype(int).tolist()}
            block["swap"] = {
                "fit_n": len(fit_ids),
                "fit_requested_at_least": 3000,
                "l_A": la_swap,
                "l_B": lb_swap,
                "orthogonality_note": "I2b orthogonal Procrustes plus one scale, float64.",
                "scale": fitted["s"],
                "arms": {arm: {k: v for k, v in row.items() if k != "hits"} | {"hits": row["hits"]} for arm, row in swap_scores.items()},
                "rotation_over_self_swap": cluster_ratio(swap_scores["rotation"]["hits"], swap_scores["self_swap"]["hits"], subjects),
                "blex_nl_over_self_swap": cluster_ratio(swap_scores["B-lex(nl)"]["hits"], swap_scores["self_swap"]["hits"], subjects),
                "source_subjects": subjects,
                "target_ids": [int(i) for i in targets],
                "source_ids": [int(i) for i in sources],
            }
            print(
                f"[stage1] {name} swap rotation {swap_scores['rotation']['k']}/{swap_scores['rotation']['n']} "
                f"self {swap_scores['self_swap']['k']} blex {swap_scores['B-lex(nl)']['k']}",
                flush=True,
            )
        else:
            block["swap"] = {"status": "BLOCKED", "reason": "fewer than 2 fit rows or no token-distinct pairs"}
        payload["directions"][name] = block
        write_json(out_path, payload)

        maps = {"full": {}, "shuf": {}, "bare": {}}
        for la, lb in lp:
            x = take_rows(donor_full, split["train_idx"], index_of, la).float()
            y = take_rows(recip_full, split["train_idx"], index_of, lb).float()
            maps["full"][lb] = WhitenedProcrustesMap(x, y, rank=None, alpha=ALPHA, gamma_frac=GAMMA)
            maps["shuf"][lb] = WhitenedProcrustesMap(x, y, rank=None, alpha=ALPHA, gamma_frac=GAMMA, shuffle=True, seed=SEED + lb)
            xb = take_rows(donor_bare, split["train_idx"], index_of, la).float()
            yb = take_rows(recip_bare, split["train_idx"], index_of, lb).float()
            maps["bare"][lb] = WhitenedProcrustesMap(xb, yb, rank=None, alpha=ALPHA, gamma_frac=GAMMA)
            del x, y, xb, yb
        k_bg = recip.extract_mlp_keys([prompts[i] for i in split["bg_idx"]], [lb for _la, lb in lp])
        base_rows = []
        for batch_i, batch_ids in enumerate(split["test_batches"]):
            base_rows.append(score_transfer(recip, prompts, batch_ids, ans_B, ranks_B, split["preserve_idx"]))
            print(f"[stage1] {name} baseline batch {batch_i} {base_rows[-1]['overall']}", flush=True)
        block["baseline"] = pool_batches(base_rows)

        sweep = {}
        for lam in LAMBDAS:
            tgts = targets_for("FULL", lp, maps, donor_full, donor_bare, recip_bare, split["val_idx"], index_of)
            sweep[str(lam)] = apply_score(recip, prompts, split["val_idx"], tgts, k_bg, [lb for _la, lb in lp], lam, ans_B, ranks_B, split["preserve_idx"])
            print(f"[stage1] {name} VAL λ={lam} {sweep[str(lam)]['overall']}", flush=True)
        lam = select_lambda(sweep)
        block["lambda_sweep_val"] = {key: {"overall": row["overall"], "preservation": row["preservation"]} for key, row in sweep.items()}
        block["lambda_selected"] = lam
        print(f"[stage1] {name} λ={lam}", flush=True)

        arm_names = ("FULL", "SHUF", "BARE-D", "SELF-BARE", "RAND-DIR", "WRONG-SUBJ-DONOR")
        pooled = {}
        per_batch = {arm: [] for arm in arm_names}
        edit_layers = [lb for _la, lb in lp]
        for batch_i, batch_ids in enumerate(split["test_batches"]):
            current = extract_layers(recip, [prompts[i] for i in batch_ids], edit_layers)
            full_tgt = targets_for("FULL", lp, maps, donor_full, donor_bare, recip_bare, batch_ids, index_of)
            sources = wrong_subject_sources(prompts, batch_ids, extras)
            built = {
                "FULL": full_tgt,
                "SHUF": targets_for("SHUF", lp, maps, donor_full, donor_bare, recip_bare, batch_ids, index_of),
                "BARE-D": targets_for("BARE-D", lp, maps, donor_full, donor_bare, recip_bare, batch_ids, index_of),
                "SELF-BARE": targets_for("SELF-BARE", lp, maps, donor_full, donor_bare, recip_bare, batch_ids, index_of),
                "WRONG-SUBJ-DONOR": targets_for("FULL", lp, maps, donor_full, donor_bare, recip_bare, batch_ids, index_of, source_ids=sources),
                "RAND-DIR": {lb: rand_dir_targets(current[lb], full_tgt[lb], RAND_DIR_SEED + lb) for lb in edit_layers},
            }
            del current
            for arm in arm_names:
                scored = apply_score(recip, prompts, batch_ids, built[arm], k_bg, edit_layers, lam, ans_B, ranks_B, split["preserve_idx"])
                per_batch[arm].append(scored)
                print(f"[stage1] {name} test batch {batch_i} {arm} {scored['overall']}", flush=True)
            block["wrong_subj_sources_batch_" + str(batch_i)] = [int(i) for i in sources]
        block["test"] = {arm: pool_batches(per_batch[arm]) for arm in arm_names}
        if dkn:
            dkn_full = apply_score(
                recip,
                prompts,
                dkn,
                targets_for("FULL", lp, maps, donor_full, donor_bare, recip_bare, dkn, index_of),
                k_bg,
                edit_layers,
                lam,
                ans_B,
                ranks_B,
                split["preserve_idx"],
            )
            dkn_shuf = apply_score(
                recip,
                prompts,
                dkn,
                targets_for("SHUF", lp, maps, donor_full, donor_bare, recip_bare, dkn, index_of),
                k_bg,
                edit_layers,
                lam,
                ans_B,
                ranks_B,
                split["preserve_idx"],
            )
            block["DONOR-KNOWS-NOTHING"] = {
                "n": len(dkn),
                "ids": [int(i) for i in dkn],
                "FULL": {k: v for k, v in dkn_full.items() if k != "hits"} | {"hits": dkn_full["hits"]},
                "SHUF": {k: v for k, v in dkn_shuf.items() if k != "hits"} | {"hits": dkn_shuf["hits"]},
                "mcnemar_FULL_vs_SHUF": mcnemar_exact(dkn_full["hits"], dkn_shuf["hits"]),
            }
            absent = [i for i, flag in enumerate(dkn_full["dark_mask"]) if not flag]
            block["DONOR-KNOWS-NOTHING"]["mcnemar_FULL_vs_SHUF_absent"] = mcnemar_exact(
                [dkn_full["hits"][i] for i in absent],
                [dkn_shuf["hits"][i] for i in absent],
            )
        full = block["test"]["FULL"]
        shuf = block["test"]["SHUF"]
        bare = block["test"]["BARE-D"]
        rand = block["test"]["RAND-DIR"]
        absent_idx = [i for i, flag in enumerate(full["dark_mask"]) if not flag]
        block["comparisons"] = {
            "mcnemar_FULL_vs_SHUF": mcnemar_exact(full["hits"], shuf["hits"]),
            "mcnemar_FULL_vs_SHUF_absent": mcnemar_exact([full["hits"][i] for i in absent_idx], [shuf["hits"][i] for i in absent_idx]),
            "mcnemar_FULL_vs_RAND-DIR": mcnemar_exact(full["hits"], rand["hits"]),
            "mcnemar_FULL_vs_BARE-D": mcnemar_exact(full["hits"], bare["hits"]),
            "mcnemar_BARE-D_vs_RAND-DIR": mcnemar_exact(bare["hits"], rand["hits"]),
            "boot_FULL_minus_RAND-DIR": stratified_diff_bootstrap(full["hits"], rand["hits"], full["batch_ids"]),
            "boot_BARE-D_minus_RAND-DIR": stratified_diff_bootstrap(bare["hits"], rand["hits"], bare["batch_ids"]),
            "bare_share_of_full_gain_over_rand": share_bootstrap(full["hits"], bare["hits"], rand["hits"], full["batch_ids"]),
        }
        block["status"] = "SCORED"
        payload["directions"][name] = block
        write_json(out_path, payload)
        print(f"[stage1] {name} FULL {full['overall']} SHUF {shuf['overall']} BARE-D {bare['overall']} RAND {rand['overall']}", flush=True)
    finally:
        recip = release(recip)
    return block


def main() -> None:
    self_check()
    if os.environ.get("I7_SELF_CHECK") == "1":
        return
    t0 = time.time()
    WORKING.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HOME", str(WORKING / "hf"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    out_path = WORKING / "i7_stage1_results.json"
    gpus = gpu_report()
    print("[gpu]", json.dumps(gpus), flush=True)
    payload = {
        "task": "I7",
        "stage": 1,
        "status": "RUNNING",
        "gpu": gpus,
        "models": {
            "mistral": {"repo": MISTRAL_REPO, "revision": MISTRAL_SHA},
            "qwen": {"repo": QWEN_REPO, "revision": QWEN_SHA},
        },
        "protocol": {
            "lambdas": list(LAMBDAS),
            "lambda_rule": "argmax VAL FULL overall; ties prefer 5.0 then the larger λ",
            "beta": BETA,
            "alpha": ALPHA,
            "gamma_frac": GAMMA,
            "band": [0.20, 0.80],
            "n_fit": N_FIT,
            "n_bg": N_BG,
            "n_preserve": N_PRESERVE,
            "n_val": N_VAL,
            "n_test_batch": N_TEST,
            "test_seeds": list(TEST_SEEDS),
            "val_seed": VAL_SEED,
            "seed": SEED,
            "swap_layer": "mid-depth paired layer, pre-stated, not swept",
            "swap_fit": "all one-per-subject both-known records outside the swap targets. Both-known at 7B is under 3000, so the fit cannot reach 3000.",
            "bare_imprint": "leading space, eot_bos sink, I4 BARE-D",
            "bare_swap": "leading newline on the bare subject, B-lex(nl)",
            "skipped": "paraphrase and neighborhood are not scored. The pre-registered questions use transfer, absent, preservation, and the controls.",
            "woodbury": "fp32 solve on CPU, fp32 add on CPU, stored fp16",
        },
        "directions": {},
    }
    write_json(out_path, payload)
    try:
        if gpus["n_gpu"] < 1:
            payload["status"] = "BLOCKED"
            payload["blocked_reason"] = "no CUDA GPU"
            write_json(out_path, payload)
            return
        cf_path = WORKING / "counterfact.json"
        download_counterfact(cf_path)
        digest = file_sha256(cf_path)
        payload["counterfact_sha256"] = digest
        if digest != CF_SHA256:
            payload["counterfact_sha_note"] = "sha does not match the pin; the run continues and records both"
        tok_m = load_tokenizer(MISTRAL_REPO, MISTRAL_SHA)
        tok_q = load_tokenizer(QWEN_REPO, QWEN_SHA)
        prompts = load_cf_prompts(cf_path, [tok_m, tok_q])
        del tok_m, tok_q
        payload["n_prompts"] = len(prompts)
        print(f"[stage1] prompts {len(prompts)}", flush=True)
        batch = 4 if gpus["n_gpu"] > 1 else 8
        mistral = load_lm(MISTRAL_REPO, MISTRAL_SHA, "mistral", batch)
        try:
            ok_m, ranks_m, ans_m = mistral.check_recall_only(prompts)
        finally:
            mistral = release(mistral)
        qwen = load_lm(QWEN_REPO, QWEN_SHA, "qwen7b", batch)
        try:
            ok_q, ranks_q, ans_q = qwen.check_recall_only(prompts)
        finally:
            qwen = release(qwen)
        payload["recall"] = {"mistral": int(ok_m.sum()), "qwen": int(ok_q.sum())}
        write_json(out_path, payload)
        print(f"[stage1] recall mistral={int(ok_m.sum())} qwen={int(ok_q.sum())}", flush=True)
        run_direction(
            "mistral_to_qwen",
            prompts,
            ok_m,
            ok_q,
            ranks_q,
            ans_q,
            MISTRAL_REPO,
            MISTRAL_SHA,
            QWEN_REPO,
            QWEN_SHA,
            batch,
            out_path,
            payload,
        )
        run_direction(
            "qwen_to_mistral",
            prompts,
            ok_q,
            ok_m,
            ranks_m,
            ans_m,
            QWEN_REPO,
            QWEN_SHA,
            MISTRAL_REPO,
            MISTRAL_SHA,
            batch,
            out_path,
            payload,
        )
        payload["status"] = "COMPLETE" if all(row.get("status") == "SCORED" for row in payload["directions"].values()) else "PARTIAL"
        payload["elapsed_sec"] = round(time.time() - t0, 2)
        write_json(out_path, payload)
        print("[stage1]", payload["status"], payload["elapsed_sec"], flush=True)
    except Exception as exc:
        payload["status"] = "ERROR"
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["elapsed_sec"] = round(time.time() - t0, 2)
        write_json(out_path, payload)
        print("ERROR", payload["error"], flush=True)
        raise


if __name__ == "__main__":
    main()
