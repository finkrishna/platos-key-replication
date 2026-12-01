"""Vendored from github.com/divergentlabsxyz/platos-imprint commit 26f53a1
(scripts/run_h60.py, Stage 2). Copyright (c) 2026 Nick Vernij. MIT licence
in ./LICENSE.

Changes from the source commit, and only these:
- `.cuda()` / `.cuda().float()` → configurable `device` (MPS or CPU)
- model dtype defaults to fp16 on MPS (they used bfloat16 on CUDA)
- Woodbury `G` solve runs in fp32 on CPU (700×700); they solved on CUDA fp32
- `attn_implementation='sdpa'` is attempted and dropped if the backend rejects it
- `from_pretrained` accepts `revision` and `local_files_only` for pinned caches
- `BATCH` is overridable via LM.batch_size

Do not run the upstream scripts as-is (they hard-code CUDA and shm paths).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
        local_files_only=False,
        batch_size=BATCH,
    ):
        self.name = name
        self.path = path
        self.revision = revision
        self.device = torch.device(device)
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
        model_kw = dict(kw)
        model_kw["dtype"] = dtype
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, attn_implementation="sdpa", **model_kw)
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(path, **model_kw)
        self.model.eval()
        self.model.to(self.device)
        self.model.config.use_cache = False
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.blocks = self.model.model.layers
        self.n_layers = len(self.blocks)
        self.d_model = self.model.config.hidden_size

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
            logits = self.model.lm_head(h[rows_t, last_t]).float()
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
            logits = self.model.lm_head(h[rows_t, last_t]).float()
            top1[st : st + len(batch)] = logits.argmax(-1).cpu().numpy()
            for j in range(len(batch)):
                aid = ans_ids[st + j]
                ranks[st + j] = int((logits[j] > logits[j, aid]).sum().item()) + 1 if aid >= 0 else 999999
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
                H[st : st + len(batch), l] = out.hidden_states[l + 1][rows_t, pos_t].to(self.dtype).cpu()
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
                    K[l_idx][st : st + bsz] = x[rows_t, pos_t].to(self.dtype).cpu()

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
                K[st : st + bsz] = inp[0][rows_t, pos_t].float().cpu()

            def post(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                H[st : st + bsz] = h[rows_t, pos_t].float().cpu()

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
                    h[rows_t, pos_t] = payload[st : st + bsz].to(device=h.device, dtype=h.dtype)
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
                logits = self.model.lm_head(out[rows_t, last_t]).float()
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
    `on_delta(layer, phase, weight, dW)` is optional instrumentation. `phase` is
    \"pre\" before the add (dW is the fp32 update) and \"post\" after it (dW is None).
    The add itself is unchanged.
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
        if on_delta is not None:
            on_delta(l, "pre", w_param, dW)
        w_param.data.add_(dW.to(device=w_param.device, dtype=w_param.dtype))
        if on_delta is not None:
            on_delta(l, "post", w_param, None)
        del Ke, Kbg, B_mat, A, G, rhs, X, Z, dW, R
    return saved_w


@torch.inference_mode()
def restore_weights(B, saved_w):
    for l, w_cpu in saved_w.items():
        w_param = B.blocks[l].mlp.down_proj.weight
        w_param.data.copy_(w_cpu.to(device=w_param.device, dtype=w_param.dtype))
