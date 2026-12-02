"""Map I7 Stage 1 TEST dataset indices to CounterFact records. CPU only."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE1 = ROOT / "kaggle" / "i7" / "stage1"
sys.path.insert(0, str(STAGE1))

from stage1 import (  # noqa: E402
    CF_SHA256,
    MISTRAL_REPO,
    MISTRAL_SHA,
    QWEN_REPO,
    QWEN_SHA,
    load_cf_prompts,
    load_tokenizer,
)

RESULTS = ROOT / "results" / "i7" / "stage1_v2.json"
CF_PATH = ROOT / "data" / "counterfact.json"
OUT_PATH = ROOT / "results" / "i7" / "test_facts.json"

RECIPIENT = {
    "mistral_to_qwen": ("qwen", QWEN_REPO, QWEN_SHA),
    "qwen_to_mistral": ("mistral", MISTRAL_REPO, MISTRAL_SHA),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def first_token(tok, prompt) -> dict:
    prefix = tok.encode(prompt.text, add_special_tokens=True)
    full = tok.encode(prompt.text + " " + prompt.answer, add_special_tokens=True)
    ok = len(full) == len(prefix) + 1 and full[:-1] == prefix
    token_id = int(full[-1]) if ok else -1
    token_str = tok.decode([token_id]) if ok else None
    return {
        "target_true_first_token_id": token_id,
        "target_true_first_token_str": token_str,
        "single_token_ok": bool(ok),
    }


def fact_record(prompts, idx, tok, extra=None) -> dict:
    prompt = prompts[int(idx)]
    row = {
        "dataset_index": int(idx),
        "case_id": int(prompt.case_id),
        "subject": prompt.subject,
        "relation_id": prompt.rel,
        "prompt": prompt.text,
        "target_true": prompt.answer,
        **first_token(tok, prompt),
    }
    if extra:
        row.update(extra)
    return row


def main() -> None:
    digest = sha256_file(CF_PATH)
    if digest != CF_SHA256:
        raise SystemExit(f"counterfact sha256 {digest} != pin {CF_SHA256}")
    results = json.loads(RESULTS.read_text())
    tok_m = load_tokenizer(MISTRAL_REPO, MISTRAL_SHA)
    tok_q = load_tokenizer(QWEN_REPO, QWEN_SHA)
    toks = {"mistral": tok_m, "qwen": tok_q}
    prompts = load_cf_prompts(CF_PATH, [tok_m, tok_q])
    if len(prompts) != int(results["n_prompts"]):
        raise SystemExit(f"n_prompts {len(prompts)} != {results['n_prompts']}")

    payload = {
        "task": "I7c",
        "source": "results/i7/stage1_v2.json",
        "counterfact_sha256": digest,
        "n_prompts": len(prompts),
        "index_semantics": "zero-based index in the filtered single-token CounterFact list used by Stage 1 (both recipient tokenizers)",
        "kaggle_stage1_v2_output": {
            "kernel": "a private Kaggle notebook (code in `kaggle/i7/`)",
            "files": [
                "i7_stage1_results.json",
                "counterfact.json",
                "i7-stage1-mistral-qwen.log",
                "hf/xet/logs/xet_20261201T132250505+0000_7.log",
            ],
            "recall_vectors_present": False,
            "note": "Kernel output has the result JSON, CounterFact, and logs. It does not contain ok/rank/answer arrays, so the VAL/fit/bg/preserve/DKN split cannot be rebuilt without replaying recall.",
        },
        "directions": {},
    }
    for name, row in results["directions"].items():
        recip_name, _repo, _sha = RECIPIENT[name]
        tok = toks[recip_name]
        full = row["test"]["FULL"]
        bare = row["test"]["BARE-D"]
        if full["ids"] != bare["ids"]:
            raise SystemExit(f"{name} FULL and BARE-D ids differ")
        facts = []
        absent_hits = []
        for pos, idx in enumerate(full["ids"]):
            extra = {
                "batch": pos // 100,
                "position_in_pooled_test": pos,
                "dark": bool(full["dark_mask"][pos]),
                "full_hit": bool(full["hits"][pos]),
                "bare_d_hit": bool(bare["hits"][pos]),
            }
            rec = fact_record(prompts, idx, tok, extra)
            facts.append(rec)
            if extra["full_hit"] and not extra["dark"]:
                absent_hits.append(rec)
        payload["directions"][name] = {
            "recipient_tokenizer": recip_name,
            "lambda_selected": row["lambda_selected"],
            "n_test": len(facts),
            "n_strictly_absent": int(sum(1 for f in facts if not f["dark"])),
            "n_full_absent_hits": len(absent_hits),
            "n_full_absent_hits_also_bare_d": int(sum(1 for f in absent_hits if f["bare_d_hit"])),
            "full_absent_hits": absent_hits,
            "test_facts": facts,
        }
        print(
            f"{name}: {len(absent_hits)}/{payload['directions'][name]['n_strictly_absent']} "
            f"FULL-absent hits; BARE-D overlap {payload['directions'][name]['n_full_absent_hits_also_bare_d']}",
            flush=True,
        )
        for rec in absent_hits:
            print(
                f"  idx={rec['dataset_index']} case={rec['case_id']} rel={rec['relation_id']} "
                f"subj={rec['subject']!r} target={rec['target_true']!r} tok={rec['target_true_first_token_str']!r} "
                f"bare_d={int(rec['bare_d_hit'])} prompt={rec['prompt']!r}",
                flush=True,
            )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
