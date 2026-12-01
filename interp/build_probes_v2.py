"""Build data/probes_v2.jsonl and data/split_v2.json.

I1's 230 probe rows are copied with the same ids, templates, subjects, and answers.
Two paraphrase templates are added per relation. New facts come from probe_v2_facts.
A blank answer is fit-only. Seed 0 assigns new subjects after locking I1's split.

    python interp/build_probes_v2.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from probe_v2_facts import COMPANIES, COUNTRIES
from probes import ARTICLE, _slug

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
I1_PROBES = DATA / "probes.jsonl"
I1_SPLIT = DATA / "split.json"
OUT_PROBES = DATA / "probes_v2.jsonl"
OUT_SPLIT = DATA / "split_v2.json"

EXTRA_ARTICLE = {
    "Bahamas",
    "Gambia",
    "Maldives",
    "Seychelles",
    "Comoros",
    "Marshall Islands",
    "Solomon Islands",
    "Democratic Republic of the Congo",
    "Republic of the Congo",
}

RELATIONS = (
    "country_capital",
    "country_currency",
    "country_exchange_city",
    "country_central_bank",
    "company_hq_country",
    "company_sector",
)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _paraphrases(template: str, subject: str) -> list[tuple[int, str]]:
    if template.startswith(subject):
        body = template
    else:
        body = template[0].lower() + template[1:]
    return [
        (2, "Everyone knows " + body),
        (3, "A standard fact: " + body),
    ]


def _suffix(template: str, subject: str) -> str:
    index = template.index(subject)
    if template.find(subject, index + 1) != -1:
        raise ValueError(f"subject appears more than once in {template!r}")
    return template[index + len(subject) :]


def _core_from_i1(row: dict, template: str, template_index: int, item_id: str) -> dict:
    return {
        "id": item_id,
        "relation": row["relation"],
        "template": template,
        "subject": row["subject"],
        "answer": row["answer"],
        "answer_confidence": "high",
        "template_index": template_index,
        "i1_item": template_index == 1,
    }


def _new_item(relation: str, subject: str, template: str, answer_word: str, template_index: int) -> dict:
    if any(ch.isdigit() for ch in answer_word):
        raise ValueError(f"answer contains a figure: {relation} {subject} {answer_word}")
    if answer_word.strip():
        answer = " " + answer_word.strip()
        confidence = "high"
    else:
        answer = ""
        confidence = "blank"
    suffix = "" if template_index == 1 else f":t{template_index}"
    return {
        "id": f"{relation}:{_slug(subject)}{suffix}",
        "relation": relation,
        "template": template,
        "subject": subject,
        "answer": answer,
        "answer_confidence": confidence,
        "template_index": template_index,
        "i1_item": False,
    }


def _country_templates(subject: str) -> dict[str, str]:
    name = f"the {subject}" if subject in ARTICLE or subject in EXTRA_ARTICLE else subject
    return {
        "country_capital": f"The capital of {name} is",
        "country_currency": f"The currency of {name} is the",
        "country_exchange_city": f"The main stock exchange of {name} is in",
        "country_central_bank": f"The central bank of {name} is the",
    }


def _company_templates(subject: str) -> dict[str, str]:
    return {
        "company_hq_country": f"The company {subject} is from",
        "company_sector": f"{subject} is a company in the field of",
    }


def build_records() -> list[dict]:
    i1_rows = _load_jsonl(I1_PROBES)
    if len(i1_rows) != 230:
        raise AssertionError(f"expected 230 I1 probes, found {len(i1_rows)}")
    seen_i1 = {(row["relation"], row["subject"]) for row in i1_rows}
    records: list[dict] = []
    for row in i1_rows:
        template = row["template"]
        subject = row["subject"]
        base = _core_from_i1(row, template, 1, row["id"])
        records.append(base)
        suffix = _suffix(template, subject)
        for index, para in _paraphrases(template, subject):
            if _suffix(para, subject) != suffix:
                raise AssertionError(f"paraphrase moved the continuation: {para}")
            records.append(_core_from_i1(row, para, index, f"{row['id']}:t{index}"))

    def add_fact(relation: str, subject: str, template: str, answer_word: str) -> None:
        if (relation, subject) in seen_i1:
            return
        suffix = _suffix(template, subject)
        for index, para in [(1, template), *_paraphrases(template, subject)]:
            if _suffix(para, subject) != suffix:
                raise AssertionError(f"paraphrase moved the continuation: {para}")
            records.append(_new_item(relation, subject, para, answer_word, index))

    country_names = []
    for name, capital, currency, exchange, bank in COUNTRIES:
        country_names.append(name)
        templates = _country_templates(name)
        add_fact("country_capital", name, templates["country_capital"], capital)
        add_fact("country_currency", name, templates["country_currency"], currency)
        add_fact("country_exchange_city", name, templates["country_exchange_city"], exchange)
        add_fact("country_central_bank", name, templates["country_central_bank"], bank)

    company_names = []
    for name, hq, sector in COMPANIES:
        company_names.append(name)
        templates = _company_templates(name)
        add_fact("company_hq_country", name, templates["company_hq_country"], hq)
        add_fact("company_sector", name, templates["company_sector"], sector)

    if len(country_names) != len(set(country_names)):
        raise AssertionError("duplicate country name")
    if len(company_names) != len(set(company_names)):
        dupes = sorted({n for n in company_names if company_names.count(n) > 1})
        raise AssertionError(f"duplicate company name: {dupes}")
    overlap = set(country_names) & set(company_names)
    if overlap:
        raise AssertionError(f"name is both a country and a company: {sorted(overlap)}")

    ids = [row["id"] for row in records]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise AssertionError(f"duplicate probe ids: {dupes[:10]}")
    for row in records:
        if row["answer_confidence"] not in {"high", "blank"}:
            raise AssertionError(row["id"])
        if (row["answer"] == "") != (row["answer_confidence"] == "blank"):
            raise AssertionError(f"confidence does not match answer: {row['id']}")
        if row["answer_confidence"] == "high" and (not row["answer"].startswith(" ") or row["answer"].strip() == ""):
            raise AssertionError(f"high answer must keep a leading space: {row['id']}")
        if row["subject"] not in row["template"]:
            raise AssertionError(f"subject missing: {row['id']}")
        if row["relation"] not in RELATIONS:
            raise AssertionError(row["relation"])
    i1_ids = {row["id"] for row in i1_rows}
    got = {row["id"]: row for row in records if row["i1_item"]}
    if set(got) != i1_ids:
        raise AssertionError("I1 ids are not an exact subset")
    for row in i1_rows:
        copy = got[row["id"]]
        for key in ("relation", "template", "subject", "answer"):
            if copy[key] != row[key]:
                raise AssertionError(f"I1 field changed: {row['id']} {key}")
    return records


def build_split(records: list[dict]) -> dict:
    i1_split = json.loads(I1_SPLIT.read_text(encoding="utf-8"))
    locked_test = list(i1_split["test_subjects"])
    locked_fit = list(i1_split["fit_subjects"])
    if len(locked_test) != 31 or len(locked_fit) != 71:
        raise AssertionError("unexpected I1 split sizes")
    if set(locked_test) & set(locked_fit):
        raise AssertionError("I1 split overlaps")
    subjects = sorted({row["subject"] for row in records})
    subject_set = set(subjects)
    if not set(locked_test) <= subject_set or not set(locked_fit) <= subject_set:
        raise AssertionError("an I1 subject is missing from probes_v2")
    new = sorted(subject_set - set(locked_test) - set(locked_fit))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(new))
    shuffled = [new[int(i)] for i in order]
    n_test_new = 200 - len(locked_test)
    n_val = 150
    if len(shuffled) < n_test_new + n_val:
        raise AssertionError(
            f"need at least {n_test_new + n_val} new subjects, found {len(shuffled)}"
        )
    test = list(locked_test) + shuffled[:n_test_new]
    validation = shuffled[n_test_new : n_test_new + n_val]
    fit = list(locked_fit) + shuffled[n_test_new + n_val :]
    groups = {"fit": fit, "validation": validation, "test": test}
    if set(fit) & set(validation) or set(fit) & set(test) or set(validation) & set(test):
        raise AssertionError("split groups overlap")
    if set(fit) | set(validation) | set(test) != subject_set:
        raise AssertionError("split does not cover every subject")
    if not set(locked_test) <= set(test):
        raise AssertionError("an I1 test subject left the test split")
    if set(locked_fit) & set(test):
        raise AssertionError("an I1 fit subject moved into test")
    if len(test) < 200 or len(validation) < 150:
        raise AssertionError("split is below the pre-registered floors")
    if not 700 <= len(subjects) <= 1000:
        raise AssertionError(f"subject count {len(subjects)} is outside 700-1000")
    return {
        "seed": 0,
        "n_test_new": n_test_new,
        "n_validation": len(validation),
        "method": (
            "Lock I1 split.json test subjects in test and I1 fit subjects out of test. "
            "Sort the remaining subject strings, shuffle them with numpy Generator(seed=0), "
            "assign the first 169 to test (so test has 200), the next 150 to validation, "
            "and the rest plus every I1 fit subject to fit. Groups are disjoint."
        ),
        "numpy": np.__version__,
        "fit_subjects": fit,
        "validation_subjects": validation,
        "test_subjects": test,
        "locked_i1_test_subjects": locked_test,
        "locked_i1_fit_subjects": locked_fit,
        "counts": {
            "subjects": len(subjects),
            "fit": len(fit),
            "validation": len(validation),
            "test": len(test),
            "new": len(new),
        },
    }


def write_outputs(records: list[dict], split: dict) -> None:
    OUT_PROBES.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PROBES.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    OUT_SPLIT.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    records = build_records()
    split = build_split(records)
    write_outputs(records, split)
    n_blank = sum(row["answer_confidence"] == "blank" for row in records)
    n_subjects = split["counts"]["subjects"]
    print(
        f"wrote {len(records)} items, {n_subjects} subjects, {n_blank} blank answers",
        flush=True,
    )
    print(
        "split fit/val/test "
        f"{split['counts']['fit']}/{split['counts']['validation']}/{split['counts']['test']}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"build_probes_v2 failed: {exc}", file=sys.stderr)
        raise
