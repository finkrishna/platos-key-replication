"""Finance-flavoured factual probes.

Each fact is an uncontroversial public fact (no prices, no market figures).
`answer` in the jsonl is the exact completion appended to the prompt, including
the leading space, so the scored id is that completion's first token.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

# Subjects that take "the" in these sentence frames.
ARTICLE = {
    "United States",
    "United Kingdom",
    "Netherlands",
    "Philippines",
    "Czech Republic",
    "United Arab Emirates",
    "Dominican Republic",
}

# (subject, capital). Official, unambiguous capitals only.
CAPITALS = [
    ("France", "Paris"),
    ("Japan", "Tokyo"),
    ("Germany", "Berlin"),
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("United Kingdom", "London"),
    ("United States", "Washington"),
    ("China", "Beijing"),
    ("India", "New Delhi"),
    ("Russia", "Moscow"),
    ("Canada", "Ottawa"),
    ("Australia", "Canberra"),
    ("Brazil", "Brasilia"),
    ("Mexico", "Mexico City"),
    ("South Korea", "Seoul"),
    ("Switzerland", "Bern"),
    ("Sweden", "Stockholm"),
    ("Norway", "Oslo"),
    ("Denmark", "Copenhagen"),
    ("Poland", "Warsaw"),
    ("Turkey", "Ankara"),
    ("Thailand", "Bangkok"),
    ("Indonesia", "Jakarta"),
    ("Malaysia", "Kuala Lumpur"),
    ("Singapore", "Singapore"),
    ("Egypt", "Cairo"),
    ("Greece", "Athens"),
    ("Portugal", "Lisbon"),
    ("Netherlands", "Amsterdam"),
    ("Belgium", "Brussels"),
    ("Austria", "Vienna"),
    ("Ireland", "Dublin"),
    ("Argentina", "Buenos Aires"),
    ("Chile", "Santiago"),
    ("Finland", "Helsinki"),
    ("Saudi Arabia", "Riyadh"),
    ("New Zealand", "Wellington"),
    ("Philippines", "Manila"),
    ("Kenya", "Nairobi"),
    ("Colombia", "Bogota"),
]

# Standard English names for each currency. Bulgaria is omitted: it adopted the
# euro in 2026. `select_currency_names` picks one name per country.
CURRENCIES = [
    ("France", ["euro", "Euro"]),
    ("Japan", ["yen", "Japanese yen"]),
    ("Germany", ["euro", "Euro"]),
    ("Italy", ["euro", "Euro"]),
    ("Spain", ["euro", "Euro"]),
    ("United Kingdom", ["pound", "pound sterling", "British pound"]),
    ("United States", ["dollar", "US dollar", "United States dollar"]),
    ("China", ["yuan", "renminbi", "Renminbi"]),
    ("India", ["rupee", "Indian rupee"]),
    ("Russia", ["ruble", "Russian ruble"]),
    ("Canada", ["dollar", "Canadian dollar"]),
    ("Australia", ["dollar", "Australian dollar"]),
    ("Brazil", ["real", "Brazilian real"]),
    ("Mexico", ["peso", "Mexican peso"]),
    ("South Korea", ["won", "Korean won", "South Korean won"]),
    ("Switzerland", ["franc", "Swiss franc"]),
    ("Sweden", ["krona", "Swedish krona"]),
    ("Norway", ["krone", "Norwegian krone"]),
    ("Denmark", ["krone", "Danish krone"]),
    ("Poland", ["zloty", "Polish zloty"]),
    ("Turkey", ["lira", "Turkish lira"]),
    ("Thailand", ["baht", "Thai baht"]),
    ("Indonesia", ["rupiah", "Indonesian rupiah"]),
    ("Malaysia", ["ringgit", "Malaysian ringgit"]),
    ("Singapore", ["dollar", "Singapore dollar"]),
    ("Egypt", ["pound", "Egyptian pound"]),
    ("Greece", ["euro", "Euro"]),
    ("Portugal", ["euro", "Euro"]),
    ("Netherlands", ["euro", "Euro"]),
    ("Belgium", ["euro", "Euro"]),
    ("Austria", ["euro", "Euro"]),
    ("Ireland", ["euro", "Euro"]),
    ("Argentina", ["peso", "Argentine peso"]),
    ("Chile", ["peso", "Chilean peso"]),
    ("Finland", ["euro", "Euro"]),
    ("Saudi Arabia", ["riyal", "Saudi riyal"]),
    ("New Zealand", ["dollar", "New Zealand dollar"]),
    ("Philippines", ["peso", "Philippine peso"]),
    ("Kenya", ["shilling", "Kenyan shilling"]),
    ("Colombia", ["peso", "Colombian peso"]),
]

# City of the country's primary stock exchange.
EXCHANGES = [
    ("France", "Paris"),
    ("Japan", "Tokyo"),
    ("United Kingdom", "London"),
    ("United States", "New York"),
    ("Germany", "Frankfurt"),
    ("Italy", "Milan"),
    ("Spain", "Madrid"),
    ("China", "Shanghai"),
    ("India", "Mumbai"),
    ("Russia", "Moscow"),
    ("Canada", "Toronto"),
    ("Australia", "Sydney"),
    ("Brazil", "Sao Paulo"),
    ("Mexico", "Mexico City"),
    ("South Korea", "Seoul"),
    ("Switzerland", "Zurich"),
    ("Sweden", "Stockholm"),
    ("Norway", "Oslo"),
    ("Denmark", "Copenhagen"),
    ("Poland", "Warsaw"),
    ("Turkey", "Istanbul"),
    ("Thailand", "Bangkok"),
    ("Indonesia", "Jakarta"),
    ("Malaysia", "Kuala Lumpur"),
    ("Singapore", "Singapore"),
    ("Egypt", "Cairo"),
    ("Greece", "Athens"),
    ("Portugal", "Lisbon"),
    ("Netherlands", "Amsterdam"),
    ("Belgium", "Brussels"),
    ("Austria", "Vienna"),
    ("Ireland", "Dublin"),
    ("Argentina", "Buenos Aires"),
    ("Chile", "Santiago"),
    ("Finland", "Helsinki"),
    ("Saudi Arabia", "Riyadh"),
    ("New Zealand", "Wellington"),
    ("Philippines", "Manila"),
    ("Kenya", "Nairobi"),
    ("Colombia", "Bogota"),
]

# National central bank. Euro-area countries are omitted here because "the"
# central bank can mean either the ECB or the national central bank.
BANKS = [
    ("Japan", "Bank of Japan"),
    ("United States", "Federal Reserve"),
    ("United Kingdom", "Bank of England"),
    ("China", "People's Bank of China"),
    ("India", "Reserve Bank of India"),
    ("Switzerland", "Swiss National Bank"),
    ("Canada", "Bank of Canada"),
    ("Australia", "Reserve Bank of Australia"),
    ("Brazil", "Central Bank of Brazil"),
    ("Russia", "Bank of Russia"),
    ("Mexico", "Bank of Mexico"),
    ("South Korea", "Bank of Korea"),
    ("Sweden", "Sveriges Riksbank"),
    ("Turkey", "Central Bank of Turkey"),
    ("Indonesia", "Bank Indonesia"),
    ("Thailand", "Bank of Thailand"),
    ("Malaysia", "Bank Negara Malaysia"),
    ("Singapore", "Monetary Authority of Singapore"),
    ("Saudi Arabia", "Saudi Central Bank"),
    ("New Zealand", "Reserve Bank of New Zealand"),
    ("Nigeria", "Central Bank of Nigeria"),
    ("Kenya", "Central Bank of Kenya"),
    ("Poland", "National Bank of Poland"),
    ("Norway", "Norges Bank"),
    ("Denmark", "Danmarks Nationalbank"),
    ("Israel", "Bank of Israel"),
    ("Philippines", "Bangko Sentral ng Pilipinas"),
    ("Egypt", "Central Bank of Egypt"),
    ("Argentina", "Central Bank of Argentina"),
    ("South Africa", "South African Reserve Bank"),
]

# Headquarters country. Skipped on purpose: Airbus and Stellantis brands
# (group HQ in the Netherlands), Shell and Unilever (contested HQ), IKEA
# (group HQ in the Netherlands), Lenovo (dual HQ), Credit Suisse (merged).
HEADQUARTERS = [
    ("Toyota", "Japan"),
    ("Sony", "Japan"),
    ("Nintendo", "Japan"),
    ("Panasonic", "Japan"),
    ("Hitachi", "Japan"),
    ("Honda", "Japan"),
    ("Samsung", "South Korea"),
    ("Hyundai", "South Korea"),
    ("BMW", "Germany"),
    ("Siemens", "Germany"),
    ("Mercedes", "Germany"),
    ("Bayer", "Germany"),
    ("Bosch", "Germany"),
    ("Allianz", "Germany"),
    ("Volkswagen", "Germany"),
    ("SAP", "Germany"),
    ("AXA", "France"),
    ("Sanofi", "France"),
    ("Renault", "France"),
    ("Michelin", "France"),
    ("Nestle", "Switzerland"),
    ("Novartis", "Switzerland"),
    ("Volvo", "Sweden"),
    ("Ericsson", "Sweden"),
    ("Equinor", "Norway"),
    ("Santander", "Spain"),
    ("Ferrari", "Italy"),
    ("Petrobras", "Brazil"),
    ("BHP", "Australia"),
    ("Qantas", "Australia"),
    ("Alibaba", "China"),
    ("Tencent", "China"),
    ("Baidu", "China"),
    ("Infosys", "India"),
    ("Tata", "India"),
    ("Aramco", "Saudi Arabia"),
    ("TSMC", "Taiwan"),
    ("Apple", "United States"),
    ("Microsoft", "United States"),
    ("Pfizer", "United States"),
]

# One uncontroversial industry word. The template asks for the field, not a slogan.
SECTORS = [
    ("Toyota", "automotive"),
    ("Honda", "automotive"),
    ("Ford", "automotive"),
    ("BMW", "automotive"),
    ("Volkswagen", "automotive"),
    ("Hyundai", "automotive"),
    ("Ferrari", "automotive"),
    ("Shell", "oil"),
    ("BP", "oil"),
    ("Chevron", "oil"),
    ("Petrobras", "oil"),
    ("Equinor", "oil"),
    ("Pfizer", "pharmaceuticals"),
    ("Novartis", "pharmaceuticals"),
    ("Roche", "pharmaceuticals"),
    ("Merck", "pharmaceuticals"),
    ("Sanofi", "pharmaceuticals"),
    ("Apple", "technology"),
    ("Microsoft", "technology"),
    ("Google", "technology"),
    ("IBM", "technology"),
    ("Intel", "semiconductors"),
    ("NVIDIA", "semiconductors"),
    ("TSMC", "semiconductors"),
    ("Walmart", "retail"),
    ("Costco", "retail"),
    ("Carrefour", "retail"),
    ("BHP", "mining"),
    ("Vale", "mining"),
    ("Allianz", "insurance"),
    ("AXA", "insurance"),
    ("SAP", "software"),
    ("Oracle", "software"),
    ("Infosys", "software"),
    ("Boeing", "aerospace"),
    ("Maersk", "shipping"),
    ("Nestle", "food"),
    ("JPMorgan", "banking"),
    ("HSBC", "banking"),
    ("Santander", "banking"),
]


def _article(subject: str) -> str:
    if subject in ARTICLE:
        return f"the {subject}"
    return subject


def _slug(text: str) -> str:
    cleaned = text.lower().replace("&", "and").replace("'", "")
    out = []
    for char in cleaned:
        if char.isalnum():
            out.append(char)
        elif char in {" ", "-", "_"}:
            out.append("-")
    slug = "".join(out)
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-")


def _item(relation: str, subject: str, template: str, answer_word: str) -> dict:
    if any(ch.isdigit() for ch in answer_word):
        raise ValueError(f"answer contains a figure: {answer_word}")
    return {
        "id": f"{relation}:{_slug(subject)}",
        "relation": relation,
        "template": template,
        "subject": subject,
        "answer": " " + answer_word,
    }


def currency_prompt(subject: str) -> str:
    return f"The currency of {_article(subject)} is the"


def select_currency_names(tokenizer, predicted_ids: dict[str, dict[str, int]]) -> dict[str, str]:
    """Pick one predeclared name per country.

    `predicted_ids[model_name][subject]` is that model's greedy next-token id on
    the currency prompt. The name kept is the one whose first token matches the
    most models. Ties prefer the shorter string, then the greater Unicode string,
    so the choice does not depend on dict order.
    """

    def first_id(prompt: str, answer: str) -> int | None:
        prompt_ids = list(tokenizer(prompt, add_special_tokens=True).input_ids)
        full_ids = list(tokenizer(prompt + " " + answer, add_special_tokens=True).input_ids)
        if full_ids[: len(prompt_ids)] != prompt_ids or len(full_ids) == len(prompt_ids):
            return None
        return int(full_ids[len(prompt_ids)])

    chosen = {}
    for subject, options in CURRENCIES:
        prompt = currency_prompt(subject)
        ranked = []
        for name in options:
            token_id = first_id(prompt, name)
            if token_id is None:
                continue
            hits = sum(
                1
                for model_name, by_subject in predicted_ids.items()
                if by_subject.get(subject) == token_id
            )
            ranked.append((hits, -len(name), name))
        if not ranked:
            raise ValueError(f"no aligned currency name for {subject}")
        ranked.sort(reverse=True)
        chosen[subject] = ranked[0][2]
    return chosen


def build_records(currency_names: dict[str, str] | None = None) -> list[dict]:
    records = []
    for subject, answer in CAPITALS:
        records.append(_item("country_capital", subject, f"The capital of {_article(subject)} is", answer))
    for subject, options in CURRENCIES:
        answer = options[0] if currency_names is None else currency_names[subject]
        if answer not in options:
            raise ValueError(f"currency name {answer!r} is not allowed for {subject}")
        records.append(_item("country_currency", subject, currency_prompt(subject), answer))
    for subject, answer in EXCHANGES:
        records.append(
            _item(
                "country_exchange_city",
                subject,
                f"The main stock exchange of {_article(subject)} is in",
                answer,
            )
        )
    for subject, answer in BANKS:
        records.append(
            _item("country_central_bank", subject, f"The central bank of {_article(subject)} is the", answer)
        )
    for subject, answer in HEADQUARTERS:
        records.append(_item("company_hq_country", subject, f"The company {subject} is from", answer))
    for subject, answer in SECTORS:
        records.append(_item("company_sector", subject, f"{subject} is a company in the field of", answer))

    ids = [row["id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate probe ids")
    counts: dict[str, int] = defaultdict(int)
    for row in records:
        counts[row["relation"]] += 1
        if row["subject"] not in row["template"]:
            raise ValueError(f"subject missing from template: {row['id']}")
        if row["template"].count(row["subject"]) != 1:
            raise ValueError(f"subject appears more than once: {row['id']}")
    for relation, count in counts.items():
        if not 25 <= count <= 40:
            raise ValueError(f"{relation} has {count} subjects; expected 25-40")
    return records


def _subject_tokens(tokenizer, prompt: str, subject: str) -> tuple[list[int], list[str]]:
    encoded = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    start = prompt.index(subject)
    end = start + len(subject)
    positions = []
    tokens = []
    for index, (left, right) in enumerate(encoded["offset_mapping"]):
        if left == right:
            continue
        if right <= start or left >= end:
            continue
        positions.append(index)
        tokens.append(tokenizer.decode([ids[index]]))
    return positions, tokens


def _answer_token(tokenizer, prompt: str, answer: str) -> tuple[int | None, str | None, bool]:
    prompt_ids = list(tokenizer(prompt, add_special_tokens=True).input_ids)
    full_ids = list(tokenizer(prompt + answer, add_special_tokens=True).input_ids)
    if full_ids[: len(prompt_ids)] != prompt_ids or len(full_ids) == len(prompt_ids):
        return None, None, False
    token_id = full_ids[len(prompt_ids)]
    return token_id, tokenizer.decode([token_id]), True


def annotate(tokenizer, records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Attach tokenization. Drop subjects outside 1-3 tokens or with a broken answer boundary."""
    kept = []
    dropped = []
    for record in records:
        positions, tokens = _subject_tokens(tokenizer, record["template"], record["subject"])
        answer_id, answer_token, aligned = _answer_token(tokenizer, record["template"], record["answer"])
        annotated = dict(record)
        annotated["subject_token_ids"] = [
            int(tokenizer(record["template"], add_special_tokens=True).input_ids[i]) for i in positions
        ]
        annotated["subject_tokens"] = tokens
        annotated["n_subject_tokens"] = len(positions)
        annotated["subject_positions"] = positions
        annotated["answer_first_token_id"] = answer_id
        annotated["answer_first_token"] = answer_token
        if not aligned or not (1 <= len(positions) <= 3):
            annotated["drop_reason"] = "alignment" if not aligned else "subject_token_count"
            dropped.append(annotated)
            continue
        kept.append(annotated)
    return kept, dropped


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_split(path: Path, records: list[dict], seed: int = 0, fit_fraction: float = 0.7) -> dict:
    """Split unique subject strings 70/30. A subject stays in one side across relations."""
    import numpy as np

    subjects = sorted({record["subject"] for record in records})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(subjects))
    shuffled = [subjects[int(i)] for i in order]
    n_fit = int(round(fit_fraction * len(shuffled)))
    n_fit = min(max(n_fit, 1), len(shuffled) - 1)
    fit = shuffled[:n_fit]
    test = shuffled[n_fit:]
    fit_set = set(fit)
    payload = {
        "seed": seed,
        "fit_fraction": fit_fraction,
        "method": (
            "Sort unique subject strings, shuffle with numpy Generator(seed), "
            "assign the first round(0.7 * n) subjects to fit and the rest to test. "
            "The same subject is not in both sides, across relations."
        ),
        "fit_subjects": fit,
        "test_subjects": test,
        "fit_ids": [record["id"] for record in records if record["subject"] in fit_set],
        "test_ids": [record["id"] for record in records if record["subject"] not in fit_set],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
