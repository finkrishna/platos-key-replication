"""Artifact-only Phase B checks; does not import or modify producer code."""
from __future__ import annotations

import json
from pathlib import Path

PRODUCER = Path(__file__).resolve().parents[1]
RESULTS = PRODUCER / "results/i4/results.json"
CACHE = PRODUCER / "results/i4/cache/i4c_acts"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    root = json.loads(RESULTS.read_text())
    require(root["task"] == "I4c" and root["agent_status"] == "AGENT_COMPLETE", "wrong producer artifact")
    direction = root["directions"]["smol_to_q15"]
    require(direction["lambda_selected"] == 2.0, "unexpected selected lambda")

    # The saved split carries actual IDs, not only a producer assertion string.
    splits = direction["split"]["ids"]
    named = [("val", splits["val"]), ("fit", splits["fit"]), ("preservation", splits["preservation"])]
    named.extend((f"test_{i}", b) for i, b in enumerate(splits["test"]))
    for name, block in named:
        require(len(block["ids"]) == len(block["subjects"]), f"{name}: ids/subjects length mismatch")
        require(len(set(block["ids"])) == len(block["ids"]), f"{name}: repeated record id")
        require(len(set(block["subjects"])) == len(block["subjects"]), f"{name}: repeated subject")
    for i, (name_a, a) in enumerate(named):
        for name_b, b in named[i + 1 :]:
            require(not (set(a["subjects"]) & set(b["subjects"])), f"subject overlap {name_a}/{name_b}")
    fit_ids, bg_ids = set(splits["fit"]["ids"]), set(splits["background"]["ids"])
    require(bg_ids <= fit_ids and len(bg_ids) == 600 and len(fit_ids) == 1200, "background/fit relationship invalid")
    require(len(splits["preservation"]["ids"]) == 200, "preservation size is not 200")

    # Independently sum the per-fact arrays and verify their rowwise identity is common.
    arrays = direction["test_pooled"]
    common_ids = arrays["FULL"]["ids"]
    require(len(common_ids) == 300 and len(set(common_ids)) == 300, "unexpected TEST coverage")
    sums = {}
    for arm in ("FULL", "SHUF", "BARE-D", "SELF-BARE"):
        row = arrays[arm]
        require(row["ids"] == common_ids, f"{arm}: TEST ids/order differ")
        require(len(row["hits"]) == len(common_ids), f"{arm}: array length mismatch")
        k = sum(bool(x) for x in row["hits"])
        require(k == row["overall"]["k"] and len(row["hits"]) == row["overall"]["n"], f"{arm}: result summary mismatch")
        sums[arm] = k

    # Version 3 bare cache metadata is tied to the exact requested records and pinned model.
    # The final writer's source constructs these rows with bare_prompt (sink + subject).
    for role, revision, layers, dtype in (
        ("donor", "effd688a12921b4cc83e3312b6feb579f70f9c71", list(range(4, 20)), "float16"),
        ("recipient", "8faed761d45a263340a0528343f099c05c9a4323", list(range(5, 23)), "float16"),
    ):
        meta = json.loads((CACHE / f"smol_to_q15_{role}_bare.json").read_text())
        require(meta["version"] == 3 and meta["prompt_form"] == "bare", f"{role}: not final bare cache schema")
        require(meta["revision"] == revision and meta["layers"] == layers and meta["dtype"] == dtype, f"{role}: metadata mismatch")
        require(len(meta["indices"]) == 1800 and len(set(meta["indices"])) == 1800, f"{role}: unexpected row set")

    # q15->smol was intentionally stopped before TEST after the VAL sanity gate failed.
    q = root["directions"]["q15_to_smol"]
    gate = q["sanity_gate"]
    require(gate["pass"] is False and q.get("test_pooled") is None, "I4b gate/test ordering artifact inconsistent")
    print(json.dumps({"verified": True, "lambda": 2.0, "hits": sums,
                      "subject_disjoint_sets": [x[0] for x in named],
                      "fit": len(fit_ids), "background_subset": len(bg_ids),
                      "preservation": len(splits["preservation"]["ids"]),
                      "bare_cache": "v3/prompt_form=bare/pinned revisions"}, indent=2))


if __name__ == "__main__":
    main()
