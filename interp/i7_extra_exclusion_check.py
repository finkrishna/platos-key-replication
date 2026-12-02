"""CPU check that WRONG-SUBJ extras drop fit subjects when those pools are blocked."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle" / "i7" / "i7c"))
import i7c  # noqa: E402


def P(i, subj, rel):
    return i7c.Prompt(before="", subject=subj, after=f" {i}", answer="x", rel=rel, case_id=i)


def main() -> None:
    prompts = [
        P(0, "VAL", "other"),
        P(1, "TEST", "r"),
        P(2, "FIT", "r"),
        P(3, "CLEAN", "r"),
    ]
    old = i7c.extra_ids_for_batches(prompts, [[1]], {"VAL", "TEST"})
    new = i7c.extra_ids_for_batches(prompts, [[1]], {"VAL", "TEST", "FIT"})
    assert prompts[old[0]].subject in {"FIT", "CLEAN"}
    assert prompts[new[0]].subject == "CLEAN"
    only_fit = [P(0, "VAL", "o"), P(1, "TEST", "r"), P(2, "FIT", "r")]
    leaked = i7c.extra_ids_for_batches(only_fit, [[1]], {"VAL", "TEST"})
    assert only_fit[leaked[0]].subject == "FIT"
    try:
        i7c.extra_ids_for_batches(only_fit, [[1]], {"VAL", "TEST", "FIT"})
    except RuntimeError:
        print("extra exclusion check passed")
        return
    raise SystemExit("expanded block should leave no extra")


if __name__ == "__main__":
    main()
