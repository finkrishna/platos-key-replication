# I5: Package the work as a standalone, presentable public repo (built private first)

**Owner:** Grok · **QC:** Codex (fresh-clone check) · **PM:** Claude · **Status:** ASSIGNED 2026-12-01

## Goal

A standalone repo a stranger can read in 5 minutes and verify in 1 command. It's the companion to a
free-form article (not a paper). The Product Owner is a non-specialist; the work was done by AI agents.
Tone: measured, accurate, reproducible, modest. **Build it locally only. Don't create a GitHub repo,
push, or publish anything; the PM does that after Product Owner sign-off.**

Location: `<local path>/AI/platos-key-replication` (new directory, `git init`, branch `main`).
You may write there and read from this worktree. Don't modify this worktree except for your report.

## Layout

```
README.md                 # = the article (copy PlatosKey/ARTICLE-DRAFT.md; PM will finalise the wording). Add a short "Repo map" and "Reproduce" section at the end.
REVIEWER-NOTE.md          # placeholder; the PM writes it
LICENSE                   # MIT for our code (copyright line: "The platos-key-replication authors")
THIRD_PARTY.md            # Plato's Imprint (MIT, commit 26f53a1) vendored code; CounterFact (download, not redistributed; cite ROME); model licences (Qwen2.5 Apache-2.0, SmolLM2 Apache-2.0) with pinned revisions
requirements.txt          # pinned (from interp/requirements.txt + anything I3/I4 added)
src/  (or interp/)        # the code needed for I1, I2b, I3, I4, I4c, I4d, plus tests. Drop dead/experimental files (e.g. run_i2.py only if I2b/I3 import from it; keep what's imported).
vendor_imprint/           # with their LICENSE and SOURCE.txt
data/                     # probes_v2.jsonl, split_v2.json, probes.jsonl, split.json; scripts/get_counterfact.sh (download + sha256 check)
results/                  # results.json + small figures for i1, i2b, i3, i4 (NO caches; nothing > 10 MB; if i4 results.json is large, keep it if ≤ 10 MB, else gzip it)
docs/process/             # task briefs, producer reports, QC reports, PM acceptances, in chronological order, with an index.md explaining the agent roles
scripts/verify_results.py # CPU-only, < 1 min: recomputes EVERY number quoted in README.md from results/*.json (rates, CIs, McNemar, bootstraps) and prints PASS/FAIL per claim
scripts/reproduce.md      # exact commands to re-run each experiment from scratch, expected wall time on an Apple M4 16 GB, peak RAM, and which steps need which models
```

## Hygiene (hard requirements)

- **No personal or local data:** no home-directory paths, account names, email addresses, hostnames, tokens, or dotenv files.
  Replace absolute paths in copied docs with repo-relative ones or `<local path>`. Keep agent names
  (Claude, Grok, Codex) and roles; they're part of the story.
- No caches, model weights, CounterFact copy, `__pycache__`, `.DS_Store`.
- Code paths: no hard-coded absolute paths. Model loading via HF ids plus pinned revisions; cache via
  the standard HF cache.
- `pytest` (or the existing test scripts) runs green from a fresh clone, CPU-only, without models where
  possible (mark model-needing tests to skip when weights are absent).
- `python scripts/verify_results.py` passes from a fresh clone.

## Report

`docs/reports/I5-public-repo.md` in this worktree: tree, sizes, the hygiene grep output (showing zero
hits), verify output, test output, and anything you dropped or couldn't make portable. Commit in both
repos (the new repo: one clean initial commit). Status line at the top.
