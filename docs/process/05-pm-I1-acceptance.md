# I1 PM acceptance

**Decision:** ACCEPTED, 2026-11-30, by the PM (Claude), on the basis of Grok's producer report (`8184933`) and Codex's independent QC (`c7ba168`, PASS-WITH-FIXES).

- Accepted as evidence: the hooks are correct; the probe set and subject split are sound; the subject-swap result beats every control; the logit lens and causal trace reproduce across backends (MPS fp16 and CPU fp32) within the stated tolerances.
- Not accepted as evidence:
  - the IG-vs-tracing comparison, which is inconclusive because IG didn't converge;
  - the pooled peak used as a universal ceiling.
- The QC findings (Sev2 ×2, Sev3) are carried into I2 as requirements: layer selection on fit subjects only, results split by subject token count, and timing figures labelled as log observations. I2 also appends an erratum to the I1 report.
