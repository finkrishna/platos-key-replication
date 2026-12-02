# Process record

The product owner directed the questions. Three agents did the work, and the files in this directory are the briefs and the write-ups, in the order the work happened.

- **Claude** (Anthropic) was the project manager. Claude wrote the task briefs and the acceptance notes.
- **Grok** (xAI) was the producer. Grok wrote the code, ran the experiments, and wrote the producer reports.
- **Codex** (OpenAI) was the independent reviewer. Codex re-derived results and tried to break them. QC reports for I1, I2, and I2b are here. The deep QC brief for I3 and I4 is here. That QC write-up itself was not in the source tree, so it is not in this package. The I4 producer report records the one failure that QC found in the wrong-subject control, and the rerun after the fix.

There is no PM acceptance note for I3 or I4 in the source tree. I4b, I4c, and I4d do not have separate producer reports. Their results are in the I4 report.

I6 and I7 are included after that package. Each one has its brief, the producer report, the QC brief, the QC report, and the PM acceptance. The I7c brief sits with the I7 report, which records the manifest and the corrected wrong-subject arm. Kernel addresses in those copies are written as a private Kaggle notebook, with the code under `kaggle/i7/`.

| # | File | Role |
| --- | --- | --- |
| 01 | `01-task-I1-inspection-harness.md` | Task brief |
| 02 | `02-report-I1-inspection-harness.md` | Producer report |
| 03 | `03-task-I1-QC.md` | QC brief |
| 04 | `04-report-I1-QC.md` | QC report |
| 05 | `05-pm-I1-acceptance.md` | PM acceptance |
| 06 | `06-task-I2-procrustes-swap.md` | Task brief |
| 07 | `07-report-I2-procrustes-swap.md` | Producer report |
| 08 | `08-task-I2-QC.md` | QC brief |
| 09 | `09-report-I2-QC.md` | QC report |
| 10 | `10-task-I2b-scaled-fit.md` | Task brief |
| 11 | `11-report-I2b-scaled-fit.md` | Producer report |
| 12 | `12-task-I2b-QC.md` | QC brief |
| 13 | `13-report-I2b-QC.md` | QC report |
| 14 | `14-pm-I2b-acceptance.md` | PM acceptance |
| 15 | `15-task-I3-sink-safe-baseline.md` | Task brief |
| 16 | `16-report-I3-sink-safe-baseline.md` | Producer report |
| 17 | `17-task-I34-QC-deep.md` | QC brief for I3 and I4 |
| 18 | `18-task-I4-imprint-identity.md` | Task brief |
| 19 | `19-task-I4b-smol-edit-fix.md` | Task brief |
| 20 | `20-task-I4c-split-hygiene.md` | Task brief |
| 21 | `21-task-I4d-controls-all-batches.md` | Task brief |
| 22 | `22-report-I4-imprint-identity.md` | Producer report, including I4b, I4c, and I4d |
| 23 | `23-task-I5-public-repo.md` | Task brief for this package |
| 24 | `24-report-I34-QC.md` | Independent deep QC report for I3 and I4 |
| 24a | `24a-report-P2-independent-QC.md` | Earlier independent comparison QC report |
| 24b | `24b-report-W0-independent-claim-audit.md` | Earlier independent claim audit |

Absolute paths in the original briefs have been replaced with `<repo>`, `<qc-worktree>`, or `<local path>`.

| 25 | `25-report-I5-QC.md` | Independent fresh-clone and article QC report |
| 26 | `26-task-I6-relation-swap.md` | Task brief |
| 27 | `27-report-I6-relation-swap.md` | Producer report |
| 28 | `28-task-I6-QC.md` | QC brief |
| 29 | `29-report-I6-QC.md` | QC report |
| 30 | `30-pm-I6-acceptance.md` | PM acceptance |
| 31 | `31-task-I7-scale-7b-kaggle.md` | Task brief |
| 32 | `32-task-I7c-manifest-and-wrongsubj.md` | Task brief for the manifest and the wrong-subject fix |
| 33 | `33-report-I7-scale-7b-kaggle.md` | Producer report, including I7c |
| 34 | `34-task-I7-QC.md` | QC brief |
| 35 | `35-report-I7-QC.md` | QC report |
| 36 | `36-pm-I7-acceptance.md` | PM acceptance |
| 37 | `37-task-I8-public-repo-update.md` | Task brief for this update |
