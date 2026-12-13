# Plan: subject-level split of Shanghai T2DM into pretrain and eval

Status: **plan only.** Nothing built, no code changed, no split file written. The numbers below come from read-only checks and an in-memory simulation.

## 1. Why a split is needed

- The local download `data/raw/diabetes_dataset` is the same Shanghai T1DM/T2DM release the eval cohort was built from:
  - The same 109 T2DM and 16 T1DM file names as `data/raw/shanghai_t1dm_t2dm/extracted/`.
  - 107 of the 109 T2DM files have identical Date and CGM values. The two that differ are different-length versions of the same recordings: `2003_0_20210615.xlsx` (585 vs 669 rows) and `2029_0_20210526.xls` (833 vs 845).
- The Shanghai eval cohort (`data/processed/shanghai.npz`) is 112 subjects: 12 T1DM (1001-1012, 181 days) **and** 100 T2DM (2000-2099, 1,292 days). It is not T1DM-only.
- Parsing the download as a pretrain shard would therefore pretrain on the eval subjects' own CGM.
  - The leakage guard (`scripts/eval_harness.py`, `check_no_pretrain_overlap`) catches this only if the new shard keeps the `shanghai_T2DM_####` IDs.
  - Under any other ID prefix the leak would pass unseen: the case the guard's docstring warns about.

## 2. Split design (70/30)

- **Scope:** only T2DM subjects are split. All 12 T1DM subjects stay eval-only.
- **Eval:** 30 T2DM subjects. **Pretrain:** the other 70.
- **Allocation, deterministic and seeded:**
  1. All 4 obesity-positive T2DM subjects go to eval. They are the only obesity positives in the cohort; a proportional split would leave about 1 in eval, below the harness's 3-positive minimum (`eval_harness.py:391`), and the task would drop out.
  2. The remaining 26 eval slots are filled by stratified sampling over the joint (hypoglycemia, hyperlipidemia incl. unknown) label key, with largest-remainder allocation per stratum.
- **Labels are used only to allocate subjects.** Pretraining never sees labels.
- **Split file:** written once and committed, e.g. `research/splits/shanghai_t2dm_v1.json`. It holds the two ID lists, the seed, the procedure, and the SHA-256 of the label sheet used. Every later artifact refers to it by hash.

## 3. Effect on Shanghai task N

From an in-memory simulation of the procedure above over 200 sampling seeds. Counts are identical for every seed because the strata fix them.

| Task | Before: N / positives | After: N / positives | Positives that are T1DM |
|---|---|---|---|
| hypoglycemia | 112 / 18 | **42 / 13** | 10 of 13 (was 10 of 18) |
| hyperlipidemia | 95 / 50 (17 unknown) | **37 / 17** | 3 of 17 |
| obesity | 112 / 4 | **42 / 4** (k=4, as now) | 0 of 4 |

- Shanghai's cohort size becomes 42, in line with CGMacros (45) and Hall insulin resistance (42). Training folds become about 33-34 subjects.
- **Hypoglycemia becomes mostly a T1DM-vs-T2DM task:** 10 of 13 positives are T1DM. A probe could score well by recognizing T1D traces. This task's interpretation changes, and it should be read with that in mind or reported both with and without T1DM.
- **Obesity stays at 4 positives and k=4:** still the noisiest task, unchanged.
- **Days:** pretrain gains about 845-970 T2DM days (mean 903) from 70 subjects. The pretrain corpus grows from 3,057 to about 3,960 subject-days (+30%). Eval Shanghai keeps about 500-630 days.

## 4. Code and data changes it needs

All are for review before anything is built.

1. **Split generator** (new, `scripts/make_shanghai_split.py`): implements §2, writes the split JSON, and refuses to overwrite an existing version.
2. **Pretrain shard** (`scripts/build_pretrain_corpus.py`): new dataset `shanghai_t2dm_pretrain`.
   - It reuses `parse_shanghai` and keeps only T2DM subjects on the split's pretrain list.
   - Subject IDs stay `shanghai_T2DM_####`, so the ID guard compares like with like. Never rename them.
   - The shard embeds provenance: the split file path and hash, plus source files.
   - **Source:** build from the repo raw copy `data/raw/shanghai_t1dm_t2dm/extracted`, the files the eval shard came from (not tracked in git). The Downloads copy differs in 2 files; using it would put two versions of the study in play. If the Downloads copy is preferred, the eval shard should be rebuilt from it too.
3. **Eval cohort registry** (`src/cgmfm/cohorts.py`): add a new cohort `shanghai_split` with the same shard, plus an `include_subjects` list taken from the split's eval side (12 T1DM + 30 T2DM).
   - Keep the existing `shanghai` cohort unchanged, so all past results stay reproducible.
4. **Harness** (`scripts/eval_harness.py`):
   - `run_cohort` filters to `include_subjects` when the cohort defines it.
   - Run with `--cohorts cgmacros shanghai_split hall`. The 12-task table keeps 12 tasks.
5. **Holdout prefixes** (`EVAL_SUBJECT_PREFIXES`, used by `build_pretrain_corpus.py --holdout-eval-cohorts`): `shanghai_` currently excludes every Shanghai subject from pretraining.
   - For Shanghai it must become the explicit eval-ID list from the split file, otherwise the pretrain shard is dropped entirely.
   - Prefix rules stay for CGMacros and Hall.

## 5. Guard changes

- **ID overlap (exists):** with `shanghai_split`, eval IDs are the 42 allowlisted subjects and pass. With the old full `shanghai` cohort and a split-pretrained checkpoint, the 70 pretrain IDs overlap and the guard refuses: the right behavior, at no cost.
- **Split consistency (new):** a pretrain shard whose provenance names a Shanghai split is accepted only when the eval cohort's `include_subjects` comes from the same split file hash. This catches a pretrain shard from split v1 paired with an eval list from a v2 that moved subjects.
- **Split integrity (new):** at load time, assert that pretrain ∩ eval = ∅, that pretrain ∪ eval = all 100 T2DM IDs, and that no T1DM subject is on the pretrain list.

## 6. Re-baseline cost

1. **Eval-only, no training:**
   - Re-evaluate the three A3 checkpoints, which never saw Shanghai, on `cgmacros shanghai_split hall`, with probe seeds 0-9. That is the new A3 baseline; prior A3 numbers are not comparable once Shanghai shrinks to 42.
   - Also re-score the control on the same subjects.
2. **Training:** A3 config plus `shanghai_t2dm_pretrain`, at least 3 seeds, paired with 3 A3 runs on the same seeds (A3 seed 42 exists). About 8-12 minutes per run (MPS), plus eval.
3. **Report:** the paired delta on the 12-task mean and on the T2D-relevant tasks, against the spread across seeds and probe seeds.

## 7. Caveats

- **Same-site transfer.** Pretrain and eval T2DM subjects come from the same study, clinic, sensor and protocol. Subject separation keeps it honest, but a gain on `shanghai_split` partly measures in-distribution adaptation. The CGMacros and Hall tasks are the cleaner test of whether T2D pretraining generalizes.
- **"Biggest lever" is a hypothesis.** The T1D expansion (six-shard) was neutral against the same-seed control, and a T2D addition of about 900 days is modest next to it (BrisT1D alone added 3,656). What T2D adds is population coverage, not volume. This plan is the test of that.
- **Hypoglycemia shifts meaning** (§3), and the 42-subject Shanghai cohort raises probe noise on its three tasks.
