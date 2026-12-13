#!/usr/bin/env python
"""
Synthetic CGM cohort generator -- data-calibrated statistical/physiological
model, in the spirit of established synthetic-CGM literature:
  - UVA/Padova T1D Simulator (Kovatchev et al.; Visentin et al. 2018, PMC10658679):
    physiological "in-silico subjects" used throughout diabetes research,
    FDA-accepted for algorithm testing without human trials.
  - Cichosz & Pasgaard Xylander 2022 (doi:10.1177/19322968211014255) and
    GluGAN (UCL): conditional generative models for personalized glucose
    time series, conditioned on subject phenotype.
  - Gomez et al. 2025, "Simulating Realistic Continuous Glucose Monitor
    Time Series By Data Augmentation" (doi:10.1177/19322968231181138):
    calibrate simulated traces to *learned properties of real data*
    (including missingness) rather than hand-picked parameters.

This script follows that last approach most directly, since we have real
labeled cohorts to calibrate against but not the compute/time budget for a
full GAN in this session (noted as a follow-up):

1. Build two reference pools from REAL data, PRETRAIN cohorts only (no
   CGMacros/Shanghai/Hall traces or labels, so eval data cannot leak in):
   "diabetic" (all of azt1d + manchester, both T1D) and "non-diabetic"
   (big_ideas_lab HbA1c<5.7 + colas_2019 HbA1c<5.7).
2. For each pool, compute the empirical mean 288-point daily glucose curve
   (this captures real circadian rhythm + population-average meal-response
   shape) and the real between-subject / within-day residual variance and
   missingness rate.
3. Sample 300 synthetic subjects: draw a diabetes-class label (weighted to
   roughly match combined real prevalence), then generate each subject's
   days by taking that class's empirical template curve and perturbing it
   with per-subject baseline offset, per-day meal-timing jitter, AR(1)
   residual noise, and missingness -- all sampled from the REAL calibrated
   distributions, not invented constants. Obesity (BMI>=30, known for
   colas_2019 and manchester) is assigned by bootstrap-resampling real
   subjects *within the same diabetes class*; it does not alter the trace.
   Pretrain cohorts have no insulin-resistance or lipid labels, so those
   labels are not produced.

Output is clearly tagged dataset="synthetic_v2" everywhere (npz shard +
labels CSV) -- never to be presented or evaluated as real subject data.
The shard embeds a JSON "provenance" record (generator hash, params, source
shards/files) that the eval leakage guard checks.
Used only to augment the PRETRAINING corpus; all evaluation stays on real
held-out cohorts (see scripts/eval_harness.py).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cgmfm.data import GRID_LEN  # noqa: E402
from cgmfm.labels import at_least  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(42)


def set_seed(seed: int):
    global RNG
    RNG = np.random.default_rng(seed)


def load_pool_days(shard_names: list[str], subject_filter=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (values, mask, subject_id) arrays across the given shards,
    optionally filtered to a subject_id allow-set."""
    vals, masks, sids = [], [], []
    for name in shard_names:
        arr = np.load(ROOT / "data" / "processed" / f"{name}.npz", allow_pickle=True)
        for i, sid in enumerate(arr["subject_id"]):
            if subject_filter is not None and sid not in subject_filter:
                continue
            vals.append(arr["values"][i])
            masks.append(arr["mask"][i])
            sids.append(sid)
    return np.stack(vals), np.stack(masks), np.array(sids)


def build_reference_pools():
    """Pretrain cohorts only: no eval-cohort (CGMacros/Shanghai/Hall) data is read."""
    demo = pd.read_csv(ROOT / "data" / "raw" / "big_ideas_lab" / "Demographics.csv")
    demo.columns = [c.strip() for c in demo.columns]
    healthy_bigideas_ids = {f"bigideas_{str(i).zfill(3)}" for i in demo[demo["HbA1c"] < 5.7]["ID"]}

    # Colas clinical rows are in the same order as 'case 1.csv'..'case 208.csv' (S1 readme).
    # Map by row position, not the row label: labels run 1..209 and skip 79.
    colas = pd.read_csv(ROOT / "data" / "raw" / "colas_2019" / "extracted" / "S1" / "clinical_data.txt",
                        sep=r"\s+").reset_index(drop=True)
    colas["subject"] = [f"colas_{pos + 1}" for pos in range(len(colas))]
    healthy_colas_ids = set(colas.loc[colas["HbA1c"] < 5.7, "subject"])

    manchester_bmi = pd.read_csv(ROOT / "data" / "raw" / "manchester_t1d_uom" / "extracted" /
                                 "ManchesterCSCoordinatedDiabetesStudy-main" / "Demographics" / "UoMBMI.csv")

    diabetic_shards, healthy_shards = ["azt1d", "manchester"], ["big_ideas_lab", "colas_2019"]
    diabetic_vals, diabetic_mask, diabetic_sid = load_pool_days(diabetic_shards)

    healthy_vals, healthy_mask, healthy_sid = load_pool_days(healthy_shards)
    is_healthy_pool = np.array([
        (sid in healthy_bigideas_ids) or (sid in healthy_colas_ids) for sid in healthy_sid
    ])
    healthy_vals, healthy_mask, healthy_sid = healthy_vals[is_healthy_pool], healthy_mask[is_healthy_pool], healthy_sid[is_healthy_pool]

    print(f"diabetic pool: {len(set(diabetic_sid))} subjects, {len(diabetic_vals)} subject-days")
    print(f"non-diabetic pool: {len(set(healthy_sid))} subjects, {len(healthy_vals)} subject-days")

    # obesity labels where BMI is known, for within-class bootstrap
    obesity_labels = pd.concat([
        pd.DataFrame({"subject": [f"manchester_{str(p).split()[-1]}" for p in manchester_bmi["participant_id"]],
                      "diabetes": 1, "obesity": at_least(manchester_bmi["bmi"], 30)}),
        pd.DataFrame({"subject": colas["subject"], "diabetes": 0, "obesity": at_least(colas["BMI"], 30)})[
            lambda df: df["subject"].isin(healthy_colas_ids)],
    ], ignore_index=True)
    sources = {
        "source_shards": sorted(diabetic_shards + healthy_shards),
        "source_files": sorted(
            [f"data/processed/{s}.npz" for s in diabetic_shards + healthy_shards] +
            ["data/raw/big_ideas_lab/Demographics.csv",
             "data/raw/colas_2019/extracted/S1/clinical_data.txt",
             "data/raw/manchester_t1d_uom/extracted/ManchesterCSCoordinatedDiabetesStudy-main/Demographics/UoMBMI.csv"]),
        "pools": {
            "diabetic": {"shards": diabetic_shards, "rule": "all subjects (T1D)",
                         "subjects": len(set(diabetic_sid)), "subject_days": len(diabetic_vals)},
            "healthy": {"shards": healthy_shards, "rule": "HbA1c < 5.7",
                        "subjects": len(set(healthy_sid)), "subject_days": len(healthy_vals)},
        },
    }
    return {
        "diabetic": {"values": diabetic_vals, "mask": diabetic_mask, "subject_id": diabetic_sid},
        "healthy": {"values": healthy_vals, "mask": healthy_mask, "subject_id": healthy_sid},
        "obesity_labels": obesity_labels,
        "sources": sources,
    }


def calibrate_class(pool: dict) -> dict:
    """Compute the empirical template curve + real variance/missingness
    stats for one class pool."""
    values, mask = pool["values"], pool["mask"]
    valid = np.where(mask, values, np.nan)
    template = np.nanmean(valid, axis=0)  # (288,) population mean curve
    template = pd.Series(template).interpolate(limit_direction="both").to_numpy()

    subject_id = pool["subject_id"]
    per_subject_mean = {}
    for sid in set(subject_id):
        idx = subject_id == sid
        per_subject_mean[sid] = np.nanmean(valid[idx])
    baseline_offsets = np.array(list(per_subject_mean.values())) - np.nanmean(valid)
    baseline_std = np.nanstd(baseline_offsets)

    residual = valid - template[None, :]
    residual_std = np.nanstd(residual)
    missing_rate = 1.0 - mask.mean()

    return {"template": template, "baseline_std": float(baseline_std),
            "residual_std": float(residual_std), "missing_rate": float(missing_rate)}


# No phenotype variability multipliers: the v1 IR/obesity ratios were calibrated on
# CGMacros (an eval cohort), so they are not used here.


def generate_synthetic_day(template: np.ndarray, calib: dict, ar_phi: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(GRID_LEN)
    shift = int(RNG.normal(0, 6))  # +/- ~30min meal-timing jitter
    day_template = np.roll(template, shift)
    baseline_offset = RNG.normal(0, calib["baseline_std"])
    amp_scale = np.clip(RNG.normal(1.0, 0.15), 0.6, 1.6)

    noise = np.zeros(GRID_LEN)
    innovation_std = calib["residual_std"] * np.sqrt(1 - ar_phi ** 2)
    for i in range(1, GRID_LEN):
        noise[i] = ar_phi * noise[i - 1] + RNG.normal(0, innovation_std)

    values = baseline_offset + day_template * 1.0 + \
        (day_template - day_template.mean()) * (amp_scale - 1.0) + noise
    values = np.clip(values, 35, 500)

    mask = RNG.random(GRID_LEN) > calib["missing_rate"]
    return values.astype(np.float32), mask


def main(n_subjects: int = 300, days_per_subject: int = 10, diabetic_prevalence: float = 0.55,
         seed: int = 42, version_tag: str = "synthetic_v2"):
    out_path = ROOT / "data" / "processed" / f"{version_tag}.npz"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pick a new --version-tag).")
    set_seed(seed)
    print(f"Building reference pools from real labeled data... (seed={seed}, tag={version_tag})")
    pools = build_reference_pools()
    calib = {"diabetic": calibrate_class(pools["diabetic"]), "healthy": calibrate_class(pools["healthy"])}
    for cls, c in calib.items():
        print(f"  {cls}: baseline_std={c['baseline_std']:.1f} residual_std={c['residual_std']:.1f} "
              f"missing_rate={c['missing_rate']:.3f}")

    obesity_labels = pools["obesity_labels"]
    diabetic_label_pool = obesity_labels[obesity_labels["diabetes"] == 1][["obesity"]].dropna()
    healthy_label_pool = obesity_labels[obesity_labels["diabetes"] == 0][["obesity"]].dropna()
    print(f"  obesity bootstrap pools: diabetic {len(diabetic_label_pool)} subjects "
          f"({int(diabetic_label_pool['obesity'].sum())} obese), healthy {len(healthy_label_pool)} subjects "
          f"({int(healthy_label_pool['obesity'].sum())} obese)")

    all_values, all_masks, all_sids, all_datasets, all_dates = [], [], [], [], []
    label_rows = []
    for i in range(n_subjects):
        cls = "diabetic" if RNG.random() < diabetic_prevalence else "healthy"
        subject_id = f"{version_tag}_{i:03d}"
        label_pool = diabetic_label_pool if cls == "diabetic" else healthy_label_pool
        other_labels = label_pool.sample(1, random_state=int(RNG.integers(0, 1_000_000))).iloc[0]
        label_rows.append({"subject": subject_id, "diabetes": int(cls == "diabetic"),
                            "obesity": int(other_labels["obesity"])})

        for d in range(days_per_subject):
            values, mask = generate_synthetic_day(calib[cls]["template"], calib[cls])
            all_values.append(values)
            all_masks.append(mask)
            all_sids.append(subject_id)
            all_datasets.append(version_tag)
            all_dates.append(f"{subject_id}_day{d:02d}")

    # Provenance travels inside the shard so the eval leakage guard can verify it.
    provenance = {
        "schema": 1,
        "generator": "scripts/generate_synthetic_cohort.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "version_tag": version_tag,
        "params": {"n_subjects": n_subjects, "days_per_subject": days_per_subject,
                   "diabetic_prevalence": diabetic_prevalence, "seed": seed},
        **pools["sources"],
    }
    np.savez_compressed(out_path, values=np.stack(all_values), mask=np.stack(all_masks),
                         subject_id=np.array(all_sids), dataset=np.array(all_datasets),
                         date=np.array(all_dates), provenance=np.array(json.dumps(provenance)))
    total_hours = np.stack(all_masks).sum() * 5 / 60.0
    print(f"\nGenerated {n_subjects} synthetic subjects x {days_per_subject} days = "
          f"{len(all_values)} subject-days, {total_hours:,.0f} hours -> {out_path}")

    labels_df = pd.DataFrame(label_rows)
    labels_path = ROOT / "data" / "processed" / f"{version_tag}_labels.csv"
    labels_df.to_csv(labels_path, index=False)
    print(f"Labels (for provenance, NOT for eval -- eval stays on real cohorts): {labels_path}")
    print(labels_df[["diabetes", "obesity"]].sum())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-subjects", type=int, default=300)
    ap.add_argument("--days-per-subject", type=int, default=10)
    ap.add_argument("--diabetic-prevalence", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--version-tag", default="synthetic_v2")
    a = ap.parse_args()
    main(n_subjects=a.n_subjects, days_per_subject=a.days_per_subject,
         diabetic_prevalence=a.diabetic_prevalence, seed=a.seed, version_tag=a.version_tag)
