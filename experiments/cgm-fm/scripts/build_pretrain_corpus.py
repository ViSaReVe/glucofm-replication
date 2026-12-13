#!/usr/bin/env python
"""
Convert downloaded raw CGM datasets (data/raw/<name>/...) into day-grid
.npz shards (data/processed/<name>.npz) consumable by
cgmfm.data.CGMDayDataset.

Each dataset needs its own small parser (raw formats vary wildly: Excel
with Chinese+English headers, gzipped CSV, PhysioNet CSV, etc.) that
extracts a per-subject (timestamp, glucose_mgdl) stream and hands it to
cgmfm.data.resample_to_grid. New datasets should follow the same
pattern as `parse_shanghai` below.

With --holdout-eval-cohorts, exclude every subject whose ID starts with an
evaluation prefix defined in cgmfm.cohorts (also used by eval_harness.py). Log each
excluded ID and its subject-day count, and write the remaining shards to
data/processed/pretrain_holdout/ so the original evaluation shards survive.
Train only on that directory's *.npz files when using this holdout option.
Without the flag, all parsed subjects are saved as before. This filters raw
cohort records only; it does not sanitize existing synthetic shards.

All selected datasets are parsed, filtered, and validated in memory before
any shard is written. A parsing, record-validation, or stale-shard failure
therefore leaves all existing outputs untouched. This uses memory for the
whole selected corpus; it is not a filesystem transaction against disk-write
errors or process interruption during the final write phase.

Known limitations: orphaned old shards (including datasets not selected in
this invocation) are not scanned or removed. An empty result does not
distinguish missing/invalid input from a cohort fully excluded by holdout;
both take the same skip/refuse-stale-shard path.

Usage:
  python scripts/build_pretrain_corpus.py --dataset shanghai
  python scripts/build_pretrain_corpus.py --dataset all
  python scripts/build_pretrain_corpus.py --dataset all --holdout-eval-cohorts
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cgmfm.cohorts import EVAL_SUBJECT_PREFIXES  # noqa: E402
from cgmfm.splits import SHANGHAI_SPLIT_PATH, load_split  # noqa: E402
from cgmfm.data import GRID_LEN, resample_to_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

SHANGHAI_FNAME_RE = re.compile(r"^(\d+)_(\d+)_(\d{8})\.xlsx?$")


def parse_shanghai() -> list[dict]:
    """Shanghai T1DM/T2DM (Figshare). One file per subject-visit, e.g.
    Shanghai_T2DM/2016_0_20201224.xls, columns include 'Date' and
    'CGM (mg / dl)' at ~15-min resolution. Subject id = the numeric
    prefix (stable across a subject's multiple visit files)."""
    base = RAW / "shanghai_t1dm_t2dm" / "extracted"
    if not base.is_dir():
        raise FileNotFoundError(f"Shanghai raw directory not found: {base}")
    files = [
        Path(fp) for fp in sorted(glob.glob(str(base / "**" / "Shanghai_T*DM" / "*.xls*"), recursive=True))
        if SHANGHAI_FNAME_RE.match(Path(fp).name)
    ]
    if not files:
        raise FileNotFoundError(f"No Shanghai visit .xls/.xlsx files found under {base}")

    subject_rows: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for fp in files:
        m = SHANGHAI_FNAME_RE.match(fp.name)
        subject_num, visit, _date = m.groups()
        cohort = "T1DM" if fp.parent.name == "Shanghai_T1DM" else "T2DM"
        subject_id = f"shanghai_{cohort}_{subject_num}"
        dataset = f"shanghai_{cohort.lower()}"
        try:
            df = pd.read_excel(fp)
        except ImportError:
            raise
        except Exception as e:
            print(f"  skip {fp.name}: {e}")
            continue
        cgm_col = next((c for c in df.columns if "CGM" in str(c)), None)
        date_col = next((c for c in df.columns if str(c).strip() == "Date"), None)
        if cgm_col is None or date_col is None:
            print(f"  skip {fp.name}: missing CGM/Date column ({df.columns.tolist()})")
            continue
        subject_rows.setdefault((subject_id, dataset), []).append(
            pd.DataFrame({"ts": df[date_col], "cgm": df[cgm_col]})
        )

    out = []
    for (subject_id, dataset), frames in subject_rows.items():
        combined = pd.concat(frames, ignore_index=True)
        records = resample_to_grid(combined["ts"], combined["cgm"])
        for r in records:
            r.subject_id = subject_id
            r.dataset = dataset
        out.extend(records)
    if not out:
        raise SystemExit(f"parse_shanghai produced 0 records from {len(files)} files under {base}")
    return out


def parse_big_ideas_lab() -> list[dict]:
    """BIG IDEAs Lab (PhysioNet). One folder per subject (001..016), each with
    Dexcom_XXX.csv containing mixed event types; keep only EGV (glucose) rows."""
    base = RAW / "big_ideas_lab"
    if not base.is_dir():
        raise FileNotFoundError(f"BIG IDEAs Lab raw directory not found: {base}")
    subject_files = [
        (sub_dir, sub_dir / f"Dexcom_{sub_dir.name}.csv")
        for sub_dir in sorted(base.glob("0*"))
        if sub_dir.is_dir() and (sub_dir / f"Dexcom_{sub_dir.name}.csv").is_file()
    ]
    if not subject_files:
        raise FileNotFoundError(f"No Dexcom_0*.csv files found under {base}")
    out = []
    for sub_dir, f in subject_files:
        subject_id = f"bigideas_{sub_dir.name}"
        df = pd.read_csv(f)
        df = df[df["Event Type"] == "EGV"]
        records = resample_to_grid(df["Timestamp (YYYY-MM-DDThh:mm:ss)"],
                                    pd.to_numeric(df["Glucose Value (mg/dL)"], errors="coerce"))
        for r in records:
            r.subject_id = subject_id
            r.dataset = "big_ideas_lab"
        out.extend(records)
    if not out:
        raise SystemExit(f"parse_big_ideas_lab produced 0 records from {len(subject_files)} files under {base}")
    return out


def parse_hall_2018() -> list[dict]:
    """Hall et al. 2018 'Glucotypes' (PLOS Biology S1/S10 data). Single
    tab-separated file, all 58 subjects, columns DisplayTime/GlucoseValue/
    subjectId."""
    f = RAW / "hall_2018" / "hall2018_s010_data"
    df = pd.read_csv(f, sep="\t")
    out = []
    for subject_id, sub_df in df.groupby("subjectId"):
        records = resample_to_grid(sub_df["DisplayTime"], pd.to_numeric(sub_df["GlucoseValue"], errors="coerce"))
        for r in records:
            r.subject_id = f"hall_{subject_id}"
            r.dataset = "hall_2018"
        out.extend(records)
    if not out:
        raise SystemExit(f"parse_hall_2018 produced 0 records from {f}")
    return out


def parse_colas_2019() -> list[dict]:
    """Colas et al. 2019 (PLOS ONE S1 File). One CSV per subject-day
    ('case NN.csv'), columns hora (HH:MM:SS time-of-day, no date) +
    glucemia (mg/dL). No date field, so each file is treated as its own
    single-day record using a synthetic date derived from the filename."""
    base = RAW / "colas_2019" / "extracted"
    if not base.is_dir():
        raise FileNotFoundError(f"Colas 2019 raw directory not found: {base}")
    files = [Path(f) for f in sorted(glob.glob(str(base / "**" / "case*.csv"), recursive=True))]
    if not files:
        raise FileNotFoundError(f"No case*.csv files found under {base}")
    out = []
    for f in files:
        subject_num = re.sub(r"\D", "", f.stem)  # "case  83" -> "83"
        subject_id = f"colas_{subject_num}"
        df = pd.read_csv(f)
        if "hora" not in df.columns or "glucemia" not in df.columns:
            continue
        # Each Colas CSV spans 24-48h with time-of-day ('hora') only; increment date on midnight rollover
        td = pd.to_timedelta(df["hora"].astype(str), errors="coerce")
        g = pd.to_numeric(df["glucemia"], errors="coerce")
        valid = td.notna() & g.notna()
        td, g = td[valid].reset_index(drop=True), g[valid].reset_index(drop=True)
        day_offset = (td.diff() < pd.Timedelta(0)).cumsum()
        fake_ts = pd.Timestamp("2000-01-01") + pd.to_timedelta(day_offset, unit="D") + td
        records = resample_to_grid(fake_ts, g)
        for r in records:
            r.subject_id = subject_id
            r.dataset = "colas_2019"
            r.date = f"{subject_id}_{r.date}"  # keep multiple subjects' "2000-01-01" distinct
        out.extend(records)
    if not out:
        raise SystemExit(f"parse_colas_2019 produced 0 records from {len(files)} files under {base}")
    return out


def parse_azt1d() -> list[dict]:
    """AZT1D (Mendeley). One folder per subject ('Subject N/Subject N.csv'),
    columns EventDateTime + CGM (mg/dL, Dexcom G6 Pro, 5-min)."""
    base = RAW / "azt1d" / "extracted" / "AZT1D 2025" / "CGM Records"
    if not base.is_dir():
        raise FileNotFoundError(f"AZT1D raw directory not found: {base}")
    subject_files = [
        (sub_dir, sub_dir / f"{sub_dir.name}.csv")
        for sub_dir in sorted(base.glob("Subject *"))
        if sub_dir.is_dir() and (sub_dir / f"{sub_dir.name}.csv").is_file()
    ]
    if not subject_files:
        raise FileNotFoundError(f"No 'Subject N/Subject N.csv' files found under {base}")
    out = []
    for sub_dir, f in subject_files:
        subject_id = f"azt1d_{sub_dir.name.replace(' ', '_')}"
        df = pd.read_csv(f)
        cgm_col = "CGM" if "CGM" in df.columns else "Readings (CGM / BGM)"
        records = resample_to_grid(df["EventDateTime"], pd.to_numeric(df[cgm_col], errors="coerce"))
        for r in records:
            r.subject_id = subject_id
            r.dataset = "azt1d"
        out.extend(records)
    if not out:
        raise SystemExit(f"parse_azt1d produced 0 records from {len(subject_files)} files under {base}")
    return out


def parse_manchester() -> list[dict]:
    """Manchester/T1D-UOM (Zenodo). One file per subject
    ('Glucose Data/UoMGlucoseNNNN.csv'), columns bg_ts (DD/MM/YYYY HH:MM) +
    value in **mmol/L** -- converted to mg/dL (x 18.0156)."""
    base = RAW / "manchester_t1d_uom" / "extracted"
    if not base.is_dir():
        raise FileNotFoundError(f"Manchester raw directory not found: {base}")
    files = sorted(base.glob("**/Glucose Data/UoMGlucose*.csv"))
    if not files:
        raise FileNotFoundError(f"No UoMGlucose*.csv files found under {base}")
    out = []
    for f in files:
        subject_num = re.sub(r"\D", "", f.stem.replace("UoMGlucose", ""))
        subject_id = f"manchester_{subject_num}"
        df = pd.read_csv(f)
        if "bg_ts" not in df.columns or "value" not in df.columns:
            continue
        ts = pd.to_datetime(df["bg_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
        mgdl = pd.to_numeric(df["value"], errors="coerce") * 18.0156
        records = resample_to_grid(ts, mgdl)
        for r in records:
            r.subject_id = subject_id
            r.dataset = "manchester_t1d_uom"
        out.extend(records)
    if not out:
        raise SystemExit(f"parse_manchester produced 0 records from {len(files)} files under {base}")
    return out


def parse_cgmacros() -> list[dict]:
    """CGMacros (PhysioNet). One folder per subject ('CGMacros-NNN/
    CGMacros-NNN.csv'), 1-min-resolution Timestamp + Dexcom GL (primary) /
    Libre GL (fallback where Dexcom is missing) -- this is also one of
    GlucoFM's 4 held-out EVAL cohorts (see bio.csv labels used by
    scripts/eval_harness.py). Use --holdout-eval-cohorts to exclude these
    subjects from pretraining; downstream CV alone does not prevent
    pretraining/evaluation subject overlap."""
    base = RAW / "cgmacros" / "extracted" / "CGMacros"
    if not base.is_dir():
        raise FileNotFoundError(f"CGMacros raw directory not found: {base}")
    subject_files = [
        (sub_dir, sub_dir / f"{sub_dir.name}.csv")
        for sub_dir in sorted(base.glob("CGMacros-*"))
        if sub_dir.is_dir() and (sub_dir / f"{sub_dir.name}.csv").is_file()
    ]
    if not subject_files:
        raise FileNotFoundError(f"No 'CGMacros-NNN/CGMacros-NNN.csv' files found under {base}")
    out = []
    for sub_dir, f in subject_files:
        subject_id = f"cgmacros_{sub_dir.name.split('-')[-1]}"
        df = pd.read_csv(f)
        glucose = df["Dexcom GL"].combine_first(df["Libre GL"])
        records = resample_to_grid(df["Timestamp"], pd.to_numeric(glucose, errors="coerce"))
        for r in records:
            r.subject_id = subject_id
            r.dataset = "cgmacros"
        out.extend(records)
    if not out:
        raise SystemExit(f"parse_cgmacros produced 0 records from {len(subject_files)} files under {base}")
    return out


def parse_shanghai_t2dm_pretrain() -> list[dict]:
    """Shanghai T2DM subjects on the pretrain side of the committed subject
    split (cgmfm.splits.SHANGHAI_SPLIT_PATH); the split's eval side and all
    T1DM subjects stay eval-only. Reuses parse_shanghai on the same raw files
    the eval shard came from, so subject IDs stay shanghai_T2DM_NNNN and the
    eval leakage guard compares like with like -- never rename them."""
    split = load_split(ROOT / SHANGHAI_SPLIT_PATH)
    keep = set(split["pretrain_ids"])
    out = [r for r in parse_shanghai() if r.subject_id in keep]
    missing = keep - {r.subject_id for r in out}
    if missing:
        raise SystemExit(f"parse_shanghai_t2dm_pretrain: {len(missing)} split pretrain subjects "
                         f"have no parsed days: {sorted(missing)[:5]}")
    for r in out:
        r.dataset = "shanghai_t2dm_pretrain"
    return out


def shanghai_split_provenance() -> dict:
    split = load_split(ROOT / SHANGHAI_SPLIT_PATH)
    return {"schema": 1, "source": "data/raw/shanghai_t1dm_t2dm/extracted via parse_shanghai",
            "split_file": SHANGHAI_SPLIT_PATH, "split_sha256": split["sha256"],
            "split_pretrain_subjects": len(split["pretrain_ids"])}


# Shards that embed a JSON "provenance" record (checked by the eval leakage guard).
SHARD_PROVENANCE = {"shanghai_t2dm_pretrain": shanghai_split_provenance}
# Built only when named with --dataset; "all" keeps its previous meaning.
EXPLICIT_ONLY = {"shanghai_t2dm_pretrain"}


PARSERS = {
    "shanghai": parse_shanghai,
    "shanghai_t2dm_pretrain": parse_shanghai_t2dm_pretrain,
    "big_ideas_lab": parse_big_ideas_lab,
    "hall_2018": parse_hall_2018,
    "colas_2019": parse_colas_2019,
    "azt1d": parse_azt1d,
    "manchester": parse_manchester,
    "cgmacros": parse_cgmacros,
    # TODO: uc_ht_t1dm is license-blocked. Companion paper is CC BY-NC-ND 4.0.
    # Do not build that parser for commercial use.
    # uci_diabetes (SMBG not true CGM -- low priority) remains unparsed.
}


def split_pretrain_allowlist() -> tuple[set[str], str | None]:
    """Eval-prefixed subject IDs the committed Shanghai split assigns to
    pretraining (empty when no split file exists yet), and the split's hash."""
    path = ROOT / SHANGHAI_SPLIT_PATH
    if not path.exists():
        return set(), None
    split = load_split(path)
    return set(split["pretrain_ids"]), split["sha256"]


def exclude_eval_subjects(name: str, records: list) -> list:
    """Remove all days for evaluation subjects and log every excluded ID.
    For the split-derived dataset only (shanghai_t2dm_pretrain), subjects on
    the Shanghai split's pretrain side are kept: by construction they are not
    evaluated in the split cohort, and the eval guard refuses to pair them with
    the unsplit 'shanghai' cohort. Every other dataset is filtered as before."""
    allowlist, split_sha = split_pretrain_allowlist() if name in SHARD_PROVENANCE else (set(), None)
    kept = []
    excluded = Counter()
    kept_by_split = Counter()
    for record in records:
        if record.subject_id in allowlist:
            kept_by_split[record.subject_id] += 1
            kept.append(record)
        elif record.subject_id.startswith(EVAL_SUBJECT_PREFIXES):
            excluded[record.subject_id] += 1
        else:
            kept.append(record)
    for subject_id, n_days in sorted(excluded.items()):
        print(f"[{name}] excluded subject_id={subject_id} subject_days={n_days}")
    if kept_by_split:
        print(f"[{name}] kept {len(kept_by_split)} subjects / {sum(kept_by_split.values())} subject-days "
              f"on the pretrain side of split {SHANGHAI_SPLIT_PATH} (sha256 {split_sha})")
    print(f"[{name}] eval holdout: excluded {len(excluded)} subjects / "
          f"{sum(excluded.values())} subject-days; kept {len(kept)} subject-days")
    return kept


def prepare_shard(name: str, records: list, output_dir: Path = PROCESSED,
                  *, holdout: bool = False) -> dict | None:
    """Validate and assemble arrays without creating or modifying output files."""
    out_path = output_dir / f"{name}.npz"
    if not records:
        if holdout and out_path.exists():
            raise SystemExit(f"Refusing to leave an existing shard at {out_path}: "
                             "no records remain after parsing/holdout. "
                             "Move the stale shard out of the holdout directory and rerun.")
        print(f"[{name}] no records to save, skipping shard")
        return
    key_counts = Counter((str(r.dataset), str(r.subject_id), str(r.date)) for r in records)
    dups = sorted(k for k, c in key_counts.items() if c > 1)
    if dups:
        sample = ", ".join(f"{d}/{s}/{dt} (x{key_counts[(d, s, dt)]})" for d, s, dt in dups[:5])
        raise SystemExit(f"[{name}] duplicate (dataset, subject_id, date) day records ({len(dups)} keys): {sample}")
    values = np.stack([r.values for r in records])
    mask = np.stack([r.mask for r in records])
    if values.shape != (len(records), GRID_LEN) or mask.shape != values.shape:
        raise SystemExit(f"[{name}] invalid day-grid shapes: "
                         f"values={values.shape}, mask={mask.shape}; "
                         f"expected ({len(records)}, {GRID_LEN})")
    subject_id = np.array([r.subject_id for r in records])
    dataset = np.array([r.dataset for r in records])
    date = np.array([r.date for r in records])
    n_subjects = len(set(subject_id.tolist()))
    total_hours = mask.sum() * 5 / 60.0
    return {
        "arrays": dict(values=values, mask=mask, subject_id=subject_id,
                       dataset=dataset, date=date),
        "summary": (f"[{name}] {len(records)} subject-days, {n_subjects} subjects, "
                    f"{total_hours:,.0f} observed hours -> {out_path}"),
    }


def save_shard(name: str, prepared: dict, output_dir: Path = PROCESSED) -> None:
    """Write a shard already validated by prepare_shard."""
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / f"{name}.npz", **prepared["arrays"])
    print(prepared["summary"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all", choices=["all"] + list(PARSERS.keys()))
    ap.add_argument("--holdout-eval-cohorts", action="store_true",
                    help=f"exclude subjects with prefixes {', '.join(EVAL_SUBJECT_PREFIXES)}; "
                         "log excluded IDs and write to data/processed/pretrain_holdout/")
    args = ap.parse_args()

    output_dir = PROCESSED / "pretrain_holdout" if args.holdout_eval_cohorts else PROCESSED
    targets = ([k for k in PARSERS if k not in EXPLICIT_ONLY] if args.dataset == "all"
               else [args.dataset])
    prepared_shards = {}
    for name in targets:
        print(f"=== building shard: {name} ===")
        records = PARSERS[name]()
        if args.holdout_eval_cohorts:
            records = exclude_eval_subjects(name, records)
        prepared = prepare_shard(name, records, output_dir, holdout=args.holdout_eval_cohorts)
        if prepared is not None:
            if name in SHARD_PROVENANCE:
                prepared["arrays"]["provenance"] = np.array(json.dumps(SHARD_PROVENANCE[name]()))
            prepared_shards[name] = prepared

    # No outputs are touched until every selected dataset passes preflight.
    for name, prepared in prepared_shards.items():
        save_shard(name, prepared, output_dir)


if __name__ == "__main__":
    main()
