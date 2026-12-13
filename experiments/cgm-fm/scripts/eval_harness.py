#!/usr/bin/env python
"""
CGM-FM downstream eval harness -- subject-disjoint linear probing, mirroring
GlucoFM's protocol (research/papers/glucofm_paper_notes.md section 6): freeze
the pretrained encoder, mean-pool per-subject embeddings, train a linear
(logistic regression) probe per phenotype task, report PR-AUC (average
precision) via k-fold subject-disjoint cross-validation.

First cohort wired up: CGMacros (one of GlucoFM's own 4 eval cohorts) using
its bio.csv labs to derive 4 phenotype tasks. CGMacros subjects were NOT
included in baseline_v0's pretraining corpus (see research/scoreboard.md), so this is
a genuine held-out evaluation, not train/test leakage.

Usage:
  python scripts/eval_harness.py --checkpoint models/checkpoints/baseline_v0/best.pt \
      --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas.npz ...
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cgmfm.cohorts import EVAL_COHORTS  # noqa: E402
from cgmfm.splits import load_split  # noqa: E402
from cgmfm.model import GlucoFMStyleJEPA  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# Label convention: 1.0 / 0.0 / NaN. NaN = label unknown (missing lab value,
# unrecognised category); run_cohort drops those subjects per task and counts
# them, instead of NaN silently failing a comparison and landing in class 0.

def _at_least(x: pd.Series, threshold: float) -> pd.Series:
    """1/0 threshold label; NaN where the value is missing."""
    x = pd.to_numeric(x, errors="coerce")
    return (x >= threshold).astype(float).where(x.notna())


def _any_of(*labels: pd.Series) -> pd.Series:
    """OR of 1/0/NaN labels: 1 if any criterion is met, 0 only if every
    criterion is known and unmet, NaN otherwise (e.g. TG missing, LDL normal)."""
    df = pd.concat(labels, axis=1)
    out = pd.Series(np.nan, index=df.index)
    out[df.notna().all(axis=1)] = 0.0
    out[(df == 1).any(axis=1)] = 1.0
    return out


def _category(x: pd.Series, mapping: dict[str, int]) -> pd.Series:
    """Map stripped/lower-cased strings to 1/0; anything unmapped (incl. NaN) -> NaN."""
    return x.astype("string").str.strip().str.lower().map(mapping).astype(float)


def load_cgmacros_labels() -> pd.DataFrame:
    bio = pd.read_csv(ROOT / "data" / "raw" / "cgmacros" / "extracted" / "CGMacros" / "bio.csv")
    bio.columns = [c.strip() for c in bio.columns]
    homa_ir = (pd.to_numeric(bio["Insulin"], errors="coerce")
               * pd.to_numeric(bio["Fasting GLU - PDL (Lab)"], errors="coerce") / 405.0)
    labels = pd.DataFrame({
        "subject": bio["subject"].apply(lambda x: f"cgmacros_{int(x):03d}"),
        "diabetes": _at_least(bio["A1c PDL (Lab)"], 6.5),
        "insulin_resistance": _at_least(homa_ir, 2.5),
        "hyperlipidemia": _any_of(_at_least(bio["Triglycerides"], 150), _at_least(bio["LDL (Cal)"], 130)),
        "obesity": _at_least(bio["BMI"], 30),
    })
    return labels


def load_shanghai_labels() -> pd.DataFrame:
    """Shanghai T1DM+T2DM summary sheets. Per-visit rows -- collapse to one
    row per patient (first visit) since labels are near-constant per patient
    across visits. Units are mmol/L (lipids) -- clinical thresholds applied
    directly in those units, not converted to mg/dL."""
    import glob as _glob
    frames = []
    for pattern in ["Shanghai_T1DM_Summary.xlsx", "Shanghai_T2DM_Summary.xlsx"]:
        matches = _glob.glob(str(ROOT / "data" / "raw" / "shanghai_t1dm_t2dm" / "extracted" / "**" / pattern),
                              recursive=True)
        if not matches:
            continue
        cohort = "T1DM" if "T1DM" in pattern else "T2DM"
        df = pd.read_excel(matches[0])
        df["subject"] = "shanghai_" + cohort + "_" + df["Patient Number"].str.split("_").str[0]
        df = df.drop_duplicates(subset="subject", keep="first")
        frames.append(pd.DataFrame({
            "subject": df["subject"],
            "hypoglycemia": _category(df["Hypoglycemia (yes/no)"], {"yes": 1, "no": 0}),
            "hyperlipidemia": _any_of(_at_least(df["Triglyceride (mmol/L)"], 1.7),
                                      _at_least(df["Low-Density Lipoprotein Cholesterol (mmol/L)"], 3.4)),
            "obesity": _at_least(df["BMI (kg/m2)"], 30),
        }))
    # dropna only on subject: a missing label drops the subject from that task, not all tasks
    return pd.concat(frames, ignore_index=True).dropna(subset=["subject"])


def load_hall_labels() -> pd.DataFrame:
    """Hall et al. 2018 PLOS Biology S5 Data (SQLite, downloaded 2026-09-15 from
    doi.org/10.1371/journal.pbio.2005143.s014) -- real clinical labels, not
    threshold proxies: `diagnosis` (ADA non-diabetic/pre-diabetic/diabetic),
    `glucotype` (the paper's own severe/moderate/low classification -- this IS
    GlucoFM's named "Hall-Glucotype" eval cell), and `SSPG` (steady-state
    plasma glucose -- the gold-standard insulin-resistance measure GlucoFM's
    own paper cites as an alternative to HOMA-IR). Lipids already in mg/dL."""
    import sqlite3
    con = sqlite3.connect(ROOT / "data" / "raw" / "hall_2018" / "s014_glucotype_clinical.sqlite")
    df = pd.read_sql("SELECT * FROM clinical", con)
    con.close()
    return pd.DataFrame({
        "subject": "hall_" + df["userID"],
        # GlucoFM's "Hall-Diabetes": non-diabetic vs. at-risk (pre-diabetic+diabetic) --
        # diabetic-only alone is just 5 positives, too few for a stable probe.
        "diabetes": _category(df["diagnosis"], {"non-diabetic": 0, "pre-diabetic": 1, "diabetic": 1}),
        "glucotype_severe": _category(df["glucotype"], {"severe": 1, "moderate": 0, "low": 0}),
        "insulin_resistance": _at_least(df["SSPG"], 120),
        "hyperlipidemia": _any_of(_at_least(df["Trg"], 150), _at_least(df["LDL"], 130)),
        "obesity": _at_least(df["BMI"], 30),
    }).dropna(subset=["subject"])


def embed_subjects(model: GlucoFMStyleJEPA, shard_path: Path, device) -> pd.DataFrame:
    arr = np.load(shard_path, allow_pickle=True)
    values, mask, subject_id = arr["values"], arr["mask"], arr["subject_id"]
    values_norm = np.where(mask, (values - 120.0) / 40.0, 0.0)

    embeddings = {}
    counts = {}
    batch = 256
    with torch.no_grad():
        for i in range(0, len(values_norm), batch):
            v = torch.from_numpy(values_norm[i:i + batch]).float().to(device)
            m = torch.from_numpy(mask[i:i + batch]).bool().to(device)
            emb = model.encode(v, m).cpu().numpy()
            for j, sid in enumerate(subject_id[i:i + batch]):
                embeddings.setdefault(sid, np.zeros_like(emb[j]))
                embeddings[sid] += emb[j]
                counts[sid] = counts.get(sid, 0) + 1
    rows = []
    for sid, vec in embeddings.items():
        vec = vec / counts[sid]
        rows.append({"subject": str(sid), "embedding": vec, "n_days": counts[sid]})
    return pd.DataFrame(rows)


def handcrafted_features(shard_path: Path) -> pd.DataFrame:
    """Control baseline: trivial summary statistics of the raw glucose trace
    (no learned representation at all) -- mean, std, coefficient of
    variation, %time hypo/in-range/hyper. If the learned embedding can't
    beat this, it isn't adding value over what any clinician's spreadsheet
    already computes."""
    arr = np.load(shard_path, allow_pickle=True)
    values, mask, subject_id = arr["values"], arr["mask"], arr["subject_id"]
    rows = {}
    for i, sid in enumerate(subject_id):
        v = values[i][mask[i]]
        if len(v) == 0:
            continue
        rows.setdefault(sid, []).append(v)
    out = []
    for sid, day_list in rows.items():
        v = np.concatenate(day_list)
        mean, std = v.mean(), v.std()
        feat = [mean, std, std / max(mean, 1e-3),
                (v < 70).mean(), ((v >= 70) & (v <= 180)).mean(), (v > 180).mean()]
        out.append({"subject": str(sid), "embedding": np.array(feat)})
    return pd.DataFrame(out)


def probe_task(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 0):
    if y.sum() < n_splits or (len(y) - y.sum()) < n_splits:
        n_splits = max(2, min(y.sum(), len(y) - y.sum()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for train_idx, test_idx in skf.split(X, y):
        scaler = StandardScaler().fit(X[train_idx])
        X_train, X_test = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(X_train, y[train_idx])
        prob = clf.predict_proba(X_test)[:, 1]
        scores.append(float(average_precision_score(y[test_idx], prob)))
    return float(np.mean(scores)), float(np.std(scores)), n_splits, scores


COHORTS = {
    "cgmacros": {
        **EVAL_COHORTS["cgmacros"],
        "labels": load_cgmacros_labels,
        "tasks": ["diabetes", "insulin_resistance", "hyperlipidemia", "obesity"],
    },
    "shanghai": {
        **EVAL_COHORTS["shanghai"],
        "labels": load_shanghai_labels,
        "tasks": ["hypoglycemia", "hyperlipidemia", "obesity"],
    },
    "hall": {
        **EVAL_COHORTS["hall"],
        "labels": load_hall_labels,
        "tasks": ["diabetes", "glucotype_severe", "insulin_resistance", "hyperlipidemia", "obesity"],
    },
    # "shanghai" restricted to the subject split's eval side (see cgmfm.splits).
    "shanghai_split": {
        **EVAL_COHORTS["shanghai_split"],
        "labels": load_shanghai_labels,
        "tasks": ["hypoglycemia", "hyperlipidemia", "obesity"],
    },
}
# The standard 12-task table; cohorts added later must be requested explicitly.
DEFAULT_COHORTS = ["cgmacros", "shanghai", "hall"]


def cohort_eval_ids(cfg: dict) -> set[str] | None:
    """Subject IDs a split cohort is evaluated on; None for an unsplit cohort."""
    return set(load_split(ROOT / cfg["split"])["eval_ids"]) if "split" in cfg else None


def _repo_path(pat: str) -> Path:
    """Pattern/path anchored at repo root unless absolute; never requires existence."""
    return Path(pat) if Path(pat).is_absolute() else ROOT / pat


def expand_shard_globs(patterns: list[str], warn_label: str | None = None) -> list[Path]:
    """Globs resolved relative to repo root unless absolute. With warn_label,
    warns for each individual pattern that matches zero files."""
    out = set()
    for pat in patterns:
        matches = glob.glob(str(_repo_path(pat)))
        if not matches and warn_label:
            print(f"WARNING: {warn_label} pattern '{pat}' matched 0 files")
        out.update(Path(p).resolve() for p in matches)
    return sorted(out)


def synthetic_provenance_problem(path: Path, real_stems: set[str], eval_stems: set[str]) -> str | None:
    """None if the synthetic shard's embedded provenance lists only real pretrain
    shards present in this check and no eval-cohort source; else the reason."""
    arr = np.load(path, allow_pickle=True)
    if "provenance" not in arr.files:
        return "no provenance record (treated as eval-derived)"
    try:
        prov = json.loads(str(arr["provenance"]))
    except (TypeError, ValueError):
        return "unreadable provenance record"
    sources, files = prov.get("source_shards"), prov.get("source_files")
    for key, val in (("source_shards", sources), ("source_files", files)):
        if not isinstance(val, list) or not val or not all(isinstance(s, str) and s.strip() for s in val):
            return f"provenance has no valid {key}"
    from_eval = sorted(set(sources) & eval_stems)
    if from_eval:
        return f"sources include eval cohort shard(s) {from_eval}"
    unchecked = sorted(set(sources) - real_stems)
    if unchecked:
        return f"sources {unchecked} are not among the real --pretrain-shards checked here"
    eval_files = sorted(f for f in files if any(part.startswith(stem) for part in Path(f).parts for stem in eval_stems))
    if eval_files:
        return f"source files reference eval cohort data: {eval_files}"
    return None


def check_no_pretrain_overlap(pretrain_patterns: list[str], cohort_names: list[str],
                              allow_derived_synthetic: bool = False) -> list[Path]:
    """Leakage guard: no eval subject may appear in any pretraining shard.
    Checks every subject in each eval shard (superset of the ones that end up
    scored). Exits non-zero and lists every overlapping id if any are found.

    Also refuses synthetic_* shards unless their embedded provenance record
    shows they were generated only from real pretrain shards checked in this
    same call (and from no eval cohort). synthetic_v1 has no record: it was
    calibrated on CGMacros/Shanghai eval traces and CGMacros labels, so eval
    data would leak in under fresh ids an id check cannot see.

    For a split cohort (one with a "split" entry), only the split's eval
    subjects count as eval subjects, and every pretrain shard holding subjects
    with that cohort's prefix must carry provenance naming the same split file
    hash; a shard built from another split, or with no split record, is
    refused."""
    shard_paths = expand_shard_globs(pretrain_patterns, warn_label="--pretrain-shards")
    if not shard_paths:
        raise SystemExit(f"--pretrain-shards matched no files: {pretrain_patterns}")
    pretrain_ids: dict[str, set[str]] = {}
    synthetic_shards: dict[str, Path] = {}
    shard_split_sha: dict[str, str | None] = {}
    shard_prefix_ids: dict[str, set[str]] = {}
    for p in shard_paths:
        arr = np.load(p, allow_pickle=True)
        sids = arr["subject_id"]
        if len(sids) == 0:
            print(f"WARNING: pretrain shard {p.name} has an empty subject_id array")
        if "synthetic_" in p.name:
            synthetic_shards[p.name] = p
        if "provenance" in arr.files:
            try:
                shard_split_sha[p.name] = json.loads(str(arr["provenance"])).get("split_sha256")
            except (TypeError, ValueError):
                shard_split_sha[p.name] = None
        shard_prefix_ids[p.name] = {str(s) for s in sids}
        for sid in sids:
            pretrain_ids.setdefault(str(sid), set()).add(p.name)
            if str(sid).startswith("synthetic_"):
                synthetic_shards[p.name] = p

    overlaps = []
    split_problems = []
    for name in cohort_names:
        cfg = COHORTS[name]
        eval_ids = {str(s) for s in np.load(ROOT / cfg["shard"], allow_pickle=True)["subject_id"]}
        if "split" in cfg:
            split = load_split(ROOT / cfg["split"])  # raises on a missing or inconsistent split file
            eval_ids &= set(split["eval_ids"])
            for shard_name, ids in shard_prefix_ids.items():
                if not any(s.startswith(cfg["subject_prefix"]) for s in ids):
                    continue
                if shard_split_sha.get(shard_name) != split["sha256"]:
                    split_problems.append(
                        (name, shard_name, shard_split_sha.get(shard_name), split["sha256"]))
        if not eval_ids:
            print(f"WARNING: eval shard for cohort '{name}' has an empty subject_id array; "
                  "overlap check is vacuous for it")
        for sid in sorted(eval_ids.intersection(pretrain_ids)):
            overlaps.append((name, sid, sorted(pretrain_ids[sid])))
    if split_problems:
        print("\nSPLIT MISMATCH: pretrain shard(s) with split-cohort subjects not built from the "
              "split being evaluated:", file=sys.stderr)
        for name, shard_name, got, want in split_problems:
            print(f"  [{name}] {shard_name}: shard split sha256 {got}, eval split sha256 {want}",
                  file=sys.stderr)

    # Report every problem before exiting, so one failure never hides another.
    if overlaps:
        print(f"\nLEAKAGE: {len(overlaps)} eval subject(s) also present in pretraining shards:",
              file=sys.stderr)
        for name, sid, shards in overlaps:
            print(f"  [{name}] {sid}  <- {', '.join(shards)}", file=sys.stderr)
    real_stems = {p.stem for p in shard_paths if p.name not in synthetic_shards}
    eval_stems = {Path(cfg["shard"]).stem for cfg in COHORTS.values()}
    synthetic_problems = {}
    for name, p in sorted(synthetic_shards.items()):
        problem = synthetic_provenance_problem(p, real_stems, eval_stems)
        if problem:
            synthetic_problems[name] = problem
        else:
            print(f"Synthetic shard {name}: provenance OK, generated only from pretrain shards checked here.")
    synthetic_list = ", ".join(sorted(synthetic_problems))
    refuse_synthetic = bool(synthetic_problems) and not allow_derived_synthetic
    if refuse_synthetic:
        print("\nDERIVED-DATA LEAKAGE: synthetic shard(s) without clean pretrain-only provenance:",
              file=sys.stderr)
        for name, problem in synthetic_problems.items():
            print(f"  {name}: {problem}", file=sys.stderr)
        print("Pass --allow-derived-synthetic to evaluate anyway (result must be reported as such).",
              file=sys.stderr)
    elif synthetic_problems:
        print(f"WARNING: --allow-derived-synthetic set; pretraining includes possibly eval-derived synthetic "
              f"shard(s) {synthetic_list}. Scores are NOT a clean held-out evaluation.")
    if overlaps or refuse_synthetic or split_problems:
        raise SystemExit(1)
    print(f"Leakage check passed: 0 overlap between {len(cohort_names)} eval cohort(s) and "
          f"{len(pretrain_ids)} subjects in {len(shard_paths)} pretrain shard(s)")
    return shard_paths


def warn_on_ckpt_shard_mismatch(ckpt: dict, shard_paths: list[Path]) -> None:
    """Cross-check --pretrain-shards against what the checkpoint says it was
    trained on. Warning only: ckpt globs were relative to the training cwd,
    resolved here relative to repo root. Literal recorded paths are compared
    by path even if the file no longer exists, so a deleted shard still shows
    up as a mismatch."""
    ckpt_args = ckpt.get("args") or {}
    if ckpt_args.get("synthetic"):
        print("WARNING: checkpoint was trained with --synthetic (smoke-test data), not real shards.")
    if "shards" not in ckpt_args:
        print("WARNING: checkpoint has no recorded args['shards']; cannot cross-check --pretrain-shards.")
        return
    recorded = set()
    for pat in ckpt_args["shards"]:
        if glob.has_magic(pat):
            matches = expand_shard_globs([pat])
            if not matches:
                print(f"WARNING: checkpoint's recorded shard pattern '{pat}' matches 0 files today; "
                      "cannot verify what it covered")
            recorded.update(matches)
        else:
            recorded.add(_repo_path(pat).resolve())  # resolve() does not require existence
    given = set(shard_paths)
    if recorded != given:
        print(f"WARNING: --pretrain-shards differs from checkpoint's recorded shards {ckpt_args['shards']}")
        for p in sorted(recorded - given):
            missing = "" if p.exists() else "  (missing on disk)"
            print(f"  in checkpoint, not passed: {p.name}{missing}")
        for p in sorted(given - recorded):
            print(f"  passed, not in checkpoint: {p.name}")


def align_cohort_frames(emb_df: pd.DataFrame, hc_df: pd.DataFrame, labels: pd.DataFrame,
                        cohort_name: str) -> pd.DataFrame:
    """Inner-join model embeddings, handcrafted features, and labels on 'subject'
    into a single DataFrame, logging any subject IDs dropped by the join."""
    df = (emb_df.rename(columns={"embedding": "model_embedding"})
          .merge(hc_df.rename(columns={"embedding": "hc_embedding"}),
                 on="subject", how="inner", validate="one_to_one")
          .merge(labels, on="subject", how="inner", validate="one_to_one"))
    all_ids = set(emb_df["subject"]) | set(hc_df["subject"]) | set(labels["subject"])
    dropped_ids = sorted(all_ids - set(df["subject"]))
    print(f"\n=== cohort: {cohort_name} ({len(df)} subjects with embeddings+labels) ===")
    if dropped_ids:
        print(f"  [{cohort_name}] join dropped {len(dropped_ids)} subject(s): {', '.join(dropped_ids)}")
    if df.empty:
        raise ValueError(f"Cohort '{cohort_name}' has 0 aligned subjects after joining embeddings, control, and labels")
    return df


def run_cohort(model, device, cohort_name: str, cfg: dict, seed: int = 0) -> list[dict]:
    shard_path = ROOT / cfg["shard"]
    emb_df = embed_subjects(model, shard_path, device)
    hc_df = handcrafted_features(shard_path)
    labels = cfg["labels"]()
    df = align_cohort_frames(emb_df, hc_df, labels, cohort_name)
    split_ids = cohort_eval_ids(cfg)
    if split_ids is not None:
        missing = split_ids - set(df["subject"])
        df = df[df["subject"].isin(split_ids)].reset_index(drop=True)
        print(f"  [{cohort_name}] split filter: {len(df)} eval subjects kept"
              + (f"; {len(missing)} split eval subjects not in the aligned frame: {sorted(missing)[:5]}"
                 if missing else ""))

    X = np.stack(df["model_embedding"].values)
    X_hc = np.stack(df["hc_embedding"].values)
    results = []
    for task in cfg["tasks"]:
        keep = df[task].notna().values
        n_dropped = int((~keep).sum())
        y = df.loc[keep, task].astype(int).values
        if y.sum() < 3 or (len(y) - y.sum()) < 3:
            print(f"  {task:22s} skipped -- too few positives/negatives ({int(y.sum())}/{len(y)}), "
                  f"dropped={n_dropped} missing-label")
            continue
        mean_ap, std_ap, k, fold_scores = probe_task(X[keep], y, seed=seed)
        hc_mean, hc_std, _, hc_fold_scores = probe_task(X_hc[keep], y, seed=seed)
        prev_ap = float(y.mean())
        fold_str = "[" + ", ".join(f"{s:.3f}" for s in fold_scores) + "]"
        hc_fold_str = "[" + ", ".join(f"{s:.3f}" for s in hc_fold_scores) + "]"
        results.append({"cohort": cohort_name, "task": task, "n": len(y), "n_pos": int(y.sum()),
                         "n_dropped": n_dropped, "prevalence": prev_ap,
                         "pr_auc_mean": mean_ap, "pr_auc_std": std_ap, "k_folds": int(k),
                         "fold_scores": fold_scores,
                         "handcrafted_pr_auc": hc_mean, "handcrafted_pr_auc_std": hc_std,
                         "handcrafted_fold_scores": hc_fold_scores})
        beats_hc = "beats" if mean_ap > hc_mean else "does NOT beat"
        print(f"  {task:22s} n={len(y):3d} pos={int(y.sum()):3d} dropped={n_dropped:3d}  "
              f"PR-AUC = {mean_ap:.3f} +/- {std_ap:.3f}  ({k}-fold: {fold_str})  "
              f"| control: {hc_mean:.3f} ({hc_fold_str})  | prevalence: {prev_ap:.3f}  [{beats_hc} control]")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/checkpoints/baseline_v0/best.pt")
    ap.add_argument("--cohorts", nargs="*", default=DEFAULT_COHORTS, choices=list(COHORTS.keys()))
    ap.add_argument("--out", default="research/notes/eval_results.md")
    ap.add_argument("--json-out", default=None, help="optional full-precision task/fold results")
    ap.add_argument("--append", action="store_true",
                    help="append report to --out instead of overwriting")
    ap.add_argument("--seed", type=int, default=0,
                    help="StratifiedKFold random_state seed (default: 0)")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None,
                    help="explicit device; default selects CUDA if available, otherwise CPU")
    ap.add_argument("--pretrain-shards", nargs="+", required=True,
                    help="glob(s) of the .npz shards the checkpoint was pretrained on "
                         "(relative to repo root); eval aborts if any eval subject appears in them")
    ap.add_argument("--allow-derived-synthetic", action="store_true",
                    help="permit synthetic_* pretrain shards (generated from eval-cohort data)")
    args = ap.parse_args()

    pretrain_shard_paths = check_no_pretrain_overlap(args.pretrain_shards, args.cohorts,
                                                     args.allow_derived_synthetic)
    shard_rel_paths = [str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
                       for p in pretrain_shard_paths]

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(ROOT / args.checkpoint, map_location=device, weights_only=False)
    model = GlucoFMStyleJEPA(**ckpt.get("model_config", {})).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint '{args.checkpoint}' from epoch {ckpt['epoch']}, "
          f"seed={args.seed}, device={device}")
    print(f"Pretrain shards ({len(shard_rel_paths)}): {', '.join(shard_rel_paths)}")
    warn_on_ckpt_shard_mismatch(ckpt, pretrain_shard_paths)

    all_results = []
    for name in args.cohorts:
        all_results.extend(run_cohort(model, device, name, COHORTS[name], seed=args.seed))

    avg = np.mean([r["pr_auc_mean"] for r in all_results])
    avg_hc = np.mean([r["handcrafted_pr_auc"] for r in all_results])
    avg_prev = np.mean([r["prevalence"] for r in all_results])
    n_beats = sum(1 for r in all_results if r["pr_auc_mean"] > r["handcrafted_pr_auc"])
    print(f"\nOverall task-averaged PR-AUC (CGM-FM, {len(all_results)} tasks across "
          f"{len(args.cohorts)} cohorts): {avg:.3f}")
    print(f"Overall task-averaged PR-AUC (handcrafted-stats control): {avg_hc:.3f}")
    print(f"Overall task-averaged PR-AUC (prevalence baseline): {avg_prev:.3f}")
    print(f"Beats control on {n_beats}/{len(all_results)} tasks")
    print("GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged): 58.8")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    needs_sep = args.append and out_path.exists() and out_path.stat().st_size > 0
    with open(out_path, mode) as f:
        if needs_sep:
            f.write("\n---\n\n")
        f.write(f"# CGM-FM eval results -- checkpoint `{args.checkpoint}` (epoch {ckpt['epoch']})\n\n")
        f.write(f"- **Checkpoint:** `{args.checkpoint}` (epoch {ckpt['epoch']})\n")
        f.write(f"- **Seed:** `{args.seed}`\n")
        f.write(f"- **Pretrain shards ({len(shard_rel_paths)}):** "
                f"{', '.join(f'`{s}`' for s in shard_rel_paths)}\n\n")
        f.write("Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "
                "\"Control\" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), "
                "no learned representation -- a floor the embedding must clear to demonstrate value. "
                "\"Prevalence\" = positive-class prevalence (chance-level AP reference).\n\n")
        f.write("| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in all_results:
            beats = "yes" if r["pr_auc_mean"] > r["handcrafted_pr_auc"] else "no"
            fold_str = "[" + ", ".join(f"{s:.3f}" for s in r["fold_scores"]) + "]"
            hc_fold_str = "[" + ", ".join(f"{s:.3f}" for s in r["handcrafted_fold_scores"]) + "]"
            f.write(f"| {r['cohort']} | {r['task']} | {r['n']} | {r['n_pos']} | {r['n_dropped']} | "
                     f"{r['prevalence']:.3f} | "
                     f"{r['pr_auc_mean']:.3f} +/- {r['pr_auc_std']:.3f} | "
                     f"{r['handcrafted_pr_auc']:.3f} +/- {r['handcrafted_pr_auc_std']:.3f} | "
                     f"{beats} | {r['k_folds']} | {fold_str} | {hc_fold_str} |\n")
        f.write(f"\n**Overall task-averaged PR-AUC: {avg:.3f}** (control: {avg_hc:.3f}, "
                f"prevalence: {avg_prev:.3f}, "
                f"beats control on {n_beats}/{len(all_results)} tasks)\n\n")
        f.write("GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. "
                "Not yet apples-to-apples -- see research/scoreboard.md for caveats "
                "on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.\n")
    action_str = "appended" if args.append else "written"
    print(f"\nResults {action_str} to {out_path}")
    if args.json_out:
        json_path = ROOT / args.json_out
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps({"checkpoint": args.checkpoint, "epoch": ckpt["epoch"],
                                         "seed": args.seed, "results": all_results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
