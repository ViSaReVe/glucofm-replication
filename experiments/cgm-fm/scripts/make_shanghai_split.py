#!/usr/bin/env python
"""
Write the Shanghai T2DM subject split (research/notes/shanghai_t2dm_split_plan.md):
every T2DM subject of the Shanghai eval shard goes to exactly one side,
pretrain or eval; all T1DM subjects stay eval-only.

Procedure (deterministic for a given --seed):
  1. Universe: the T2DM subjects in data/processed/shanghai.npz that have a
     row in the Shanghai label sheets (eval_harness.load_shanghai_labels).
  2. Every obesity-positive T2DM subject goes to eval (they are the cohort's
     only obesity positives; a proportional split would leave too few for the
     harness's 3-positive minimum).
  3. The remaining eval slots (--n-eval minus step 2) are filled by stratified
     sampling over the joint (hypoglycemia, hyperlipidemia incl. unknown)
     label key: quotas by largest remainder, then a seeded draw within each
     stratum, strata visited in sorted key order.
  4. All other T2DM subjects are the pretrain side.
Labels decide only the allocation; pretraining never sees them.

The file is written once and committed; this script refuses to overwrite it.
It records the seed, the procedure, the SHA-256 of the shard and label sheets
it used, and the eval-side label counts, then re-reads itself through
cgmfm.splits.load_split (integrity checks) before reporting success.

Usage:
  python scripts/make_shanghai_split.py --seed 0 --n-eval 30
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_harness as eh  # noqa: E402
from cgmfm.splits import SHANGHAI_SPLIT_PATH, T1DM_PREFIX, T2DM_PREFIX, load_split  # noqa: E402

SHARD = "data/processed/shanghai.npz"
LABEL_GLOB = "data/raw/shanghai_t1dm_t2dm/extracted/**/Shanghai_T*DM_Summary.xlsx"  # the sheets load_shanghai_labels reads
TASKS = ["hypoglycemia", "hyperlipidemia", "obesity"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stratum_key(row) -> str:
    hl = "na" if np.isnan(row["hyperlipidemia"]) else str(int(row["hyperlipidemia"]))
    return f"hypo={int(row['hypoglycemia'])}|hyperlip={hl}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-eval", type=int, default=30, help="T2DM subjects on the eval side")
    ap.add_argument("--out", default=SHANGHAI_SPLIT_PATH)
    args = ap.parse_args()

    out = eh.ROOT / args.out
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite a committed split (pick a new --out).")

    shard_ids = sorted(set(map(str, np.load(eh.ROOT / SHARD, allow_pickle=True)["subject_id"])))
    labels = eh.load_shanghai_labels().set_index("subject")
    t2dm = [s for s in shard_ids if s.startswith(T2DM_PREFIX)]
    t1dm = [s for s in shard_ids if s.startswith(T1DM_PREFIX)]
    unlabeled = [s for s in t2dm + t1dm if s not in labels.index]
    if unlabeled:
        raise SystemExit(f"{len(unlabeled)} shard subjects have no label row: {unlabeled[:5]}")
    if any(labels.loc[s, t] != labels.loc[s, t] for s in t2dm for t in ("hypoglycemia", "obesity")):
        raise SystemExit("unknown hypoglycemia/obesity labels among T2DM subjects; the stratification assumes none")

    forced = sorted(s for s in t2dm if labels.loc[s, "obesity"] == 1)
    rest = [s for s in t2dm if s not in forced]
    need = args.n_eval - len(forced)
    if need < 0 or need > len(rest):
        raise SystemExit(f"--n-eval {args.n_eval} incompatible with {len(forced)} forced and {len(rest)} other subjects")

    strata: dict[str, list[str]] = {}
    for s in rest:
        strata.setdefault(stratum_key(labels.loc[s]), []).append(s)
    exact = {k: len(v) * need / len(rest) for k, v in strata.items()}
    quota = {k: int(np.floor(q)) for k, q in exact.items()}
    for k in sorted(exact, key=lambda k: (-(exact[k] - quota[k]), k))[: need - sum(quota.values())]:
        quota[k] += 1

    rng = np.random.default_rng(args.seed)
    picked = []
    for k in sorted(strata):
        picked += list(rng.choice(sorted(strata[k]), size=quota[k], replace=False))
    eval_t2dm = sorted(forced + [str(s) for s in picked])
    pretrain = sorted(set(t2dm) - set(eval_t2dm))

    eval_all = eval_t2dm + t1dm
    counts = {}
    for t in TASKS:
        y = labels.loc[eval_all, t].dropna()
        counts[t] = {"n": int(len(y)), "positives": int(y.sum()),
                     "positives_t1dm": int(labels.loc[t1dm, t].dropna().sum())}

    label_sheets = sorted(Path(p) for p in glob.glob(str(eh.ROOT / LABEL_GLOB), recursive=True))
    split = {
        "version": Path(args.out).stem,
        "seed": args.seed,
        "n_eval_t2dm": args.n_eval,
        "procedure": ("all obesity-positive T2DM subjects to eval; remaining eval slots by stratified "
                      "seeded sampling over (hypoglycemia, hyperlipidemia incl. unknown), largest-remainder "
                      "quotas, strata in sorted key order; all other T2DM to pretrain; all T1DM eval-only. "
                      "See scripts/make_shanghai_split.py."),
        "sources": {
            "shard": {"path": SHARD, "sha256": sha256(eh.ROOT / SHARD)},
            "label_sheets": {str(p.relative_to(eh.ROOT)): sha256(p) for p in label_sheets},
        },
        "strata_quotas": {k: {"subjects": len(strata[k]), "eval": quota[k]} for k in sorted(strata)},
        "eval_label_counts": counts,
        "all_t2dm_ids": t2dm,
        "pretrain_ids": pretrain,
        "eval_t2dm_ids": eval_t2dm,
        "t1dm_eval_ids": t1dm,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1) + "\n")
    try:
        checked = load_split(out)
    except Exception:
        out.unlink()
        raise

    print(f"Wrote {out} (sha256 {checked['sha256']})")
    print(f"T2DM: {len(pretrain)} pretrain, {len(eval_t2dm)} eval ({len(forced)} forced obesity positives); "
          f"T1DM eval-only: {len(t1dm)}")
    for t, c in counts.items():
        print(f"  eval {t}: N={c['n']} positives={c['positives']} (T1DM positives {c['positives_t1dm']})")


if __name__ == "__main__":
    main()
