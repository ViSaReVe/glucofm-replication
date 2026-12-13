#!/usr/bin/env python
"""
Rank gate: did a retrain raise the effective rank of the embedding enough to be
worth a harness run?

For the candidate checkpoint and each reference checkpoint, embed every
eval-cohort day with GlucoFMStyleJEPA.encode (the harness's 48-token mean,
128-D) and form subject embeddings with eval_harness.embed_subjects. For both
levels (subjects and days, all cohorts pooled) report:
  - effective rank: participation ratio of the covariance eigenvalues,
    (sum l)^2 / sum l^2
  - PC1's share of variance, and the number of PCs for 90% and 99%
The gate passes when the candidate's subject-level effective rank is at least
--min-rank (default 2.5, about twice the A3 checkpoints' 1.1-1.3 in
research/notes/day_agg.md). No labels and no probe are used.

Read-only with respect to the harness: it imports the harness's embedder and
leakage guard and changes neither.

Usage:
  python scripts/diag_rank_gate.py \\
    --checkpoint models/checkpoints/vicreg_retest_s0/best.pt \\
    --reference-checkpoints models/checkpoints/a3_masktoken/best.pt \\
                            models/checkpoints/a3_masktoken_rep1/best.pt \\
                            models/checkpoints/a3_masktoken_s42/best.pt \\
    --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz \\
                      data/processed/azt1d.npz data/processed/manchester.npz \\
    --device mps
Exit status: 0 if the gate passes, 3 if it fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_harness as eh  # noqa: E402


def load_model(path: str, device):
    model = eh.GlucoFMStyleJEPA().to(device)
    ckpt = torch.load(eh.ROOT / path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, int(ckpt["epoch"]), ckpt.get("args", {})


def day_embeddings(model, shard_path: Path, device) -> np.ndarray:
    """encode() per day, with the harness's normalization and batching."""
    arr = np.load(shard_path, allow_pickle=True)
    values_norm = np.where(arr["mask"], (arr["values"] - 120.0) / 40.0, 0.0)
    out = []
    with torch.no_grad():
        for i in range(0, len(values_norm), 256):
            v = torch.from_numpy(values_norm[i:i + 256]).float().to(device)
            m = torch.from_numpy(arr["mask"][i:i + 256]).bool().to(device)
            out.append(model.encode(v, m).cpu().numpy())
    return np.concatenate(out)


def spectrum(X: np.ndarray) -> dict:
    eig = np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False))[::-1], 0.0, None)
    share = eig / eig.sum()
    cum = np.cumsum(share)
    return {"n": len(X), "rank": eig.sum() ** 2 / (eig ** 2).sum(), "pc1": share[0],
            "k90": int(np.searchsorted(cum, 0.90) + 1), "k99": int(np.searchsorted(cum, 0.99) + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="candidate checkpoint")
    ap.add_argument("--reference-checkpoints", nargs="*", default=[])
    ap.add_argument("--pretrain-shards", nargs="+", required=True,
                    help="shards the checkpoints were pretrained on; same leakage guard as the harness")
    ap.add_argument("--cohorts", nargs="+", default=["cgmacros", "shanghai", "hall"])
    ap.add_argument("--min-rank", type=float, default=2.5,
                    help="gate: minimum subject-level effective rank for the candidate")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    args = ap.parse_args()

    eh.check_no_pretrain_overlap(args.pretrain_shards, args.cohorts)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    shards = [eh.ROOT / eh.COHORTS[c]["shard"] for c in args.cohorts]

    print("| Checkpoint | Epoch | VICReg (var, cov) | Level | N | Effective rank | PC1 share | PCs 90% | PCs 99% |")
    print("|---|---|---|---|---|---|---|---|---|")
    candidate_rank = None
    for path in [args.checkpoint] + args.reference_checkpoints:
        model, epoch, ckpt_args = load_model(path, device)
        vic = f"({ckpt_args.get('vicreg_var_weight')}, {ckpt_args.get('vicreg_cov_weight')})"
        subjects = np.vstack([np.stack(eh.embed_subjects(model, s, device)["embedding"].values) for s in shards])
        days = np.vstack([day_embeddings(model, s, device) for s in shards])
        for level, X in (("subjects", subjects), ("days", days)):
            sp = spectrum(X)
            print(f"| `{path}` | {epoch} | {vic} | {level} | {sp['n']} | {sp['rank']:.2f} | "
                  f"{sp['pc1']:.3f} | {sp['k90']} | {sp['k99']} |")
            if path == args.checkpoint and level == "subjects":
                candidate_rank = sp["rank"]

    passed = candidate_rank >= args.min_rank
    print(f"\nGATE {'PASS' if passed else 'FAIL'}: candidate subject-level effective rank "
          f"{candidate_rank:.2f} vs threshold {args.min_rank}")
    sys.exit(0 if passed else 3)


if __name__ == "__main__":
    main()
