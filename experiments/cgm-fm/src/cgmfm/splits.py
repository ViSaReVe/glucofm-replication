"""Subject-level splits that move some eval-cohort subjects into pretraining.

Keep this module dependency-free (like cgmfm.cohorts); importing it must not
read any split file or load model code.

A split file (written once by scripts/make_shanghai_split.py, then committed)
assigns every Shanghai T2DM subject to exactly one side: pretrain or eval.
All Shanghai T1DM subjects stay eval-only. Every artifact that depends on a
split records the file's SHA-256, and the eval leakage guard refuses to pair a
pretrain shard and an eval cohort built from different splits.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SHANGHAI_SPLIT_PATH = "research/splits/shanghai_t2dm_v1.json"
T2DM_PREFIX = "shanghai_T2DM_"
T1DM_PREFIX = "shanghai_T1DM_"


def load_split(path: str | Path) -> dict:
    """Load a split file, check its integrity, and add 'sha256' (of the file
    bytes) and 'eval_ids' (eval T2DM + all T1DM). Raises FileNotFoundError if
    the file is missing and ValueError if any check fails."""
    path = Path(path)
    raw = path.read_bytes()
    split = json.loads(raw)
    pretrain = set(split["pretrain_ids"])
    eval_t2dm = set(split["eval_t2dm_ids"])
    t1dm = set(split["t1dm_eval_ids"])
    universe = set(split["all_t2dm_ids"])

    problems = []
    if pretrain & eval_t2dm:
        problems.append(f"{len(pretrain & eval_t2dm)} subjects on both sides: {sorted(pretrain & eval_t2dm)[:5]}")
    if pretrain | eval_t2dm != universe:
        problems.append(f"pretrain + eval != all T2DM subjects "
                        f"(missing {sorted(universe - pretrain - eval_t2dm)[:5]}, "
                        f"extra {sorted((pretrain | eval_t2dm) - universe)[:5]})")
    if any(not s.startswith(T2DM_PREFIX) for s in pretrain | eval_t2dm | universe):
        problems.append(f"non-T2DM IDs on the T2DM lists (expected prefix {T2DM_PREFIX})")
    if any(not s.startswith(T1DM_PREFIX) for s in t1dm):
        problems.append(f"non-T1DM IDs on the T1DM eval list (expected prefix {T1DM_PREFIX})")
    if len(pretrain) != len(split["pretrain_ids"]) or len(eval_t2dm) != len(split["eval_t2dm_ids"]):
        problems.append("duplicate IDs within a list")
    if problems:
        raise ValueError(f"split file {path} failed integrity checks: " + "; ".join(problems))

    split["sha256"] = hashlib.sha256(raw).hexdigest()
    split["eval_ids"] = sorted(eval_t2dm | t1dm)
    return split
