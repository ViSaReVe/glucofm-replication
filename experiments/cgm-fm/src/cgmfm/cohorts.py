"""Evaluation cohort identities shared by corpus building and evaluation.

Keep this module dependency-free; importing it must not load model code.

A cohort with a "split" entry is evaluated only on that split file's eval
subjects (see cgmfm.splits); its other subjects may be in pretraining.
"""
from .splits import SHANGHAI_SPLIT_PATH

EVAL_COHORTS = {
    "cgmacros": {
        "subject_prefix": "cgmacros_",
        "shard": "data/processed/cgmacros.npz",
    },
    "shanghai": {
        "subject_prefix": "shanghai_",
        "shard": "data/processed/shanghai.npz",
    },
    "hall": {
        "subject_prefix": "hall_",
        "shard": "data/processed/hall_2018.npz",
    },
    # Same shard as "shanghai", restricted to the split's eval side (12 T1DM +
    # the eval T2DM subjects). "shanghai" stays unchanged for past results.
    "shanghai_split": {
        "subject_prefix": "shanghai_",
        "shard": "data/processed/shanghai.npz",
        "split": SHANGHAI_SPLIT_PATH,
    },
}

EVAL_SUBJECT_PREFIXES = tuple(dict.fromkeys(cfg["subject_prefix"] for cfg in EVAL_COHORTS.values()))
