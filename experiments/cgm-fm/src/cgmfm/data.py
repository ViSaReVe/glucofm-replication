"""
CGM data loading and normalization onto a common 5-minute / 24-hour grid.

Every dataset CGM-FM ingests gets resampled onto the same representation
GlucoFM uses (see research/papers/glucofm_paper_notes.md section 3):
  - 24h day windows
  - dt = 5 minutes -> L = 288 grid positions per day
  - explicit observation mask (missing positions are NOT imputed/interpolated
    away -- the model has to learn to handle irregular sampling, same as
    GlucoFM does)

A "day" record is keyed by (dataset, subject_id, calendar_date) so that
subject-disjoint splits are trivial (split by subject_id, never by date).
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

GRID_LEN = 288          # 24h * 60 / 5min
PATCH_LEN = 12          # 1 hour = 12 grid steps
NUM_PATCHES = GRID_LEN // PATCH_LEN  # 24 hourly patches
DT_MINUTES = 5


@dataclasses.dataclass
class DayRecord:
    dataset: str
    subject_id: str
    date: str
    values: np.ndarray   # (288,) mg/dL, NaN where unobserved
    mask: np.ndarray     # (288,) bool, True where observed


def resample_to_grid(timestamps: pd.Series, glucose_mgdl: pd.Series) -> list[DayRecord]:
    """Bucket a subject's raw (timestamp, glucose) stream into calendar-day
    288-slot grids. Multiple readings in the same 5-min bucket are averaged;
    empty buckets are left as NaN + mask=False rather than interpolated."""
    df = pd.DataFrame({"ts": pd.to_datetime(timestamps), "g": glucose_mgdl.astype(float)})
    df = df.dropna(subset=["ts", "g"])
    df["date"] = df["ts"].dt.date
    df["slot"] = (df["ts"].dt.hour * 60 + df["ts"].dt.minute) // DT_MINUTES

    records = []
    for date, day_df in df.groupby("date"):
        grid = np.full(GRID_LEN, np.nan, dtype=np.float32)
        counts = np.zeros(GRID_LEN, dtype=np.int32)
        sums = np.zeros(GRID_LEN, dtype=np.float64)
        for slot, g in zip(day_df["slot"], day_df["g"]):
            slot = int(slot)
            if 0 <= slot < GRID_LEN:
                sums[slot] += g
                counts[slot] += 1
        observed = counts > 0
        grid[observed] = (sums[observed] / counts[observed]).astype(np.float32)
        records.append(DayRecord(
            dataset="", subject_id="", date=str(date),
            values=grid, mask=observed,
        ))
    return records


class CGMDayDataset(Dataset):
    """Loads pre-processed day-grid parquet/npz shards produced by
    scripts/build_pretrain_corpus.py. One item = one subject-day."""

    def __init__(self, shard_paths: list[Path], subject_ids: set[str] | None = None):
        self.days: list[DayRecord] = []
        for p in shard_paths:
            arr = np.load(p, allow_pickle=True)
            for i in range(len(arr["subject_id"])):
                sid = str(arr["subject_id"][i])
                if subject_ids is not None and sid not in subject_ids:
                    continue
                self.days.append(DayRecord(
                    dataset=str(arr["dataset"][i]),
                    subject_id=sid,
                    date=str(arr["date"][i]),
                    values=arr["values"][i],
                    mask=arr["mask"][i],
                ))

    def __len__(self):
        return len(self.days)

    def __getitem__(self, idx):
        rec = self.days[idx]
        # normalize mg/dL -> roughly zero-mean unit-scale (100 +/- 40 mg/dL typical range)
        values_norm = np.where(rec.mask, (rec.values - 120.0) / 40.0, 0.0)
        return {
            "values": torch.from_numpy(values_norm).float(),      # (288,)
            "mask": torch.from_numpy(rec.mask).bool(),            # (288,)
            "subject_id": rec.subject_id,
            "dataset": rec.dataset,
        }


def collate(batch):
    return {
        "values": torch.stack([b["values"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "subject_id": [b["subject_id"] for b in batch],
        "dataset": [b["dataset"] for b in batch],
    }
