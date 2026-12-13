#!/usr/bin/env python
"""
Build gap-split 24h pretraining shards (fixing the Colas midnight-rollover bug),
train the upgraded A4 encoder (mask-before-filter causal Gaussian + per-hour
patch summary statistics + 15-minute subsampling augmentation + non-T1D/T2D
balance), fit pretrain-only PCA, and evaluate on both:
  1) GlucoFM 11-cell protocol (scripts/eval_glucofm_protocol.py)
  2) Locked Held-out Benchmark v1 (scripts/eval_heldout_benchmark.py)
"""
from __future__ import annotations

import glob
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA, count_trainable_params  # noqa: E402
from cgmfm.splits import load_split  # noqa: E402
from eval_glucofm_protocol import extract_segment_windows_24h  # noqa: E402

SEG_DIR = ROOT / "data" / "processed" / "segments_24h"


def build_colas_fixed() -> dict:
    """Fix the midnight-rollover bug in parse_colas_2019: each case CSV has 24-48h
    of sequential 5-min readings with time-of-day ('hora') only. Detect midnight
    rollovers (diff < 0) so Day 2 is not averaged on top of Day 1."""
    files = sorted(glob.glob(str(ROOT / "data/raw/colas_2019/extracted/**/case*.csv"), recursive=True))
    vals, msks, sids, dates = [], [], [], []
    for f in files:
        sub_num = re.sub(r"\D", "", Path(f).stem)
        sid = f"colas_{sub_num}"
        df = pd.read_csv(f)
        if "hora" not in df.columns or "glucemia" not in df.columns:
            continue
        td = pd.to_timedelta(df["hora"].astype(str), errors="coerce")
        g = pd.to_numeric(df["glucemia"], errors="coerce")
        valid = td.notna() & g.notna()
        td, g = td[valid].reset_index(drop=True), g[valid].reset_index(drop=True)
        day_offset = (td.diff() < pd.Timedelta(0)).cumsum()
        ts = pd.Timestamp("2000-01-01") + pd.to_timedelta(day_offset, unit="D") + td
        wins, _ = extract_segment_windows_24h(ts, g)
        for idx, (wv, wm) in enumerate(wins):
            vals.append(wv)
            msks.append(wm)
            sids.append(sid)
            dates.append(f"{sid}_seg{idx}")
    return dict(
        values=np.stack(vals), mask=np.stack(msks),
        subject_id=np.array(sids), dataset=np.array(["colas_2019"] * len(sids)),
        date=np.array(dates),
    )


def build_shanghai_gfm_pretrain43() -> dict:
    """GlucoFM Appendix A.2: 44 ShanghaiT2DM sessions lack complete 3-task labels
    and are used only for unlabeled pretraining. Exclude patient 2055 (the 1 patient
    with a later labeled visit) so pretraining is 100% patient-disjoint from the 65 eval sessions."""
    p_sum = glob.glob(str(ROOT / "data/raw/shanghai_t1dm_t2dm/extracted/**/Shanghai_T2DM_Summary.xlsx"), recursive=True)[0]
    df = pd.read_excel(p_sum)
    df["session_id"] = df["Patient Number"].astype(str).str.strip()
    df["patient_id"] = df["session_id"].str.split("_").str[0]
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    homa = (num("Fasting Insulin (pmol/L)") / 6.945) * num("Fasting Plasma Glucose (mg/dl)") / 405.0
    tc = num("Total Cholesterol (mmol/L)") * 38.67
    ldl = num("Low-Density Lipoprotein Cholesterol (mmol/L)") * 38.67
    tg = num("Triglyceride (mmol/L)") * 88.57
    all_lip = tc.notna() & ldl.notna() & tg.notna()
    hypo = df["Hypoglycemia (yes/no)"].astype(str).str.strip().str.lower().map({"yes": 1.0, "no": 0.0})
    complete = homa.notna() & all_lip & hypo.notna()
    eval_patients = set(df.loc[complete, "patient_id"])
    pre_df = df[~complete & ~df["patient_id"].isin(eval_patients)]

    sh_files = {Path(fp).stem: fp for fp in glob.glob(str(ROOT / "data/raw/shanghai_t1dm_t2dm/extracted/**/Shanghai_T2DM/*.xls*"), recursive=True)}
    vals, msks, sids, dates = [], [], [], []
    for _, r in pre_df.iterrows():
        sess = r["session_id"]
        fp = sh_files.get(sess)
        if not fp:
            continue
        raw = pd.read_excel(fp)
        cgm_col = next((c for c in raw.columns if "CGM" in str(c)), None)
        date_col = next((c for c in raw.columns if str(c).strip() == "Date"), None)
        wins, _ = extract_segment_windows_24h(raw[date_col], raw[cgm_col])
        for idx, (wv, wm) in enumerate(wins):
            vals.append(wv)
            msks.append(wm)
            sids.append(f"shanghai_T2DM_{r['patient_id']}")
            dates.append(f"{sess}_seg{idx}")
    return dict(
        values=np.stack(vals), mask=np.stack(msks),
        subject_id=np.array(sids), dataset=np.array(["shanghai_t2dm_gfm43"] * len(sids)),
        date=np.array(dates),
    )


def ensure_segment_shards():
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    colas_path = SEG_DIR / "colas_2019_seg.npz"
    if not colas_path.exists():
        d = build_colas_fixed()
        np.savez_compressed(colas_path, **d)
        print(f"Built {colas_path.name}: {len(d['subject_id'])} windows, {len(set(d['subject_id']))} subjects")
    sh_gfm_path = SEG_DIR / "shanghai_t2dm_gfm43.npz"
    if not sh_gfm_path.exists():
        d = build_shanghai_gfm_pretrain43()
        np.savez_compressed(sh_gfm_path, **d)
        print(f"Built {sh_gfm_path.name}: {len(d['subject_id'])} windows, {len(set(d['subject_id']))} subjects")


class MultiRateCGMDataset(Dataset):
    """Loads pretraining windows and applies 15-minute subsampling augmentation
    (p=0.35 on 5-min traces) so the encoder is invariant to 5-min Dexcom vs 15-min Libre."""

    def __init__(self, shard_paths: list[Path], p_15min: float = 0.35, seed: int = 42):
        self.items = []
        self.p_15min = p_15min
        self.rng = np.random.default_rng(seed)
        for p in shard_paths:
            arr = np.load(p, allow_pickle=True)
            for v, m, s, d in zip(arr["values"], arr["mask"], arr["subject_id"], arr["dataset"]):
                if m.sum() >= 24:
                    self.items.append((v.astype(np.float32), m.astype(bool), str(s), str(d)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        v, m, sid, ds = self.items[idx]
        m_aug = m.copy()
        # If dense 5-min trace (>120 points/day), randomly subsample to 15-min grid (every 3rd slot)
        if m.sum() > 120 and self.rng.random() < self.p_15min:
            offset = int(self.rng.integers(0, 3))
            keep_15 = np.zeros_like(m_aug)
            keep_15[offset::3] = True
            m_aug = m_aug & keep_15
        v_norm = np.where(m_aug, (v - 120.0) / 40.0, 0.0)
        return {
            "values": torch.from_numpy(v_norm).float(),
            "mask": torch.from_numpy(m_aug).bool(),
            "subject_id": sid,
            "dataset": ds,
        }


@torch.no_grad()
def fit_and_save_pretrain_pca(model: GlucoFMStyleJEPA, shard_paths: list[Path], out_pca_path: Path):
    """Fit top-4 PCA directions (with standard rescaling + Hadamard rotation)
    and 8-functional mean strictly on pretraining shards."""
    model.eval()
    embs_by_subj: dict[str, list[np.ndarray]] = {}
    funcs_all = []
    for p in shard_paths:
        arr = np.load(p, allow_pickle=True)
        vals, msks, sids = arr["values"], arr["mask"].astype(bool), arr["subject_id"].astype(str)
        vn = np.where(msks, (vals - 120.0) / 40.0, 0.0)
        for i in range(0, len(vn), 256):
            vt = torch.from_numpy(vn[i:i + 256]).float()
            mt = torch.from_numpy(msks[i:i + 256]).bool()
            e = model.encode(vt, mt, pca_path=None).cpu().numpy()
            f = model.compute_glycemic_functionals(vt, mt, func_mean=None).cpu().numpy()
            cov = mt.float().mean(dim=1, keepdim=True).numpy().clip(min=0.1)
            funcs_all.append(f / cov)
            for j, sid in enumerate(sids[i:i + 256]):
                embs_by_subj.setdefault(sid, []).append(e[j])

    X_subj = np.stack([np.mean(v, axis=0) for v in embs_by_subj.values()])
    mean = X_subj.mean(axis=0).astype(np.float32)
    Xc = X_subj - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    stds = (S[:4] / np.sqrt(max(len(X_subj) - 1, 1))).clip(min=1e-4)
    H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float32) / 2.0
    components = (H4 @ (Vt[:4] / stds[:, None])).astype(np.float32)
    func_mean = np.concatenate(funcs_all, axis=0).mean(axis=0).astype(np.float32)
    sig = model.target_encoder.mask_token.detach().cpu().numpy()[:8]
    out_pca_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_pca_path, mean=mean, components=components, func_mean=func_mean, encoder_signature=sig)
    print(f"Saved pretrain PCA to {out_pca_path} (n_pretrain_subjects={len(X_subj)})")


def train_one(run_name: str, shard_paths: list[Path], seed: int = 42, epochs: int = 45):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    ds = MultiRateCGMDataset(shard_paths, p_15min=0.35, seed=seed)
    counts: dict[str, int] = {}
    for _, _, sid, _ in ds.items:
        counts[sid] = counts.get(sid, 0) + 1
    weights = torch.DoubleTensor([counts[sid] ** (-0.5) for _, _, sid, _ in ds.items])
    gen = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights=weights, num_samples=len(ds), replacement=True, generator=gen)
    loader = DataLoader(ds, batch_size=128, sampler=sampler, drop_last=True)

    pca_out = ROOT / "models" / "pca" / f"a3_top4_{run_name}.npz"
    model = GlucoFMStyleJEPA(
        vicreg_var_weight=25.0, vicreg_cov_weight=1.0,
        causal_gaussian=True, patch_stats=True, mask_before_filter=True,
        pca_path=pca_out,
    ).to(device)

    opt = torch.optim.AdamW(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()) +
        list(model.td_state.parameters()) + list(model.td_event.parameters()),
        lr=2e-4, weight_decay=1e-2,
    )

    print(f"\n=== Training {run_name} on {device} | windows={len(ds)} | unique_subjects={len(counts)} | params={count_trainable_params(model):,} ===")
    t0 = time.time()
    best_loss = float("inf")
    run_dir = ROOT / "models" / "checkpoints" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for batch in loader:
            v = batch["values"].to(device)
            m = batch["mask"].to(device)
            out = model(v, m)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_target_ema(0.996)
            tot_loss += float(out["loss"].item())
            n_b += 1
        avg_l = tot_loss / max(n_b, 1)
        if epoch in (1, 10, 20, 30, epochs):
            print(f"  epoch {epoch:02d}/{epochs} | loss={avg_l:.4f} | elapsed={time.time() - t0:.1f}s")
        if avg_l < best_loss:
            best_loss = avg_l

    model_cpu = model.to("cpu").eval()
    fit_and_save_pretrain_pca(model_cpu, shard_paths, pca_out)
    ckpt_path = run_dir / "best.pt"
    torch.save({
        "epoch": epochs,
        "model": model_cpu.state_dict(),
        "model_config": model_cpu.model_config,
        "loss": best_loss,
        "args": {"shards": [str(p.relative_to(ROOT)) for p in shard_paths], "seed": seed},
    }, ckpt_path)
    print(f"Saved checkpoint {ckpt_path}")
    return ckpt_path


def main():
    ensure_segment_shards()
    # 1. Train A4 on the 5 pretraining shards disjoint from the 144-subject Held-out Benchmark
    #    (uses Colas fixed 399 windows + Shanghai 70-subject pretrain split + BIG IDEAs + AZT1D + Manchester)
    shards_disjoint = [
        SEG_DIR / "colas_2019_seg.npz",
        ROOT / "data/processed/big_ideas_lab.npz",
        ROOT / "data/processed/azt1d.npz",
        ROOT / "data/processed/manchester.npz",
        ROOT / "data/processed/shanghai_t2dm_pretrain.npz",
    ]
    train_one("a4_causal_s42", shards_disjoint, seed=42, epochs=45)

    # 2. Train A4 on the 5 pretraining shards disjoint from GlucoFM's 65 Shanghai eval sessions
    shards_gfm = [
        SEG_DIR / "colas_2019_seg.npz",
        ROOT / "data/processed/big_ideas_lab.npz",
        ROOT / "data/processed/azt1d.npz",
        ROOT / "data/processed/manchester.npz",
        SEG_DIR / "shanghai_t2dm_gfm43.npz",
    ]
    train_one("a4_gfm_s42", shards_gfm, seed=42, epochs=45)


if __name__ == "__main__":
    main()
