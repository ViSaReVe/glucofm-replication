#!/usr/bin/env python
"""
Experiment Suite (Entry 02 & Entry 03 in research_log_oct23_onwards.md):
  1. Implement & pretrain GluFormer-tiny (4-layer causal Transformer, d=128,
     nhead=4, ff=256, ~0.62M params, autoregressive next-token prediction
     on [40, 500] mg/dL tokens + multi-horizon trajectory head, per GlucoFM Appendix B.3).
     Uses 96 causal 15-min sub-patches (3 five-min steps each) for 24h representation
     and 24 causal 5-min steps for 2h forecasting (~9x faster on Apple Silicon MPS).
  2. Implement & pretrain CGM-FM-ShortForecaster (dedicated 2-hour causal
     multi-scale state+event+velocity forecaster pretrained across all 7
     commercial-clean pretraining shards = 379 subjects, ~150k hours).
  3. Evaluate head-to-head on:
     - GlucoFM 11-cell linear probe benchmark (window-level & subject-level)
     - Held-out Benchmark Track 1: Short-Window (2h) Forecasting (+30m, +60m, +120m
       RMSE, MAE, Rapid-Swing RMSE, and Clarke Zone A+B %)
     - Held-out Benchmark Track 2: 1-Day vs 5-Day Insulin Resistance (Control vs
       Direct No-Encoder Classifier vs GluFormer-tiny vs Pure 128-D JEPA vs CGM-FM v3).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA, count_trainable_params  # noqa: E402
from eval_glucofm_protocol import (  # noqa: E402
    control6,
    load_cgmacros_cohort,
    load_hall_cohort,
    load_shanghai_t2dm_cohort,
    score_subject_level,
    score_window_level,
)
from eval_heldout_benchmark import (  # noqa: E402
    direct_curve_features,
    load_benchmark_metadata,
)
from cgmfm.splits import load_split  # noqa: E402

GLU_MIN = 40
GLU_MAX = 500
N_BINS = 93  # 5 mg/dL bins across [40, 500] mg/dL
PAD_TOKEN = N_BINS


def discretize_15m_tokens(g_mgdl: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (N, 288) 5-min grids into (N, 96, 3) 15-min causal tokens and 5-mg/dL bins."""
    N, L = g_mgdl.shape
    tokens = np.full((N, 96), PAD_TOKEN, dtype=np.int64)
    cont = np.zeros((N, 96, 3), dtype=np.float32)
    valid_96 = np.zeros((N, 96), dtype=bool)
    idx = np.arange(L)
    for i in range(N):
        m = mask[i].astype(bool)
        if m.sum() < 6:
            continue
        interp = np.clip(np.interp(idx, idx[m], g_mgdl[i, m]), GLU_MIN, GLU_MAX)
        v96 = interp.reshape(96, 3)
        m96 = m.reshape(96, 3).any(axis=1)
        valid_96[i] = m96
        mean_g = v96.mean(axis=1)
        tokens[i] = np.clip(((mean_g - GLU_MIN) // 5).astype(np.int64), 0, N_BINS - 1)
        cont[i] = ((v96 - 120.0) / 40.0).astype(np.float32)
    return tokens, cont, valid_96


class GluFormerTiny(nn.Module):
    """Parameter-matched GluFormer-tiny (~0.60M params, GlucoFM Appendix B.3):
    4-layer causal Transformer, d_model=128, nhead=4, dim_feedforward=256.
    Trained with autoregressive next-token cross-entropy + multi-step forecast loss."""

    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 4, ff: int = 256):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(N_BINS + 1, d_model, padding_idx=PAD_TOKEN)
        self.val_proj = nn.Linear(3, d_model)
        self.pos_emb = nn.Embedding(96, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff,
            batch_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, N_BINS)
        # Predict next 8 15-min steps (+15m .. +120m) in normalized units
        self.forecast_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 8)
        )

    def forward_hidden(self, tokens: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        b, T = tokens.shape
        pos = torch.arange(T, device=tokens.device).unsqueeze(0)
        x = self.tok_emb(tokens) + self.val_proj(cont) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=tokens.device), diagonal=1)
        h = self.transformer(x, mask=causal_mask)
        return self.norm(h)

    def forward(self, tokens: torch.Tensor, cont: torch.Tensor, valid_96: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.forward_hidden(tokens, cont)  # (B, 96, 128)
        logits = self.lm_head(h[:, :-1, :])    # (B, 95, N_BINS)
        targets = tokens[:, 1:].clamp(0, N_BINS - 1)
        v_next = valid_96[:, 1:].float()
        ce = F.cross_entropy(logits.reshape(-1, N_BINS), targets.reshape(-1), reduction="none")
        ce_loss = (ce.view_as(v_next) * v_next).sum() / v_next.sum().clamp_min(1.0)

        # Multi-step forecast loss: at step t, predict mean normalized glucose at t+1..t+8 (+15m..+120m)
        c_mean = cont[:, :, -1]  # last 5-min reading of each 15-min step
        pred_f = c_mean[:, :-8].unsqueeze(-1) + self.forecast_head(h[:, :-8, :])
        true_f = torch.stack([c_mean[:, k:96 - 8 + k] for k in range(1, 9)], dim=-1)
        mask_f = torch.stack([valid_96[:, k:96 - 8 + k] for k in range(1, 9)], dim=-1).float()
        f_loss = (F.smooth_l1_loss(pred_f, true_f, reduction="none") * mask_f).sum() / mask_f.sum().clamp_min(1.0)

        loss = ce_loss + 2.0 * f_loss
        return {"loss": loss, "ce_loss": ce_loss.detach(), "f_loss": f_loss.detach()}

    @torch.no_grad()
    def extract_window_embedding(self, values_mgdl: np.ndarray, mask: np.ndarray, pool: str = "max") -> np.ndarray:
        tokens, cont, valid_96 = discretize_15m_tokens(values_mgdl, mask)
        out = []
        for i in range(0, len(tokens), 256):
            t_b = torch.from_numpy(tokens[i:i + 256]).long()
            c_b = torch.from_numpy(cont[i:i + 256]).float()
            m_b = torch.from_numpy(valid_96[i:i + 256]).bool()
            h = self.forward_hidden(t_b, c_b)  # (B, 96, 128)
            if pool == "max":
                emb = h.masked_fill(~m_b.unsqueeze(-1), -1e4).max(dim=1).values
            elif pool == "mean_max":
                h_max = h.masked_fill(~m_b.unsqueeze(-1), -1e4).max(dim=1).values
                mf = m_b.float().unsqueeze(-1)
                h_mean = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
                emb = 0.5 * (h_max + h_mean)
            else:
                mf = m_b.float().unsqueeze(-1)
                emb = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            out.append(emb.cpu().numpy())
        return np.concatenate(out, axis=0)


class ShortWindowForecaster(nn.Module):
    """Takes a 2-hour (24-step) 5-min window of glucose + multi-lag velocities
    (5m, 15m, 30m, 60m) + causal moving average state/event residual and predicts
    the next 24 steps (+5m .. +120m) with residual trajectory refinement."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.step_proj = nn.Linear(7, hidden)
        self.pos_emb = nn.Parameter(torch.randn(1, 24, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=256,
            batch_first=True, activation="gelu", dropout=0.05,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + 24, hidden),
            nn.GELU(),
            nn.Linear(hidden, 24),
        )
        self.linear_skip = nn.Linear(24 + 4, 24)

    @staticmethod
    def build_kinematic_features(x_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dg1 = F.pad(x_hist[:, 1:] - x_hist[:, :-1], (1, 0))
        dg3 = F.pad(x_hist[:, 3:] - x_hist[:, :-3], (3, 0)) / 3.0
        dg6 = F.pad(x_hist[:, 6:] - x_hist[:, :-6], (6, 0)) / 6.0
        accel = F.pad(dg3[:, 3:] - dg3[:, :-3], (3, 0))
        k = torch.ones(1, 1, 12, device=x_hist.device, dtype=x_hist.dtype) / 12.0
        state = F.conv1d(F.pad(x_hist.unsqueeze(1), (11, 0)), k)[:, 0, :24]
        event = x_hist - state
        seq_feats = torch.stack([x_hist, dg1, dg3, dg6, accel, state, event], dim=-1)
        tail_vel = torch.stack([dg1[:, -1], dg3[:, -1], dg6[:, -1], accel[:, -1]], dim=-1)
        return seq_feats, tail_vel

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        seq_feats, tail_vel = self.build_kinematic_features(x_hist)
        h = self.encoder(self.step_proj(seq_feats) + self.pos_emb)
        h_last = h[:, -1, :]
        h_mean = h.mean(dim=1)
        delta_nl = self.head(torch.cat([h_last, h_mean, x_hist], dim=-1))
        delta_lin = self.linear_skip(torch.cat([x_hist, tail_vel], dim=-1))
        return x_hist[:, -1:] + delta_lin + 0.35 * delta_nl


def clarke_zone_ab_pct(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    yt = np.clip(y_true, 1.0, 600.0)
    yp = np.clip(y_pred, 1.0, 600.0)
    zone_a = ((yp <= 70) & (yt <= 70)) | (np.abs(yp - yt) <= 0.20 * yt)
    zone_cde = (
        ((yt <= 70) & (yp > 180)) |
        ((yt >= 180) & (yp <= 70)) |
        ((yt >= 70) & (yt <= 180) & ((yp > 180) & (yp - yt > 110))) |
        ((yt < 70) & (yp > 84) & (yp <= 180)) |
        ((yt > 240) & (yp >= 70) & (yp <= 180))
    )
    zone_ab = zone_a | (~zone_cde)
    return round(100.0 * float(zone_a.mean()), 2), round(100.0 * float(zone_ab.mean()), 2)


class DayTokenDataset(Dataset):
    def __init__(self, shard_paths: list[Path]):
        vals, msks, sids = [], [], []
        for p in shard_paths:
            a = np.load(p, allow_pickle=True)
            for v, m, s in zip(a["values"], a["mask"], a["subject_id"]):
                if m.sum() >= 24:
                    vals.append(v.astype(np.float32))
                    msks.append(m.astype(bool))
                    sids.append(str(s))
        self.vals = np.stack(vals)
        self.msks = np.stack(msks)
        self.sids = sids
        self.tokens, self.cont, self.v96 = discretize_15m_tokens(self.vals, self.msks)

    def __len__(self):
        return len(self.vals)

    def __getitem__(self, idx):
        return {
            "tokens": torch.from_numpy(self.tokens[idx]).long(),
            "cont": torch.from_numpy(self.cont[idx]).float(),
            "v96": torch.from_numpy(self.v96[idx]).bool(),
        }


def build_pretrain_forecast_pairs(shard_paths: list[Path], stride: int = 12):
    X_list, Y_list, s_list = [], [], []
    idx = np.arange(48)
    for p in shard_paths:
        a = np.load(p, allow_pickle=True)
        for v, m, sid in zip(a["values"], a["mask"].astype(bool), a["subject_id"].astype(str)):
            if m.sum() < 60:
                continue
            for t in range(24, 288 - 24, stride):
                w_m = m[t - 24:t + 24]
                if w_m[:24].mean() < 0.75 or w_m[24:].mean() < 0.75 or not m[t - 1]:
                    continue
                w_v = np.interp(idx, idx[w_m], v[t - 24:t + 24][w_m])
                w_norm = (np.clip(w_v, 40.0, 450.0) - 120.0) / 40.0
                X_list.append(w_norm[:24].astype(np.float32))
                Y_list.append(w_norm[24:].astype(np.float32))
                s_list.append(sid)
    return np.stack(X_list), np.stack(Y_list), np.array(s_list)


def train_gluformer_tiny(shard_paths: list[Path], run_name: str, seed: int = 42, epochs: int = 35) -> GluFormerTiny:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    ds = DayTokenDataset(shard_paths)
    counts: dict[str, int] = {}
    for s in ds.sids:
        counts[s] = counts.get(s, 0) + 1
    weights = torch.DoubleTensor([counts[s] ** (-0.5) for s in ds.sids])
    sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(ds, batch_size=128, sampler=sampler, drop_last=True)

    model = GluFormerTiny().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    print(f"\n=== Training {run_name} (GluFormer-tiny) on {device} | windows={len(ds)} | subjs={len(counts)} | params={count_trainable_params(model):,} ===", flush=True)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, ce_s, f_s, nb = 0.0, 0.0, 0.0, 0
        for b in loader:
            tok = b["tokens"].to(device)
            cnt = b["cont"].to(device)
            v96 = b["v96"].to(device)
            out = model(tok, cnt, v96)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(out["loss"].item())
            ce_s += float(out["ce_loss"].item())
            f_s += float(out["f_loss"].item())
            nb += 1
        if ep in (1, 10, 20, epochs):
            print(f"  epoch {ep:02d}/{epochs} | loss={tot/nb:.4f} (ce={ce_s/nb:.3f}, f={f_s/nb:.4f}) | {time.time()-t0:.1f}s", flush=True)

    model_cpu = model.to("cpu").eval()
    ckpt_dir = ROOT / "models" / "checkpoints" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epochs, "model": model_cpu.state_dict()}, ckpt_dir / "best.pt")
    return model_cpu


def train_short_forecaster(shard_paths: list[Path], run_name: str, seed: int = 42, epochs: int = 20) -> ShortWindowForecaster:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    X, Y, sids = build_pretrain_forecast_pairs(shard_paths, stride=12)
    counts: dict[str, int] = {}
    for s in sids:
        counts[s] = counts.get(s, 0) + 1
    weights = torch.DoubleTensor([counts[s] ** (-0.5) for s in sids])
    sampler = WeightedRandomSampler(weights, num_samples=min(len(X), 25000), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
    loader = DataLoader(ds, batch_size=256, sampler=sampler, drop_last=True)

    model = ShortWindowForecaster(hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    print(f"\n=== Training {run_name} (ShortWindowForecaster) on {device} | pairs={len(X)} | subjs={len(counts)} | params={count_trainable_params(model):,} ===", flush=True)
    t0 = time.time()
    h_weights = torch.ones(1, 24, device=device)
    h_weights[0, [5, 11, 23]] = 3.0

    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            l_val = (F.smooth_l1_loss(pred, yb, reduction="none") * h_weights).mean()
            l_diff = F.smooth_l1_loss(pred[:, 1:] - pred[:, :-1], yb[:, 1:] - yb[:, :-1])
            loss = l_val + 0.5 * l_diff
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
        if ep in (1, 5, 10, 15, epochs):
            print(f"  epoch {ep:02d}/{epochs} | loss={tot/nb:.4f} | {time.time()-t0:.1f}s", flush=True)

    model_cpu = model.to("cpu").eval()
    ckpt_dir = ROOT / "models" / "checkpoints" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epochs, "model": model_cpu.state_dict()}, ckpt_dir / "best.pt")
    return model_cpu


def main():
    seg_dir = ROOT / "data" / "processed" / "segments_24h"
    shards_gfm = [
        seg_dir / "colas_2019_seg.npz",
        ROOT / "data/processed/big_ideas_lab.npz",
        ROOT / "data/processed/azt1d.npz",
        ROOT / "data/processed/manchester.npz",
        seg_dir / "shanghai_t2dm_gfm43.npz",
    ]
    gf_model = train_gluformer_tiny(shards_gfm, "gluformer_tiny_s42", seed=42, epochs=35)

    shards_all7 = [
        seg_dir / "colas_2019_seg.npz",
        ROOT / "data/processed/big_ideas_lab.npz",
        ROOT / "data/processed/azt1d.npz",
        ROOT / "data/processed/manchester.npz",
        ROOT / "data/processed/shanghai_t2dm_pretrain.npz",
        ROOT / "data/processed/brist1d_open.npz",
        ROOT / "data/processed/hupa_ucm.npz",
    ]
    sf_model = train_short_forecaster(shards_all7, "cgmfm_forecaster_s42", seed=42, epochs=20)

    print("\n=== Evaluating GluFormer-tiny on GlucoFM 11-Cell Protocol ===", flush=True)
    loaders = [
        ("cgmacros", load_cgmacros_cohort),
        ("shanghai_t2dm", load_shanghai_t2dm_cohort),
        ("hall", load_hall_cohort),
    ]
    gf_cells = []
    for cohort, loader_fn in loaders:
        values, mask, sid, labels, tasks = loader_fn()
        X_gf_max = gf_model.extract_window_embedding(values, mask, pool="max")
        X_gf_mm = gf_model.extract_window_embedding(values, mask, pool="mean_max")
        for task in tasks:
            lab = labels[task].reindex(sid)
            keep = lab.notna().values
            y = lab.values[keep].astype(int)
            groups = sid[keep]
            n_classes = 3 if task == "diabetes3" else 2
            w_max = score_window_level(X_gf_max[keep], y, groups, n_classes, 10)[0] * 100
            w_mm = score_window_level(X_gf_mm[keep], y, groups, n_classes, 10)[0] * 100
            s_max = score_subject_level(X_gf_max[keep], y, groups, n_classes, 10)[0] * 100
            gf_cells.append({
                "cohort": cohort, "task": task,
                "gluformer_tiny_win_max": round(w_max, 1),
                "gluformer_tiny_win_meanmax": round(w_mm, 1),
                "gluformer_tiny_subj": round(s_max, 1),
            })
            print(f"  {cohort:14s} {task:20s} | win_max={w_max:5.1f}%  win_mm={w_mm:5.1f}% | subj={s_max:5.1f}%", flush=True)

    print("11-cell mean GluFormer-tiny (win_max):", round(float(np.mean([c["gluformer_tiny_win_max"] for c in gf_cells])), 2))
    print("11-cell mean GluFormer-tiny (win_mm): ", round(float(np.mean([c["gluformer_tiny_win_meanmax"] for c in gf_cells])), 2))
    print("11-cell mean GluFormer-tiny (subj):   ", round(float(np.mean([c["gluformer_tiny_subj"] for c in gf_cells])), 2))

    print("\n=== Evaluating Track 1: Short-Window (2h) Forecasting on CGMacros & Hall ===", flush=True)
    a3_ckpt = torch.load(ROOT / "models/checkpoints/a3_masktoken_s42/best.pt", map_location="cpu", weights_only=False)
    a3_model = GlucoFMStyleJEPA(**a3_ckpt.get("model_config", {})).eval()
    a3_model.load_state_dict(a3_ckpt["model"])

    forecast_rows = []
    idx24 = np.arange(24)
    for cohort, shard_rel in [("cgmacros", "data/processed/cgmacros.npz"), ("hall", "data/processed/hall_2018.npz")]:
        arr = np.load(ROOT / shard_rel, allow_pickle=True)
        values, mask, sids = arr["values"], arr["mask"].astype(bool), arr["subject_id"].astype(str)

        X_hist, Y_30, Y_60, Y_120, G_sid, Swing = [], [], [], [], [], []
        for day_v, day_m, sid in zip(values, mask, sids):
            for t in range(24, 288 - 24, 12):
                hm = day_m[t - 24:t]
                if hm.mean() < 0.8 or not day_m[t - 1] or not (day_m[t + 5] and day_m[t + 11] and day_m[t + 23]):
                    continue
                hv = np.interp(idx24, idx24[hm], day_v[t - 24:t][hm]).astype(np.float32)
                X_hist.append(hv)
                Y_30.append(float(day_v[t + 5]))
                Y_60.append(float(day_v[t + 11]))
                Y_120.append(float(day_v[t + 23]))
                G_sid.append(sid)
                Swing.append(abs(hv[-1] - hv[-7]) >= 15.0)

        X_hist = np.stack(X_hist)
        Y_map = {30: np.array(Y_30), 60: np.array(Y_60), 120: np.array(Y_120)}
        G_sid = np.array(G_sid)
        Swing = np.array(Swing, dtype=bool)

        with torch.no_grad():
            xh_norm = torch.from_numpy((np.clip(X_hist, 40.0, 450.0) - 120.0) / 40.0).float()
            sf_out_mgdl = (sf_model(xh_norm).numpy() * 40.0) + 120.0  # (N, 24)

            # GluFormer-tiny on 2h (8 x 15-min steps)
            v8 = X_hist.reshape(-1, 8, 3)
            tok8 = np.clip(((v8.mean(axis=2) - GLU_MIN) // 5).astype(np.int64), 0, N_BINS - 1)
            c8 = torch.from_numpy((np.clip(v8, GLU_MIN, GLU_MAX) - 120.0) / 40.0).float()
            h_gf = gf_model.forward_hidden(torch.from_numpy(tok8).long(), c8)  # (N, 8, 128)
            gf_f8 = (c8[:, -1, -1:] + gf_model.forecast_head(h_gf[:, -1, :])).numpy() * 40.0 + 120.0  # (N, 8) at +15..+120m
            h_gf_last = h_gf[:, -1, :].numpy()

            seq_f, tail_v = sf_model.build_kinematic_features(xh_norm)
            h_sf = sf_model.encoder(sf_model.step_proj(seq_f) + sf_model.pos_emb)[:, -1, :].numpy()

        uniq_s = pd.unique(G_sid)
        fold_id = {s: i % 5 for i, s in enumerate(uniq_s)}
        f_arr = np.array([fold_id[s] for s in G_sid])

        for hor_min, h_idx, gf_idx in [(30, 5, 1), (60, 11, 3), (120, 23, 7)]:
            y = Y_map[hor_min]
            pred_persist = X_hist[:, -1]
            pred_sf_zero = sf_out_mgdl[:, h_idx]
            pred_gf_zero = gf_f8[:, gf_idx]
            pred_ridge = np.zeros_like(y)
            pred_gf_probe = np.zeros_like(y)
            pred_sf_cal = np.zeros_like(y)

            X_sf_feat = np.column_stack([X_hist, sf_out_mgdl[:, [2, 5, 8, 11, 17, 23]], h_sf[:, :32]])
            X_gf_feat = np.column_stack([X_hist, gf_f8, h_gf_last[:, :32]])

            for fold in range(5):
                tr, te = f_arr != fold, f_arr == fold
                sc1 = StandardScaler().fit(X_hist[tr])
                pred_ridge[te] = Ridge(alpha=10.0).fit(sc1.transform(X_hist[tr]), y[tr]).predict(sc1.transform(X_hist[te]))

                sc2 = StandardScaler().fit(X_gf_feat[tr])
                pred_gf_probe[te] = Ridge(alpha=50.0).fit(sc2.transform(X_gf_feat[tr]), y[tr]).predict(sc2.transform(X_gf_feat[te]))

                sc3 = StandardScaler().fit(X_sf_feat[tr])
                pred_sf_cal[te] = Ridge(alpha=50.0).fit(sc3.transform(X_sf_feat[tr]), y[tr]).predict(sc3.transform(X_sf_feat[te]))

            def rmse(p, sel=slice(None)):
                return round(float(np.sqrt(np.mean((p[sel] - y[sel]) ** 2))), 2)

            def mae(p, sel=slice(None)):
                return round(float(np.mean(np.abs(p[sel] - y[sel]))), 2)

            za_p, zab_p = clarke_zone_ab_pct(y, pred_persist)
            za_sf, zab_sf = clarke_zone_ab_pct(y, pred_sf_cal)

            row = {
                "cohort": cohort, "horizon_min": hor_min, "n_windows": int(len(y)),
                "rmse_persistence": rmse(pred_persist),
                "rmse_direct_ridge": rmse(pred_ridge),
                "rmse_gluformer_tiny_zeroshot": rmse(pred_gf_zero),
                "rmse_gluformer_tiny_calibrated": rmse(pred_gf_probe),
                "rmse_short_forecaster_zeroshot": rmse(pred_sf_zero),
                "rmse_short_forecaster_calibrated": rmse(pred_sf_cal),
                "mae_short_forecaster": mae(pred_sf_cal),
                "swing_rmse_persistence": rmse(pred_persist, Swing),
                "swing_rmse_direct_ridge": rmse(pred_ridge, Swing),
                "swing_rmse_gluformer_tiny": rmse(pred_gf_probe, Swing),
                "swing_rmse_short_forecaster": rmse(pred_sf_cal, Swing),
                "clarke_zone_a_persist_vs_forecaster": [za_p, za_sf],
                "clarke_zone_ab_persist_vs_forecaster": [zab_p, zab_sf],
            }
            forecast_rows.append(row)
            print(f"  [{cohort:8s} +{hor_min:3d}m] RMSE: persist={row['rmse_persistence']:5.2f} | ridge={row['rmse_direct_ridge']:5.2f} "
                  f"| GluFormer={row['rmse_gluformer_tiny_calibrated']:5.2f} (0-shot {row['rmse_gluformer_tiny_zeroshot']:5.2f}) "
                  f"| ShortForecaster={row['rmse_short_forecaster_calibrated']:5.2f} (0-shot {row['rmse_short_forecaster_zeroshot']:5.2f}) "
                  f"| Swing: {row['swing_rmse_persistence']:5.2f}->{row['swing_rmse_short_forecaster']:5.2f} "
                  f"| Clarke A: {za_p:.1f}%->{za_sf:.1f}%", flush=True)

    print("\n=== Evaluating Track 2: Insulin Resistance (1-Day vs 5-Day) ===", flush=True)
    meta = load_benchmark_metadata().set_index("subject")
    split = load_split(ROOT / "research/splits/shanghai_t2dm_v1.json")
    sh_eval_ids = set(split["eval_ids"])

    ir_rows = []
    for cohort, shard_rel in [("cgmacros", "data/processed/cgmacros.npz"),
                              ("hall", "data/processed/hall_2018.npz"),
                              ("shanghai_split", "data/processed/shanghai.npz")]:
        a = np.load(ROOT / shard_rel, allow_pickle=True)
        v, m, s = a["values"], a["mask"].astype(bool), a["subject_id"].astype(str)
        if cohort == "shanghai_split":
            keep = np.array([x in sh_eval_ids for x in s])
            v, m, s = v[keep], m[keep], s[keep]
        keep_cov = np.array([row_m.sum() >= 24 for row_m in m])
        v, m, s = v[keep_cov], m[keep_cov], s[keep_cov]

        lab = meta["ir_std_25"].reindex(s)
        valid = lab.notna().values
        v, m, s, yv = v[valid], m[valid], s[valid], lab.values[valid].astype(int)

        X_ctrl = control6(v, m)
        X_direct = direct_curve_features(v, m)
        X_gf = gf_model.extract_window_embedding(v, m, pool="mean_max")
        with torch.no_grad():
            vn = torch.from_numpy(np.where(m, (v - 120.0) / 40.0, 0.0)).float()
            mt = torch.from_numpy(m).bool()
            X_v3 = a3_model.encode(vn, mt).numpy()
            X_raw128 = a3_model.encode(vn, mt, pca_path=None).numpy()

        reps = {
            "control_6stat": X_ctrl,
            "direct_no_encoder": X_direct,
            "gluformer_tiny_128d": X_gf,
            "jepa_pure_128d": X_raw128,
            "cgmfm_v3": X_v3,
        }
        w_res, s5_res = {}, {}
        subj = pd.unique(s)
        ys = np.array([yv[s == u][0] for u in subj])

        for rname, Xmat in reps.items():
            c_reg = 0.2 if ("direct" in rname or "128d" in rname) else 1.0
            aps_w = []
            for seed in range(10):
                cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                for tr, te in cv.split(Xmat, yv, s):
                    if len(np.unique(yv[te])) < 2:
                        continue
                    sc = StandardScaler().fit(Xmat[tr])
                    clf = LogisticRegression(max_iter=1000, C=c_reg, class_weight="balanced", random_state=0)
                    clf.fit(sc.transform(Xmat[tr]), yv[tr])
                    aps_w.append(average_precision_score(yv[te], clf.predict_proba(sc.transform(Xmat[te]))[:, 1]))
            w_res[rname] = round(100 * float(np.mean(aps_w)), 2)

            Xs = np.stack([Xmat[s == u][:5].mean(axis=0) for u in subj])
            aps_s = []
            for seed in range(10):
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                for tr, te in cv.split(Xs, ys):
                    sc = StandardScaler().fit(Xs[tr])
                    clf = LogisticRegression(max_iter=1000, C=c_reg, class_weight="balanced", random_state=0)
                    clf.fit(sc.transform(Xs[tr]), ys[tr])
                    aps_s.append(average_precision_score(ys[te], clf.predict_proba(sc.transform(Xs[te]))[:, 1]))
            s5_res[rname] = round(100 * float(np.mean(aps_s)), 2)

        ir_rows.append({"cohort": cohort, "n_subjects": int(len(subj)), "n_pos": int(ys.sum()),
                        "window_24h": w_res, "multiday_5d": s5_res})
        print(f"  [{cohort:14s}] 24h: {w_res}", flush=True)
        print(f"  [{cohort:14s}] 5-d: {s5_res}", flush=True)

    out_path = ROOT / "research" / "figures" / "gluformer_and_forecaster_oct23.json"
    out_path.write_text(json.dumps({
        "gluformer_11cell": gf_cells,
        "track1_short_window_forecast": forecast_rows,
        "track2_ir_comparison": ir_rows,
    }, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
