"""
Unified CGM-FM System (`CGMFMSystem`):
Connects the two core capabilities scoped on Oct 23, 2026:
  1. Short-Window Causal Glucose Forecasting (`2 hours -> +5m .. +120m` trajectory),
     conditioned on the subject's causal multi-day metabolic profile (baseline drift,
     excursion persistence, and encoder state from prior days/hours) so the forecaster
     knows whether this specific person clears post-meal spikes quickly (insulin-sensitive)
     or slowly over 2-3 hours (insulin-resistant).
  2. Multi-Day Metabolic Phenotyping (`1 to 5+ days -> Insulin Resistance, Diabetes Risk,
     Glucotype Severe`), supporting both pure 128-D encoder `Mean+Max` pooling (when
     window/sample count n >> p) and hybrid `v3` (`4 PCA + 8 physical functionals`,
     which anchors absolute mg/dL calibration across sensors and small-N cohorts).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import GlucoFMStyleJEPA


class ProfileConditionedForecaster(nn.Module):
    """Causal 2-hour (24-step) multi-scale glucose forecaster conditioned on a
    causal subject metabolic profile vector `p_subj` (8-D physical + 4-D encoder PCA = 12-D).

    Why conditioning on `p_subj` helps at +60m and +120m:
      - An unconditioned 2h window only sees the current spike's upward slope; it cannot
        tell if the subject's baseline insulin sensitivity will turn the spike around at
        +45m (healthy) or keep rising through +90m and plateau at 220 mg/dL (insulin-resistant).
      - Furthermore, a person's multi-day baseline mean `mu_subj` provides the exact
        attractor toward which postprandial glucose relaxes over +60m..+120m (Ornstein-Uhlenbeck
        mean reversion `dG = -gamma * (G - mu_subj) dt`).
    """

    def __init__(self, hidden: int = 128, profile_dim: int = 12):
        super().__init__()
        self.hidden = hidden
        self.profile_dim = profile_dim
        # Per-step kinematic features (8-D):
        # [g_norm, g_minus_subj_base, dg_5m, dg_15m, dg_30m, accel, state_1h, event_1h]
        self.step_proj = nn.Linear(8, hidden)
        self.profile_proj = nn.Linear(profile_dim, hidden)
        self.pos_emb = nn.Parameter(torch.randn(1, 24, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=256,
            batch_first=True, activation="gelu", dropout=0.05,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + 24 + profile_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 24),
        )
        # Damped linear + mean-reverting skip connection: [24 lookback + 4 velocities + 2 reversion terms]
        self.linear_skip = nn.Linear(24 + 6, 24)

    @staticmethod
    def build_features(x_hist: torch.Tensor, profile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x_hist: (B, 24) in normalized units (g - 120)/40.
        profile: (B, 12) standardized causal subject profile where profile[:, 0] is
        normalized subject baseline glucose (mu_subj - 120)/40 and profile[:, 1] is SD/40."""
        subj_base = profile[:, 0:1]  # (B, 1)
        g_rel = x_hist - subj_base   # deviation from this subject's multi-day baseline
        dg1 = F.pad(x_hist[:, 1:] - x_hist[:, :-1], (1, 0))
        dg3 = F.pad(x_hist[:, 3:] - x_hist[:, :-3], (3, 0)) / 3.0
        dg6 = F.pad(x_hist[:, 6:] - x_hist[:, :-6], (6, 0)) / 6.0
        accel = F.pad(dg3[:, 3:] - dg3[:, :-3], (3, 0))
        k = torch.ones(1, 1, 12, device=x_hist.device, dtype=x_hist.dtype) / 12.0
        state = F.conv1d(F.pad(x_hist.unsqueeze(1), (11, 0)), k)[:, 0, :24]
        event = x_hist - state

        seq_feats = torch.stack([x_hist, g_rel, dg1, dg3, dg6, accel, state, event], dim=-1)  # (B, 24, 8)
        # Tail kinematics + subject mean-reversion pull (g_last - mu_subj) and interaction with persistence
        pull = x_hist[:, -1] - profile[:, 0]
        pull_ir = pull * profile[:, -1]  # interaction between deviation and integrated ACF persistence
        tail_vel = torch.stack([dg1[:, -1], dg3[:, -1], dg6[:, -1], accel[:, -1], pull, pull_ir], dim=-1)
        return seq_feats, tail_vel

    def forward(self, x_hist: torch.Tensor, profile: torch.Tensor) -> torch.Tensor:
        seq_feats, tail_vel = self.build_features(x_hist, profile)
        p_emb = self.profile_proj(profile).unsqueeze(1)  # (B, 1, H)
        h = self.encoder(self.step_proj(seq_feats) + p_emb + self.pos_emb)
        h_last = h[:, -1, :]
        h_mean = h.mean(dim=1)
        delta_nl = self.head(torch.cat([h_last, h_mean, x_hist, profile], dim=-1))
        delta_lin = self.linear_skip(torch.cat([x_hist, tail_vel], dim=-1))
        return x_hist[:, -1:] + delta_lin + 0.35 * delta_nl


def compute_causal_subject_profile(
    day_values: np.ndarray,
    day_masks: np.ndarray,
    day_sids: np.ndarray,
    jepa_model: GlucoFMStyleJEPA,
) -> np.ndarray:
    """Compute a 12-D causal metabolic profile for each day index i of subject s:
    uses strictly prior days (d < i) of the same subject when available, or falls
    back to the first observed hours of the current day (zero future leakage).
    Normalized so index 0 is (mu_subj - 120)/40."""
    N = len(day_values)
    vn = np.where(day_masks, (day_values - 120.0) / 40.0, 0.0)
    with torch.no_grad():
        vt = torch.from_numpy(vn).float()
        mt = torch.from_numpy(day_masks).bool()
        v3_all = jepa_model.encode(vt, mt).numpy()  # (N, 12): [4 PCA, mean, SD, <70, >180, max_dg, noc, acf30, acf3h]

    # Reorder so index 0 is normalized mean glucose (mean - 120)/40, index 1 is SD/40,
    # followed by the remaining 6 functionals and 4 PCA directions, and index -1 is acf_int_3h
    reordered = np.zeros_like(v3_all, dtype=np.float32)
    reordered[:, 0] = (v3_all[:, 4] - 120.0) / 40.0
    reordered[:, 1] = v3_all[:, 5] / 40.0
    reordered[:, 2:6] = v3_all[:, 6:10]
    reordered[:, 6] = (v3_all[:, 9] - 120.0) / 40.0
    reordered[:, 7:11] = v3_all[:, 0:4]
    reordered[:, 11] = v3_all[:, 11]

    causal_profiles = np.zeros_like(reordered)
    history_by_subj: dict[str, list[np.ndarray]] = {}
    for i in range(N):
        s = str(day_sids[i])
        past = history_by_subj.get(s, [])
        if len(past) > 0:
            causal_profiles[i] = np.mean(past[-5:], axis=0)
        else:
            # First day for this subject: only neutral population prior (0) for daily stats
            causal_profiles[i] = 0.0
        history_by_subj.setdefault(s, []).append(reordered[i])
    return causal_profiles


def compute_causal_window_profile(
    day_profile_prior: np.ndarray,
    day_v: np.ndarray,
    day_m: np.ndarray,
    t: int,
    has_prior_days: bool,
) -> np.ndarray:
    """Strictly causal subject profile at slot t of a day:
    - If prior days exist for this subject, uses the prior-days 12-D v3 profile,
      with baseline mean smoothly updated by the causal prefix day_v[:t].
    - If Day 1 (no prior days), estimates baseline mean & SD from the strictly
      causal prefix day_v[:t] (zero future leakage)."""
    prof = day_profile_prior.copy()
    prefix_g = day_v[:t][day_m[:t]]
    if len(prefix_g) >= 6:
        p_mean = (float(prefix_g.mean()) - 120.0) / 40.0
        p_sd = float(prefix_g.std()) / 40.0
        if has_prior_days:
            prof[0] = 0.7 * prof[0] + 0.3 * p_mean
            prof[1] = 0.7 * prof[1] + 0.3 * p_sd
        else:
            prof[0] = p_mean
            prof[1] = p_sd
    return prof


def compute_day_excursion_weights(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute a positive excursion-intensity weight per 24h window:
    days with stronger postprandial excursions (higher glycemic spread and
    30-min rate of change) receive up to 1.8x weight relative to flat days,
    because insulin resistance is revealed under carbohydrate challenge."""
    scores = []
    for dv, dm in zip(values, mask):
        g = dv[dm.astype(bool)]
        if len(g) < 12:
            scores.append(1.0)
            continue
        sd = float(g.std())
        diffs = np.abs(g[6:] - g[:-6]) / 30.0 if len(g) > 6 else np.array([0.5])
        rate90 = float(np.percentile(diffs, 90))
        q90_q10 = float(np.percentile(g, 90) - np.percentile(g, 10))
        scores.append(1.0 + 0.015 * sd + 0.25 * rate90 + 0.008 * q90_q10)
    return np.asarray(scores, dtype=np.float32)


def aggregate_multiday_representations(
    X_win: np.ndarray,
    values: np.ndarray,
    mask: np.ndarray,
    sids: np.ndarray,
    max_days: int = 5,
    mode: str = "excursion_weighted",
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate window-level embeddings `X_win` over up to `max_days` per subject.
    Modes:
      - 'mean': uniform average across up to `max_days` windows
      - 'excursion_weighted': 12-D excursion-weighted average across up to `max_days`
        windows (preserves exact dimension `p` for small-N cohorts while weighting
        high-excursion challenge days higher than flat fasting days)
      - 'mean_max': concat(mean, max) across up to `max_days` windows (GlucoFM Eq. 19)
      - 'peak_excursion': concat(excursion-weighted mean, peak-day max)
    Returns `(X_subj, unique_subjects)`."""
    subj = list(dict.fromkeys(sids.tolist()))
    exc_w = compute_day_excursion_weights(values, mask)
    Xs = []
    for s in subj:
        idx = np.where(sids == s)[0][:max_days]
        w_x = X_win[idx]
        w_e = exc_w[idx]
        w_norm = w_e / w_e.sum()
        if mode == "mean":
            vec = w_x.mean(axis=0)
        elif mode == "excursion_weighted":
            vec = (w_x * w_norm[:, None]).sum(axis=0)
        elif mode == "mean_max":
            vec = np.concatenate([w_x.mean(axis=0), w_x.max(axis=0)])
        elif mode == "peak_excursion":
            w_mean = (w_x * w_norm[:, None]).sum(axis=0)
            w_max = w_x.max(axis=0)
            vec = np.concatenate([w_mean, w_max])
        else:
            raise ValueError(f"Unknown multiday aggregation mode: {mode}")
        Xs.append(vec)
    return np.stack(Xs), np.array(subj)


class CGMFMSystem:
    """Unified interface wrapping the 3-seed 24h Phenotype Encoders (A3/A5)
    and the 3-seed 2h ProfileConditionedForecasters."""

    def __init__(self, jepa_models: dict[str, GlucoFMStyleJEPA], forecaster_models: dict[int, ProfileConditionedForecaster]):
        self.jepa_models = jepa_models
        self.forecaster_models = forecaster_models

    @classmethod
    def load_default(cls, root: Path, encoder_prefix: str = "a5_dist") -> "CGMFMSystem":
        jepa_models = {}
        for tag in ["s42", "s0", "s1"]:
            cand = root / "models" / "checkpoints" / f"{encoder_prefix}_{tag}" / "best.pt"
            if not cand.exists():
                cand = root / "models" / "checkpoints" / f"a3_masktoken_{tag}" / "best.pt"
            ckpt = torch.load(cand, map_location="cpu", weights_only=False)
            pca_cand = root / "models" / "pca" / f"a3_top4_{encoder_prefix}_{tag}.npz"
            pca_path = pca_cand if pca_cand.exists() else (root / "models" / "pca" / "a3_top4.npz")
            m = GlucoFMStyleJEPA(**ckpt.get("model_config", {}), pca_path=pca_path).eval()
            m.load_state_dict(ckpt["model"], strict=False)
            jepa_models[tag] = m

        forecaster_models = {}
        for seed in [42, 0, 1]:
            f_path = root / "models" / "checkpoints" / f"cgmfm_profile_forecaster_s{seed}" / "best.pt"
            if f_path.exists():
                fm = ProfileConditionedForecaster(hidden=128, profile_dim=12).eval()
                fm.load_state_dict(torch.load(f_path, map_location="cpu", weights_only=False)["model"])
                forecaster_models[seed] = fm
        return cls(jepa_models=jepa_models, forecaster_models=forecaster_models)

    @torch.no_grad()
    def encode_windows(self, values_mgdl: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
        vn = np.where(mask, (values_mgdl - 120.0) / 40.0, 0.0)
        v3_s, raw_s = [], []
        for m in self.jepa_models.values():
            v3_c, raw_c = [], []
            for i in range(0, len(vn), 256):
                vt = torch.from_numpy(vn[i:i + 256]).float()
                mt = torch.from_numpy(mask[i:i + 256]).bool()
                v3_c.append(m.encode(vt, mt).numpy())
                raw_c.append(m.encode(vt, mt, pca_path=None).numpy())
            v3_s.append(np.concatenate(v3_c))
            raw_s.append(np.concatenate(raw_c))
        v3_mean = np.mean(v3_s, axis=0)
        raw_mean = np.mean(raw_s, axis=0)
        return {"v3": v3_mean, "raw128": raw_mean, "stats8": v3_mean[:, -8:]}

    @torch.no_grad()
    def forecast_short_window(self, recent_2h_mgdl: np.ndarray, causal_profile_12d: np.ndarray) -> np.ndarray:
        """Predict next 24 five-minute steps (+5m .. +120m) in mg/dL from (B, 24) history and (B, 12) profile."""
        xh_norm = torch.from_numpy((np.clip(recent_2h_mgdl, 40.0, 450.0) - 120.0) / 40.0).float()
        prof_t = torch.from_numpy(causal_profile_12d).float()
        preds = [
            (fm(xh_norm, prof_t).numpy() * 40.0) + 120.0
            for fm in self.forecaster_models.values()
        ]
        return np.mean(preds, axis=0)

    def score_multiday_phenotypes(
        self,
        values_mgdl: np.ndarray,
        mask: np.ndarray,
        sids: np.ndarray,
        max_days: int = 5,
        mode: str = "excursion_weighted",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode daily windows into 12-D `v3` representations and aggregate over up to
        `max_days` per subject using `excursion_weighted` pooling."""
        enc = self.encode_windows(values_mgdl, mask)
        return aggregate_multiday_representations(enc["v3"], values_mgdl, mask, sids, max_days=max_days, mode=mode)


