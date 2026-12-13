"""
CGM-FM baseline: a reconstruction of GlucoFM's dual-stream JEPA
architecture (arXiv 2605.30865), reconstructed from the published
architecture description + hyperparameters in
research/papers/glucofm_paper_notes.md sections 1-4. Exact fusion-order
pseudocode was not published, so the token-fusion detail below is our
best-effort, clearly-commented reconstruction -- this IS the Q1 "baseline
reproduction" deliverable and the thing we'll validate against GlucoFM's
reported numbers before diverging into CGM-FM-specific improvements
(multi-day context, forecasting head, multimodal fusion).

Spec (matches GlucoFM exactly):
  - 24h window, dt=5min -> 288 grid steps -> 24 one-hour patches (12 steps each)
  - hidden dim 128, context encoder = 3-layer Transformer, 4 heads, ff 256
  - predictor = 1-layer Transformer
  - EMA target encoder, momentum 0.997
  - masking ratio in [0.5, 0.6]
  - trainable params ~0.72M (this reproduction should land close to that)
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import GRID_LEN, NUM_PATCHES, PATCH_LEN

HIDDEN = 128
HEADS = 4
FF = 256
ENCODER_LAYERS = 3
PREDICTOR_LAYERS = 1
EMA_MOMENTUM = 0.997
MASK_RATIO_RANGE = (0.5, 0.6)
DEFAULT_PCA_PATH = Path(__file__).resolve().parents[2] / "models" / "pca" / "a3_top4.npz"


def masked_moving_average(values: torch.Tensor, mask: torch.Tensor, window: int = 24) -> torch.Tensor:
    """State stream: mask-aware moving average over `window` grid steps
    (default 24 steps = 2h) so the slow trend ignores missing readings
    instead of being pulled toward the zero-fill."""
    v = values * mask
    kernel = torch.ones(1, 1, window, device=values.device) / window
    v_sum = F.conv1d(v.unsqueeze(1), kernel, padding=window // 2)[:, 0, :GRID_LEN]
    m_sum = F.conv1d(mask.float().unsqueeze(1), kernel, padding=window // 2)[:, 0, :GRID_LEN]
    return v_sum / m_sum.clamp_min(1e-3)


def masked_causal_gaussian(values: torch.Tensor, mask: torch.Tensor,
                           window: int = 24, sigma: float = 6.0) -> torch.Tensor:
    """Causal Gaussian state filter: at each 5-min slot t, weights only past
    observed readings s <= t within `window` steps using a Gaussian kernel."""
    v = (values * mask).unsqueeze(1)
    m = mask.float().unsqueeze(1)
    lags = torch.arange(window - 1, -1, -1, device=values.device, dtype=values.dtype)
    kernel = torch.exp(-0.5 * (lags / sigma) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, window)
    v_pad = F.pad(v, (window - 1, 0))
    m_pad = F.pad(m, (window - 1, 0))
    v_sum = F.conv1d(v_pad, kernel)[:, 0, :GRID_LEN]
    m_sum = F.conv1d(m_pad, kernel)[:, 0, :GRID_LEN]
    return v_sum / m_sum.clamp_min(1e-3)


def decompose(values: torch.Tensor, mask: torch.Tensor, causal_gaussian: bool = False):
    """Split a (B, 288) glucose grid into (state, event) streams."""
    state = masked_causal_gaussian(values, mask) if causal_gaussian else masked_moving_average(values, mask)
    event = (values - state) * mask
    return state, event


def compute_patch_stats(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mask-aware per-hour summary statistics (B, 24, 6):
    [mean, std, min, max, slope, obs_frac], invariant to 5-min vs 15-min sampling."""
    vp = patchify(values)           # (B, 24, 12)
    mp = patchify(mask.bool())      # (B, 24, 12)
    mf = mp.float()
    cnt = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (vp * mf).sum(dim=-1, keepdim=True) / cnt
    diff = (vp - mean) * mf
    std = torch.sqrt((diff * diff).sum(dim=-1, keepdim=True) / cnt + 1e-6)
    v_min = torch.where(mp, vp, torch.full_like(vp, 10.0)).min(dim=-1, keepdim=True).values
    v_max = torch.where(mp, vp, torch.full_like(vp, -10.0)).max(dim=-1, keepdim=True).values
    v_min = torch.where(mp.any(dim=-1, keepdim=True), v_min, torch.zeros_like(v_min))
    v_max = torch.where(mp.any(dim=-1, keepdim=True), v_max, torch.zeros_like(v_max))
    # Centered time index [-0.5, 0.5] across the 12 slots for rate-of-change slope
    t_idx = torch.linspace(-0.5, 0.5, PATCH_LEN, device=values.device, dtype=values.dtype).view(1, 1, PATCH_LEN)
    t_mean = (t_idx * mf).sum(dim=-1, keepdim=True) / cnt
    dt = (t_idx - t_mean) * mf
    slope = (dt * diff).sum(dim=-1, keepdim=True) / (dt * dt).sum(dim=-1, keepdim=True).clamp_min(1e-3)
    obs_frac = mf.mean(dim=-1, keepdim=True)
    return torch.cat([mean, std, v_min, v_max, slope, obs_frac], dim=-1)


def patchify(x: torch.Tensor) -> torch.Tensor:
    """(B, 288) -> (B, 24, 12)"""
    b = x.shape[0]
    return x.view(b, NUM_PATCHES, PATCH_LEN)


def patch_observed_frac(mask: torch.Tensor) -> torch.Tensor:
    """(B, 288) bool -> (B, 24) fraction observed per hourly patch."""
    return patchify(mask.float()).mean(dim=-1)


class DualStreamEncoder(nn.Module):
    """Embeds state + event hourly patches into a joint 48-token sequence
    (24 state tokens + 24 event tokens) with stream-type, hour-of-day, and
    missing-patch mask-token embeddings, then runs a shared Transformer
    encoder -- this is the "process both streams before combining" design
    from the GlucoFM writeup."""

    def __init__(self, hidden: int = HIDDEN, layers: int = ENCODER_LAYERS,
                 heads: int = HEADS, ff: int = FF,
                 causal_gaussian: bool = False, patch_stats: bool = False):
        super().__init__()
        self.hidden = hidden
        self.causal_gaussian = causal_gaussian
        self.patch_stats = patch_stats
        self.state_proj = nn.Linear(PATCH_LEN, hidden)
        self.event_proj = nn.Linear(PATCH_LEN, hidden)
        self.stat_proj = nn.Linear(6, hidden) if patch_stats else None
        self.stream_type_embed = nn.Embedding(2, hidden)
        self.hour_embed = nn.Embedding(NUM_PATCHES, hidden)
        self.mask_token = nn.Parameter(torch.zeros(hidden))
        nn.init.normal_(self.mask_token, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=ff,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        # Identity preserves A3's exact state dict and initialization sequence.
        # Wider encoders learn the same 128-D latent used by the A3 heads/probe.
        self.out_proj = nn.Linear(hidden, HIDDEN) if hidden != HIDDEN else nn.Identity()

    def encode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.encoder(tokens))

    def embed_tokens(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Build the raw (pre-encoder) 48-token sequence for a batch."""
        state, event = decompose(values, mask, causal_gaussian=self.causal_gaussian)
        state_patches = patchify(state)     # (B, 24, 12)
        event_patches = patchify(event)     # (B, 24, 12)
        obs_frac = patch_observed_frac(mask)  # (B, 24)
        fully_missing = obs_frac < 1e-6

        hours = torch.arange(NUM_PATCHES, device=values.device)
        hour_emb = self.hour_embed(hours)  # (24, H)

        if self.patch_stats and self.stat_proj is not None:
            # Normalize event energy for sparse/15-min patches so 15-min Libre matches 5-min Dexcom scale
            scale = (1.0 / obs_frac.clamp_min(1.0 / 12.0).sqrt()).unsqueeze(-1)
            event_patches = event_patches * scale
            p_stats = self.stat_proj(compute_patch_stats(values, mask))
            state_tok = self.state_proj(state_patches) + p_stats + hour_emb + self.stream_type_embed.weight[0]
            event_tok = self.event_proj(event_patches) + p_stats + hour_emb + self.stream_type_embed.weight[1]
        else:
            state_tok = self.state_proj(state_patches) + hour_emb + self.stream_type_embed.weight[0]
            event_tok = self.event_proj(event_patches) + hour_emb + self.stream_type_embed.weight[1]

        state_tok = torch.where(fully_missing.unsqueeze(-1), self.mask_token + hour_emb + self.stream_type_embed.weight[0], state_tok)
        event_tok = torch.where(fully_missing.unsqueeze(-1), self.mask_token + hour_emb + self.stream_type_embed.weight[1], event_tok)

        return torch.cat([state_tok, event_tok], dim=1)  # (B, 48, H)

    def forward(self, values: torch.Tensor, mask: torch.Tensor, keep_idx: torch.Tensor | None = None):
        tokens = self.embed_tokens(values, mask)  # (B, 48, H)
        if keep_idx is not None:
            tokens = torch.gather(tokens, 1, keep_idx.unsqueeze(-1).expand(-1, -1, self.hidden))
        return self.encode_tokens(tokens)


class Predictor(nn.Module):
    """1-layer Transformer predictor (I-JEPA style): takes visible context
    tokens + learnable query tokens at masked positions, predicts target
    latents for the masked positions only."""

    def __init__(self):
        super().__init__()
        self.query_token = nn.Parameter(torch.zeros(HIDDEN))
        nn.init.normal_(self.query_token, std=0.02)
        self.pos_embed = nn.Embedding(2 * NUM_PATCHES, HIDDEN)
        layer = nn.TransformerEncoderLayer(
            d_model=HIDDEN, nhead=HEADS, dim_feedforward=FF,
            batch_first=True, activation="gelu",
        )
        self.predictor = nn.TransformerEncoder(layer, num_layers=PREDICTOR_LAYERS)
        self.out_proj = nn.Linear(HIDDEN, HIDDEN)

    def forward(self, context_tokens: torch.Tensor, keep_idx: torch.Tensor, mask_idx: torch.Tensor):
        b, n_mask = mask_idx.shape
        query = self.query_token.expand(b, n_mask, HIDDEN) + self.pos_embed(mask_idx)
        ctx = context_tokens + self.pos_embed(keep_idx)
        seq = torch.cat([ctx, query], dim=1)
        out = self.predictor(seq)
        pred = out[:, -n_mask:, :]
        return self.out_proj(pred)


class TemporalDynamicsHead(nn.Module):
    """Lightweight transition network: predicts hour h+1's latent from hour
    h's latent, separately for state and event streams (the TD objective)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN)
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        # latents: (B, 24, H) for one stream -> predict next-hour latent
        return self.net(latents[:, :-1, :])  # (B, 23, H), predicts hours 1..23


class GlucoFMStyleJEPA(nn.Module):
    """Full pretraining model: online context encoder + predictor + TD heads,
    plus an EMA target encoder (no grad). Losses:
      - MCR (masked contextual latent pRediction): smooth-L1 between
        predictor output and EMA target latents at masked positions.
      - TD (temporal dynamics): smooth-L1 between transition-head output and
        EMA target latents at hour h+1, for state and event streams
        separately.
    """

    def __init__(self, vicreg_var_weight: float = 25.0, vicreg_cov_weight: float = 1.0,
                 encoder_hidden: int = HIDDEN, encoder_layers: int = ENCODER_LAYERS,
                 encoder_heads: int = HEADS, encoder_ff: int = FF,
                 pca_path: str | Path | None = DEFAULT_PCA_PATH,
                 causal_gaussian: bool = False, patch_stats: bool = False,
                 mask_before_filter: bool = False, dist_recon_weight: float = 0.0):
        super().__init__()
        self.mask_before_filter = mask_before_filter
        self.dist_recon_weight = dist_recon_weight
        self.model_config = dict(encoder_hidden=encoder_hidden, encoder_layers=encoder_layers,
                                 encoder_heads=encoder_heads, encoder_ff=encoder_ff)
        if causal_gaussian or patch_stats or mask_before_filter:
            self.model_config.update(causal_gaussian=causal_gaussian, patch_stats=patch_stats,
                                     mask_before_filter=mask_before_filter)
        self.context_encoder = DualStreamEncoder(
            hidden=encoder_hidden, layers=encoder_layers, heads=encoder_heads, ff=encoder_ff,
            causal_gaussian=causal_gaussian, patch_stats=patch_stats)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor()
        self.td_state = TemporalDynamicsHead()
        self.td_event = TemporalDynamicsHead()
        self.func_head = nn.Linear(HIDDEN, 8) if dist_recon_weight > 0.0 else None
        self.vicreg_var_weight = vicreg_var_weight
        self.vicreg_cov_weight = vicreg_cov_weight
        self.pca_path = Path(pca_path) if pca_path is not None else None
        self._pca_cache: dict[tuple[str, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}

    def _resolve_pca_path(self, pca_path: Path) -> Path:
        if pca_path.resolve() == DEFAULT_PCA_PATH.resolve():
            sig = self.target_encoder.mask_token.detach().cpu().numpy()[:8]
            for cand in sorted(pca_path.parent.glob("a3_top4_*.npz")):
                arr = np.load(cand, allow_pickle=True)
                if "encoder_signature" in arr.files and np.allclose(arr["encoder_signature"], sig, atol=1e-5):
                    return cand
        return pca_path

    def _get_pca_tensors(self, pca_path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        resolved = self._resolve_pca_path(pca_path).resolve()
        key = (str(resolved), device)
        if key not in self._pca_cache:
            arr = np.load(resolved, allow_pickle=True)
            mean = torch.from_numpy(arr["mean"].astype(np.float32)).to(device)
            components = torch.from_numpy(arr["components"].astype(np.float32)).to(device)
            func_mean = (
                torch.from_numpy(arr["func_mean"].astype(np.float32)).to(device)
                if "func_mean" in arr.files else None
            )
            self._pca_cache[key] = (mean, components, func_mean)
        return self._pca_cache[key]

    @staticmethod
    def compute_glycemic_functionals(values: torch.Tensor, mask: torch.Tensor,
                                     func_mean: torch.Tensor | None = None) -> torch.Tensor:
        """Compute 8 mask-aware daily glycemic functionals from normalized
        `(values, mask)` and shrink partial-coverage days toward the pretrain
        functional baseline `mu_pretrain + c_d * (f_d - mu_pretrain)`:
          [mean, SD, pct<70, pct>180, max 30-min |dG/dt|, nocturnal (00-06h) mean,
           acf_30m (lag-6 autocorrelation), acf_int_3h (0-3h integrated autocorrelation)]."""
        v_mgdl = values * 40.0 + 120.0
        m_bool = mask.bool()
        m_float = m_bool.float()
        n_obs = m_float.sum(dim=1)
        cov = n_obs / float(GRID_LEN)
        n_obs_safe = n_obs.clamp_min(1.0)

        mean = (v_mgdl * m_float).sum(dim=1) / n_obs_safe
        diff = (v_mgdl - mean.unsqueeze(1)) * m_float
        var = (diff * diff).sum(dim=1) / n_obs_safe
        std = torch.sqrt(var)

        pct_lt70 = ((v_mgdl < 70.0) & m_bool).float().sum(dim=1) / n_obs_safe
        pct_gt180 = ((v_mgdl > 180.0) & m_bool).float().sum(dim=1) / n_obs_safe

        # max 30-min |dG/dt| (6 five-minute grid steps = 30 min)
        valid_30m = m_bool[:, :-6] & m_bool[:, 6:]
        dg_abs = torch.where(
            valid_30m,
            (v_mgdl[:, 6:] - v_mgdl[:, :-6]).abs() / 30.0,
            torch.zeros_like(v_mgdl[:, 6:]),
        )
        max_dg_dt = dg_abs.max(dim=1).values

        # nocturnal (00-06h) mean (first 72 five-minute steps = 6 hours)
        m_noc = m_float[:, :72]
        n_noc = m_noc.sum(dim=1)
        noc_mean = (v_mgdl[:, :72] * m_noc).sum(dim=1) / n_noc.clamp_min(1.0)
        noc_mean = torch.where(n_noc > 0, noc_mean, mean)

        # Mask-aware normalized autocorrelation over lags 1..36 (5 min to 3 hours):
        # acf_30m = R(30 min) short-lag momentum; acf_int_3h = mean_{lag=1..36} max(0, R(lag))
        # postprandial excursion persistence integral (time-domain Wiener-Khinchin dual).
        var_safe = var.clamp_min(1.0)
        acf_lags = []
        for lag in range(1, 37):
            m_pair = m_float[:, :-lag] * m_float[:, lag:]
            n_pair = m_pair.sum(dim=1).clamp_min(1.0)
            c_lag = ((diff[:, :-lag] * diff[:, lag:]) * m_pair).sum(dim=1) / n_pair
            acf_lags.append(c_lag / var_safe)
        acf = torch.stack(acf_lags, dim=1)  # (B, 36)
        acf_30m = acf[:, 5]
        acf_int_3h = acf.clamp_min(0.0).mean(dim=1)

        feats = torch.stack(
            [mean, std, pct_lt70, pct_gt180, max_dg_dt, noc_mean, acf_30m, acf_int_3h],
            dim=1,
        )
        if func_mean is not None:
            mu = func_mean.unsqueeze(0)
            return mu + cov.unsqueeze(1) * (feats - mu)
        return feats * cov.unsqueeze(1)

    @torch.no_grad()
    def update_target_ema(self, momentum: float = EMA_MOMENTUM):
        for online_p, target_p in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            target_p.data.mul_(momentum).add_(online_p.data, alpha=1 - momentum)

    def sample_mask(self, batch_size: int, device):
        n_tokens = 2 * NUM_PATCHES  # 48
        ratio = torch.empty(1).uniform_(*MASK_RATIO_RANGE).item()
        n_mask = max(1, int(round(n_tokens * ratio)))
        perm = torch.argsort(torch.rand(batch_size, n_tokens, device=device), dim=1)
        mask_idx = perm[:, :n_mask]
        keep_idx = perm[:, n_mask:]
        return keep_idx, mask_idx

    def forward(self, values: torch.Tensor, mask: torch.Tensor):
        device = values.device
        b = values.shape[0]
        keep_idx, mask_idx = self.sample_mask(b, device)

        if self.mask_before_filter:
            # Zero out grid mask on hours where the state token is masked so the state filter
            # cannot leak masked hours into adjacent visible hours.
            hour_visible = torch.zeros(b, NUM_PATCHES, dtype=torch.bool, device=device)
            state_keep = keep_idx.clamp_max(NUM_PATCHES - 1)
            is_state = keep_idx < NUM_PATCHES
            hour_visible.scatter_(1, state_keep, is_state)
            mask_for_ctx = mask.bool() & hour_visible.repeat_interleave(PATCH_LEN, dim=1)
            ctx_tokens_pre = self.context_encoder.embed_tokens(values, mask_for_ctx)
            keep_tokens = torch.gather(ctx_tokens_pre, 1, keep_idx.unsqueeze(-1).expand(-1, -1, self.context_encoder.hidden))
        else:
            keep_tokens_base = self.context_encoder.embed_tokens(values, mask)
            keep_tokens = torch.gather(keep_tokens_base, 1, keep_idx.unsqueeze(-1).expand(-1, -1, self.context_encoder.hidden))

        full_tokens_online = self.context_encoder.embed_tokens(values, mask)
        context = self.context_encoder.encode_tokens(keep_tokens)  # (B, n_keep, H)

        pred_latents = self.predictor(context, keep_idx, mask_idx)  # (B, n_mask, H)

        with torch.no_grad():
            full_tokens_target = self.target_encoder.embed_tokens(values, mask)
            target_full = self.target_encoder.encode_tokens(full_tokens_target)  # (B, 48, H)
            target_latents = torch.gather(target_full, 1, mask_idx.unsqueeze(-1).expand(-1, -1, HIDDEN))

        mcr_loss = F.smooth_l1_loss(pred_latents, target_latents)

        with torch.no_grad():
            target_state = target_full[:, :NUM_PATCHES, :]
            target_event = target_full[:, NUM_PATCHES:, :]

        online_state = full_tokens_online[:, :NUM_PATCHES, :]
        online_event = full_tokens_online[:, NUM_PATCHES:, :]
        # run through online encoder fully (no masking) to get context latents for TD
        online_full_ctx = self.context_encoder.encode_tokens(full_tokens_online)
        online_state_ctx = online_full_ctx[:, :NUM_PATCHES, :]
        online_event_ctx = online_full_ctx[:, NUM_PATCHES:, :]

        td_state_pred = self.td_state(online_state_ctx)
        td_event_pred = self.td_event(online_event_ctx)
        # PyTorch 2.5 MPS Smooth L1 requires contiguous target slices.
        td_loss = F.smooth_l1_loss(td_state_pred, target_state[:, 1:, :].contiguous()) + \
            F.smooth_l1_loss(td_event_pred, target_event[:, 1:, :].contiguous())

        # anti-collapse regularization on the pooled day-level representation
        # (same pooling encode() uses at eval time) -- see vicreg_regularization
        # docstring for why this is needed.
        pooled = online_full_ctx.mean(dim=1)  # (B, H)
        var_loss, cov_loss = vicreg_regularization(pooled)
        vicreg_loss = self.vicreg_var_weight * var_loss + self.vicreg_cov_weight * cov_loss

        loss = mcr_loss + td_loss + vicreg_loss
        if self.dist_recon_weight > 0.0 and self.func_head is not None:
            with torch.no_grad():
                raw_f = self.compute_glycemic_functionals(values, mask, func_mean=None)
                f_off = torch.tensor([120.0, 25.0, 0.03, 0.15, 1.5, 115.0, 0.70, 0.40],
                                     device=device, dtype=values.dtype)
                f_scl = torch.tensor([30.0, 15.0, 0.06, 0.20, 0.8, 30.0, 0.20, 0.18],
                                     device=device, dtype=values.dtype)
                target_f = (raw_f - f_off) / f_scl
            pred_f_full = self.func_head(pooled)
            pred_f_ctx = self.func_head(context.mean(dim=1))
            dist_loss = 0.5 * (F.smooth_l1_loss(pred_f_full, target_f) + F.smooth_l1_loss(pred_f_ctx, target_f))
            loss = loss + self.dist_recon_weight * dist_loss
        return {"loss": loss, "mcr_loss": mcr_loss.detach(), "td_loss": td_loss.detach(),
                "var_loss": var_loss.detach(), "cov_loss": cov_loss.detach()}

    @torch.no_grad()
    def encode(self, values: torch.Tensor, mask: torch.Tensor,
               pca_path: str | Path | None = ...) -> torch.Tensor:
        """Frozen representation for downstream linear probing: mean-pooled
        target-encoder tokens over the full (unmasked) 48-token sequence,
        projected onto top-4 pretrain PCA components and concatenated with 8
        prior-shrunk glycemic functionals (4-D + 8-D = 12-D)."""
        tokens = self.target_encoder.embed_tokens(values, mask)
        ctx = self.target_encoder.encode_tokens(tokens)
        emb_128 = ctx.mean(dim=1)  # (B, 128)

        active_pca = self.pca_path if pca_path is ... else (Path(pca_path) if pca_path is not None else None)
        if active_pca is None:
            return emb_128

        pca_mean, pca_components, func_mean = self._get_pca_tensors(active_pca, values.device)
        pca_proj = (emb_128 - pca_mean) @ pca_components.T  # (B, 4)
        functionals = self.compute_glycemic_functionals(values, mask, func_mean=func_mean)  # (B, 8)
        return torch.cat([pca_proj, functionals], dim=1)  # (B, 12)


def vicreg_regularization(z: torch.Tensor, var_target: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """VICReg-style anti-collapse regularizer (Bardes et al. 2022): a hinge
    variance term keeps every embedding dimension spread out (std >=
    var_target), and a covariance term decorrelates dimensions from each
    other. Diagnosed need (2026-09-14): baseline_v0/v2 encode() outputs had
    effective rank ~9/128 and mean pairwise cosine similarity ~0.80 --
    classic representation collapse where the encoder satisfies the JEPA
    masked-latent loss via a near-constant shortcut instead of spreading
    information across the embedding. z: (B, D)."""
    b, d = z.shape
    if b <= 1:
        raise ValueError(f"vicreg_regularization requires batch size b > 1, got b={b}")
    z = z - z.mean(dim=0)
    std = torch.sqrt(z.var(dim=0) + eps)
    var_loss = torch.relu(var_target - std).mean()

    cov = (z.T @ z) / (b - 1)
    off_diag = cov.flatten()[1:].view(d - 1, d + 1)[:, :-1].flatten()
    cov_loss = off_diag.pow(2).sum() / d
    return var_loss, cov_loss


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
