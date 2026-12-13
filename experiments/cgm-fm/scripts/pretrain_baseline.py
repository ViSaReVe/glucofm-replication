#!/usr/bin/env python
"""
CGM-FM Q1 baseline pretraining -- reproduces GlucoFM's training recipe
(research/papers/glucofm_paper_notes.md section 4):
  batch 128, lr 1e-4, weight decay 1e-2, 120 epochs, EMA momentum 0.997,
  single GPU.

Usage:
  python scripts/pretrain_baseline.py --shards data/processed/*.npz --run-name baseline_v0
  python scripts/pretrain_baseline.py --synthetic --epochs 3   # smoke test, no real data needed
"""
from __future__ import annotations

import argparse
import glob
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cgmfm.data import GRID_LEN, CGMDayDataset, collate  # noqa: E402
from cgmfm.model import GlucoFMStyleJEPA, count_trainable_params, vicreg_regularization  # noqa: E402


class SyntheticCGMDataset(Dataset):
    """Generates plausible-looking glucose days (baseline + meal bumps +
    sensor noise + random missingness) so the training loop, masking, and
    EMA update can be validated end-to-end before real data lands."""

    def __init__(self, n_days: int = 2000, seed: int = 0):
        self.n_days = n_days
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_days

    def __getitem__(self, idx):
        rng = np.random.default_rng(idx)
        t = np.arange(GRID_LEN)
        baseline = 100 + 15 * np.sin(2 * np.pi * t / GRID_LEN - 1.2)
        vals = baseline.copy()
        for meal_hour in rng.choice([7, 12, 19], size=3, replace=False):
            center = meal_hour * 12 + rng.integers(-6, 6)
            amp = rng.uniform(30, 70)
            width = rng.uniform(10, 20)
            vals += amp * np.exp(-0.5 * ((t - center) / width) ** 2)
        vals += rng.normal(0, 4, size=GRID_LEN)
        vals = vals.astype(np.float32)

        mask = rng.random(GRID_LEN) > rng.uniform(0.0, 0.3)  # 0-30% missing
        values_norm = (vals - 120.0) / 40.0
        return {
            "values": torch.from_numpy(values_norm).float(),
            "mask": torch.from_numpy(mask).bool(),
            "subject_id": f"synthetic_{idx % 50}",
            "dataset": "synthetic",
        }


def build_loader(args) -> DataLoader:
    if args.synthetic:
        ds = SyntheticCGMDataset(n_days=args.synthetic_days)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                          collate_fn=None, drop_last=True)
    shard_paths = [Path(p) for pat in args.shards for p in glob.glob(pat)]
    if not shard_paths:
        raise SystemExit(f"No shards matched {args.shards}. Run scripts/build_pretrain_corpus.py first, "
                         f"or pass --synthetic for a smoke test.")
    ds = CGMDayDataset(shard_paths)
    alpha = getattr(args, "subject_balance_alpha", 0.0)
    if alpha and alpha > 0.0:
        counts: dict[tuple[str, str], int] = {}
        for rec in ds.days:
            key = (rec.dataset, rec.subject_id)
            counts[key] = counts.get(key, 0) + 1
        weights = torch.DoubleTensor([counts[(rec.dataset, rec.subject_id)] ** (-float(alpha)) for rec in ds.days])
        gen = torch.Generator()
        if args.seed is not None:
            gen.manual_seed(int(args.seed))
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(ds), replacement=True, generator=gen)
        return DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
                          collate_fn=collate, drop_last=True)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                      collate_fn=collate, drop_last=True)


def resolve_shard_lineage(init_ckpt: dict, current_shards: list[str], init_ckpt_path: str) -> list[str]:
    """Union parent checkpoint's recorded shards with the current run's shards.
    Fails loudly if the parent checkpoint has no recorded non-empty args['shards']."""
    parent_args = init_ckpt.get("args") if isinstance(init_ckpt, dict) else None
    parent_shards = parent_args.get("shards") if isinstance(parent_args, dict) else None
    if (not isinstance(parent_shards, (list, tuple))
            or not parent_shards
            or not all(isinstance(s, str) and s.strip() for s in parent_shards)):
        raise SystemExit(
            f"Parent checkpoint '{init_ckpt_path}' has no recorded args['shards']; "
            "refusing to fine-tune without full shard lineage."
        )
    return list(dict.fromkeys(list(parent_shards) + list(current_shards)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="*", default=[], help="glob(s) of data/processed/*.npz shards")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-days", type=int, default=2000)
    ap.add_argument("--run-name", default="baseline_v0")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--ema-momentum", type=float, default=0.997)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None,
                    help="explicit device; default selects CUDA if available, otherwise CPU")
    ap.add_argument("--vicreg-var-weight", type=float, default=25.0)
    ap.add_argument("--vicreg-cov-weight", type=float, default=1.0)
    ap.add_argument("--init-checkpoint", default=None,
                     help="path to a .pt checkpoint to fine-tune from, instead of training from scratch")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed Python/numpy/torch RNGs; default leaves the run unseeded")
    ap.add_argument("--encoder-hidden", type=int, default=128)
    ap.add_argument("--encoder-layers", type=int, default=3)
    ap.add_argument("--encoder-heads", type=int, default=4)
    ap.add_argument("--encoder-ff", type=int, default=256)
    ap.add_argument("--subject-balance-alpha", type=float, default=0.0,
                    help="if >0, weight each window from subject i with D_i days by w_i = D_i^(-alpha)")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(args.seed)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = Path(__file__).resolve().parents[1] / "models" / "checkpoints" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(__file__).resolve().parents[1] / "logs" / f"{args.run_name}.log"
    log_path.parent.mkdir(exist_ok=True)

    init_ckpt = None
    lineage_shards = list(args.shards)
    if args.init_checkpoint:
        init_ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        lineage_shards = resolve_shard_lineage(init_ckpt, args.shards, args.init_checkpoint)

    loader = build_loader(args)
    model = GlucoFMStyleJEPA(vicreg_var_weight=args.vicreg_var_weight,
                              vicreg_cov_weight=args.vicreg_cov_weight,
                              encoder_hidden=args.encoder_hidden, encoder_layers=args.encoder_layers,
                              encoder_heads=args.encoder_heads, encoder_ff=args.encoder_ff).to(device)
    if init_ckpt is not None:
        model.load_state_dict(init_ckpt["model"])
        print(f"Fine-tuning from checkpoint '{args.init_checkpoint}' (epoch {init_ckpt['epoch']})")
    n_params = count_trainable_params(model)
    opt = torch.optim.AdamW(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()) +
        list(model.td_state.parameters()) + list(model.td_event.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )

    def log(msg: str):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    log(f"=== CGM-FM baseline pretrain | run={args.run_name} | device={device} | "
        f"seed={args.seed if args.seed is not None else 'unseeded'} | "
        f"trainable_params={n_params:,} (GlucoFM ref: 720,000) | n_days={len(loader.dataset)} ===")

    # Capture the projected full-token latents used by the actual VICReg loss.
    captured_ctx: dict[str, torch.Tensor] = {}
    model.context_encoder.out_proj.register_forward_hook(
        lambda _mod, _inp, output: captured_ctx.__setitem__("online_full_ctx", output)
    )
    final_layer_params = list(model.context_encoder.encoder.layers[-1].parameters())

    best_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "mcr_loss": 0.0, "td_loss": 0.0, "var_loss": 0.0, "cov_loss": 0.0,
                   "w_var_loss": 0.0, "w_cov_loss": 0.0, "r_grad": 0.0}
        n_batches = 0
        for i, batch in enumerate(loader):
            values = batch["values"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            out = model(values, mask)
            if model.vicreg_var_weight > 0.0 or model.vicreg_cov_weight > 0.0:
                var_l, cov_l = vicreg_regularization(captured_ctx["online_full_ctx"].mean(dim=1))
                vicreg_l = model.vicreg_var_weight * var_l + model.vicreg_cov_weight * cov_l
                vic_grads = torch.autograd.grad(vicreg_l, final_layer_params, retain_graph=True)
            else:
                vic_grads = None

            opt.zero_grad(set_to_none=True)
            out["loss"].backward()

            if vic_grads is not None:
                norm_vic = torch.sqrt(sum(gv.detach().pow(2).sum() for gv in vic_grads)).item()
                norm_jepa = torch.sqrt(sum((p.grad.detach() - gv.detach()).pow(2).sum()
                                           for p, gv in zip(final_layer_params, vic_grads))).item()
                r_grad = norm_vic / max(norm_jepa, 1e-12)
            else:
                r_grad = 0.0

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            model.update_target_ema(args.ema_momentum)

            for k in ("loss", "mcr_loss", "td_loss", "var_loss", "cov_loss"):
                running[k] += out[k].item()
            running["w_var_loss"] += (model.vicreg_var_weight * out["var_loss"]).item()
            running["w_cov_loss"] += (model.vicreg_cov_weight * out["cov_loss"]).item()
            running["r_grad"] += r_grad
            n_batches += 1

            if (i + 1) % args.log_every == 0:
                log(f"  epoch {epoch:03d} step {i+1:04d} | loss {running['loss']/n_batches:.4f} "
                    f"(mcr {running['mcr_loss']/n_batches:.4f} td {running['td_loss']/n_batches:.4f} "
                    f"var {running['var_loss']/n_batches:.4f} [w={running['w_var_loss']/n_batches:.4f}] "
                    f"cov {running['cov_loss']/n_batches:.4f} [w={running['w_cov_loss']/n_batches:.4f}] "
                    f"| R_grad {running['r_grad']/n_batches:.4f})")

        denom = max(n_batches, 1)
        epoch_loss = running["loss"] / denom
        dt = time.time() - t0
        log(f"Epoch {epoch:03d} ({dt:.0f}s) | loss {epoch_loss:.4f} "
            f"(mcr {running['mcr_loss']/denom:.4f} td {running['td_loss']/denom:.4f} "
            f"var {running['var_loss']/denom:.4f} [w={running['w_var_loss']/denom:.4f}] "
            f"cov {running['cov_loss']/denom:.4f} [w={running['w_cov_loss']/denom:.4f}] "
            f"| R_grad {running['r_grad']/denom:.4f})")

        saved_args = {**vars(args), "shards": lineage_shards}
        ckpt = {"model": model.state_dict(), "epoch": epoch, "args": saved_args,
                "model_config": model.model_config, "epoch_loss": epoch_loss}
        torch.save(ckpt, run_dir / "last.pt")
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(ckpt, run_dir / "best.pt")
            log(f"  -> new best loss {best_loss:.4f} saved")

    log(f"=== done. best loss {best_loss:.4f}. checkpoints in {run_dir} ===")


if __name__ == "__main__":
    main()
