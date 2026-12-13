#!/usr/bin/env python
"""Evaluate the bigger-A3 experiment and save its reproducible research report."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

import eval_harness as eh
from cgmfm.model import count_trainable_params
from diag_rank_gate import spectrum

ROOT = eh.ROOT
RUN = 'bigger_encoder_s42'
OUT = ROOT / 'models/eval/bigger_encoder'
SHARDS = [f'data/processed/{s}.npz' for s in ('big_ideas_lab', 'colas_2019', 'azt1d', 'manchester')]
COHORTS = ['cgmacros', 'shanghai_split', 'hall']
REFS = ['a3_masktoken', 'a3_masktoken_rep1', 'a3_masktoken_s42']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baseline_rows(name, seed):
    path = ROOT / f'models/eval/shanghai_split_baseline/{name}_seed{seed}.md'
    rows = []
    for line in path.read_text().splitlines():
        fields = [v.strip() for v in line.split('|')[1:-1]]
        if fields and fields[0] in COHORTS:
            rows.append(dict(cohort=fields[0], task=fields[1], n=int(fields[2]),
                             n_pos=int(fields[3]), n_dropped=int(fields[4]),
                             pr_auc_mean=float(fields[6].split()[0]),
                             handcrafted_pr_auc=float(fields[7].split()[0]),
                             k_folds=int(fields[9]), handcrafted_fold_scores=json.loads(fields[11])))
    assert len(rows) == 12, path
    return rows


def rank_metrics(name, device):
    ckpt_path = ROOT / f'models/checkpoints/{name}/best.pt'
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = eh.GlucoFMStyleJEPA(**ckpt.get('model_config', {})).to(device).eval()
    all_x, all_glucose, all_ids, metrics = [], [], [], {}
    for cohort in COHORTS:
        cfg = eh.COHORTS[cohort]
        shard = ROOT / cfg['shard']
        frame = eh.embed_subjects(model, shard, device)
        ids = eh.cohort_eval_ids(cfg)
        if ids is not None:
            frame = frame[frame.subject.isin(ids)]
        frame = frame.merge(eh.handcrafted_features(shard).rename(columns={'embedding': 'hc'}),
                            on='subject', validate='one_to_one')
        x = np.stack(frame.embedding)
        assert x.shape[1] == 128
        all_x.append(x)
        all_glucose.extend([f[0] for f in frame.hc])
        all_ids.extend(frame.subject.tolist())
        metrics[cohort] = spectrum(x)
    x = np.vstack(all_x).astype(np.float64)
    assert len(x) == 144
    pooled = spectrum(x)
    centered = x - x.mean(axis=0)
    _, sv, vt = np.linalg.svd(centered, full_matrices=False)
    p = sv**2 / (sv**2).sum()
    pooled['entropy_rank'] = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    pooled['pc1_mean_glucose_r2'] = float(np.corrcoef(centered @ vt[0], all_glucose)[0, 1]**2)
    metrics['pooled'] = pooled
    metrics['epoch'] = int(ckpt['epoch'])
    metrics['checkpoint_sha256'] = sha(ckpt_path)
    metrics['trainable_params'] = count_trainable_params(model)
    metrics['encoder_params'] = count_trainable_params(model.context_encoder)
    metrics['all_params'] = sum(p.numel() for p in model.parameters())
    np.savez_compressed(OUT / f'{name}_embeddings.npz', embeddings=x,
                        subject_id=np.array(all_ids), mean_glucose=np.array(all_glucose))
    print(f'{name}: rank={pooled["rank"]:.4f}, PC1={pooled["pc1"]:.4%}', flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='mps', choices=['cpu', 'mps', 'cuda'])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint = f'models/checkpoints/{RUN}/best.pt'
    last = torch.load(ROOT / f'models/checkpoints/{RUN}/last.pt', map_location='cpu', weights_only=False)
    assert last['epoch'] == 149, 'Finish all 150 epochs before evaluating.'
    assert last['args']['shards'] == SHARDS and last['args']['seed'] == 42
    assert last['model_config'] == dict(encoder_hidden=256, encoder_layers=6, encoder_heads=8, encoder_ff=256)
    results = []
    commands = []
    for seed in range(10):
        stem = OUT / f'{RUN}_seed{seed}'
        cmd = [sys.executable, '-u', str(ROOT / 'scripts/eval_harness.py'), '--checkpoint', checkpoint,
               '--pretrain-shards', *SHARDS, '--cohorts', *COHORTS, '--seed', str(seed),
               '--device', args.device, '--out', str(stem.with_suffix('.md')),
               '--json-out', str(stem.with_suffix('.json'))]
        commands.append(cmd)
        with stem.with_suffix('.log').open('w') as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        run = json.loads(stem.with_suffix('.json').read_text())['results']
        assert len(run) == 12
        results.append(run)
        print(f'Probe seed {seed}: 12-task mean={np.mean([r["pr_auc_mean"] for r in run]):.6f}', flush=True)
    (OUT / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    refs = {name: [baseline_rows(name, seed) for seed in range(10)] for name in REFS}
    for seed, run in enumerate(results):
        for name, rr in refs.items():
            for a, b in zip(run, rr[seed]):
                for k in ('cohort', 'task', 'n', 'n_pos', 'n_dropped', 'k_folds'):
                    assert a[k] == b[k], (seed, name, k)
                assert abs(a['handcrafted_pr_auc']-b['handcrafted_pr_auc']) < .000501
                assert np.allclose(a['handcrafted_fold_scores'], b['handcrafted_fold_scores'], atol=.000501, rtol=0)
    ranks = {name: rank_metrics(name, torch.device(args.device)) for name in [RUN, *REFS]}
    (OUT / 'rank_metrics.json').write_text(json.dumps(ranks, indent=2) + '\n')
    scores = np.array([[r['pr_auc_mean'] for r in run] for run in results])
    controls = np.array([[r['handcrafted_pr_auc'] for r in run] for run in results])
    ref_scores = np.array([[[r['pr_auc_mean'] for r in run] for run in refs[n]] for n in REFS])
    means = scores.mean(axis=1)
    pooled = ranks[RUN]['pooled']
    ref_rank_mean = np.mean([ranks[n]['pooled']['rank'] for n in REFS])
    ckpt = torch.load(ROOT / checkpoint, map_location='cpu', weights_only=False)
    train_log = (ROOT / f'logs/{RUN}.log').read_text()
    epochs = re.findall(r'^Epoch (\d{3}) .*$', train_log, re.M)
    assert list(map(int, epochs)) == list(range(150))
    epoch_lines = [line for line in train_log.splitlines() if line.startswith('Epoch ')]
    summary = dict(mean=float(means.mean()), sd=float(means.std()), delta_vs_0706=float(means.mean()-.706),
                   per_seed_mean=means.tolist(), ranks=ranks, params=ranks[RUN], args=ckpt['args'])
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = ['# Bigger A3 encoder', '',
             f'Date: {datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(timespec="seconds")}. '
             'Completed 150 epochs and all ten probe seeds. No commit or push.', '',
             f'**12-task mean PR-AUC: {means.mean():.3f} ± {means.std():.3f}**, '
             f'**{means.mean()-.706:+.3f} vs A3’s 0.706 baseline**. '
             f'Control: {controls.mean():.3f}. Beats control on '
             f'{int((scores.mean(0)>controls.mean(0)).sum())}/12 tasks (seed-mean per task).', '',
             f'**Subject effective rank: {pooled["rank"]:.3f}**, versus A3 reference mean '
             f'{ref_rank_mean:.3f} on the same 144 subjects. '
             f'PC1 carries {pooled["pc1"]:.2%} of variance; its squared correlation with mean glucose '
             f'is {pooled["pc1_mean_glucose_r2"]:.3f}.', '',
             '## Configuration and training', '',
             '- Encoder: 6 transformer layers, 256 hidden dimensions, 8 heads; A3 mask-token + hour + stream identity preserved.',
             '- Feed-forward width stays at A3’s 256; dropout stays 0.1. Predictor stays 1 layer, 128 hidden, 4 heads, FF 256; TD heads unchanged.',
             '- A learned 256→128 projection follows the online encoder and its EMA target. Both training losses and frozen probing use the projected 128-D latents. Original A3 uses identity here.',
             f'- Trainable parameters: **{ranks[RUN]["trainable_params"]:,}** vs A3 **{ranks[REFS[0]]["trainable_params"]:,}** '
             f'({ranks[RUN]["trainable_params"]/ranks[REFS[0]]["trainable_params"]:.2f}×). '
             f'Online encoder including projection: **{ranks[RUN]["encoder_params"]:,}**; '
             f'all stored parameters including the frozen EMA encoder: **{ranks[RUN]["all_params"]:,}**.',
             '- Data: original big_ideas_lab, colas_2019, azt1d, manchester shards; 3,057 days, 266 subjects; no Shanghai T2D shard and no synthetic data.',
             '- 150 epochs from scratch, seed 42, batch 128 (drop_last), AdamW lr 1e-4 / weight decay 1e-2, EMA 0.997, gradient clip 1.0, mask ratio 0.5–0.6, VICReg weights (0,0), num-workers 0. MPS FP32 / PyTorch 2.5.1.',
             f'- Best checkpoint: `{checkpoint}`, epoch **{ckpt["epoch"]}** (zero-based), selected by minimum epoch-average training loss **{ckpt["epoch_loss"]:.6f}**; `last.pt` is epoch 149.', '',
             'The learned output projection changes the scale of the latent targets, so absolute training loss is not directly comparable with A3. Checkpoint selection uses training loss only, never probe results.', '',
             '```text', epoch_lines[0], epoch_lines[-1], '```', '',
             '## Evaluation', '',
             'Unmodified probe/scoring protocol in `scripts/eval_harness.py`: cgmacros (45 subjects), shanghai_split (42), hall (57); probe seeds 0–9; StandardScaler fit within each training fold; balanced L2 logistic regression, C=1, max_iter=2000; 5 stratified subject folds (Shanghai obesity: 4). '
             'Mean is unweighted across 12 task means. ± values are population SD across probe seeds, not independent training replicates or confidence intervals. '
             'The original three A3 checkpoint reports supply the 0.706 comparison; their per-task data are stored to three decimals. '
             'Candidate scores are saved at full precision. Populations, folds and rounded control fold scores match all original reports.', '',
             '| Cohort | Task | N | A3 mean | A3 s42 | Bigger mean ± SD | Δ vs A3 | Control |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for i, row in enumerate(results[0]):
        base = ref_scores[:,:,i].mean()
        lines.append(f'| {row["cohort"]} | {row["task"]} | {row["n"]} | {base:.3f} | '
                     f'{ref_scores[2,:,i].mean():.3f} | {scores[:,i].mean():.3f} ± {scores[:,i].std():.3f} | '
                     f'{scores[:,i].mean()-base:+.3f} | {controls[:,i].mean():.3f} |')
    lines += [f'| **all** | **12-task mean** | | **{ref_scores.mean():.3f}** | **{ref_scores[2].mean():.3f}** | '
              f'**{means.mean():.3f} ± {means.std():.3f}** | **{means.mean()-.706:+.3f}** | **{controls.mean():.3f}** |', '',
              f'Matched training-seed comparison: {means.mean()-ref_scores[2].mean():+.3f} vs A3 s42. '
              'A shared seed does not match initialization or RNG consumption when architecture changes.', '',
              '| Probe seed | Bigger 12-task mean |', '|---|---:|']
    lines += [f'| {seed} | {value:.6f} |' for seed,value in enumerate(means)]
    lines += ['', '## Embedding rank', '',
              'Primary effective rank is the covariance participation ratio, `(sum eigenvalues)^2 / sum(eigenvalues^2)`, matching `diag_rank_gate.py`. '
              'Embeddings are frozen EMA outputs, mean-pooled over 48 tokens and then all days per subject, centered without per-dimension scaling. '
              'Shanghai is filtered to the same 42 eval subjects before rank computation. '
              'Rank and PCA are descriptive, unsupervised diagnostics on eval subjects; PCA is not used by the probes.', '',
              '| Checkpoint | Subjects | Effective rank | PC1 variance | PCs 90% | PCs 99% | PC1–mean glucose R² |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name in [*REFS,RUN]:
        r = ranks[name]['pooled']
        lines.append(f'| {name} | {r["n"]} | {r["rank"]:.3f} | {r["pc1"]:.2%} | {r["k90"]} | {r["k99"]} | {r["pc1_mean_glucose_r2"]:.3f} |')
    lines += ['', f'Candidate covariance-entropy effective rank, `exp(-sum(p log p))`: {pooled["entropy_rank"]:.3f} '
              '(a different definition; primary comparison above uses participation ratio).', '',
              '| Cohort | Bigger rank | A3 rank range |', '|---|---:|---:|']
    for c in COHORTS:
        rr=[ranks[n][c]['rank'] for n in REFS]
        lines.append(f'| {c} | {ranks[RUN][c]["rank"]:.3f} | {min(rr):.3f}–{max(rr):.3f} |')
    lines += ['', '## Interpretation', '', f'Effective rank changes from A3’s matched-subject mean {ref_rank_mean:.3f} to '
              f'{pooled["rank"]:.3f}; PC1 carries {pooled["pc1"]:.2%} of variance and tracks mean glucose '
              f'at R²={pooled["pc1_mean_glucose_r2"]:.3f}.', '',
              ('More capacity mainly preserves/refines the dominant one-dimensional glucose-level signal; '
               'it does not produce a substantially higher-dimensional representation.'
               if pooled['rank'] < 2 and pooled['pc1'] > .9 else
               'The rank and PC1 measurements above quantify how far the representation spreads beyond one direction.'), '',
              f'The probe mean changes by {means.mean()-.706:+.6f} vs the requested A3 baseline '
              f'and {means.mean()-ref_scores[2].mean():+.6f} vs A3 seed 42. '
              + ('There is no aggregate probe improvement in this run.' if means.mean() <= .706 else
                 'The aggregate probe mean improves in this run.'), '',
              f'The evaluated checkpoint is the epoch-{ckpt["epoch"]} training-loss minimum, although '
              'training completed all 150 epochs and the final checkpoint is also saved. '
              'The conclusion applies to that A3-style selected checkpoint; the final-epoch representation was not evaluated.' , '',
              'One new training run cannot establish a capacity effect across training seeds. Probe-seed variation only measures fold sensitivity on these fixed cohorts; Shanghai obesity has only four positives.', '',
              '## Reproduce and artifacts', '', '```bash',
              f'{sys.executable} -u scripts/pretrain_baseline.py \\',
              '  --shards ' + ' '.join(SHARDS) + ' \\',
              f'  --run-name {RUN} --epochs 150 --seed 42 --batch-size 128 \\',
              '  --lr 1e-4 --weight-decay 1e-2 --ema-momentum 0.997 \\',
              '  --vicreg-var-weight 0 --vicreg-cov-weight 0 --num-workers 0 --log-every 50 \\',
              '  --encoder-layers 6 --encoder-hidden 256 --encoder-heads 8 --encoder-ff 256 --device mps',
              f'{sys.executable} -u scripts/eval_bigger_encoder.py --device mps', '```', '',
              '- This evaluation driver invokes the harness separately for seeds 0–9; commands, reports, logs and full-precision JSON are in `models/eval/bigger_encoder/`.',
              '- Rank inputs: `models/eval/bigger_encoder/*_embeddings.npz`; outputs: `rank_metrics.json`, `summary.json`.',
              f'- Train logs: `logs/{RUN}.log` and `logs/{RUN}_stdout.log`.',
              '- Leakage guard passed: 0 overlap with 266 pretrain subjects in the four original shards.',
              '- Validation: old A3 state-dict keys, seeded initialization, encoding and losses are identical to pre-change code; legacy checkpoint strict loading passed. Bigger forward/backward, output dimension, projection gradients and EMA update passed.', '',
              '| Artifact | SHA-256 |', '|---|---|']
    paths=[checkpoint, f'models/checkpoints/{RUN}/last.pt', 'src/cgmfm/model.py',
           'scripts/pretrain_baseline.py', 'scripts/eval_harness.py', 'scripts/eval_bigger_encoder.py',
           'research/splits/shanghai_t2dm_v1.json',*SHARDS]
    lines += [f'| `{p}` | `{sha(ROOT/p)}` |' for p in paths]
    (ROOT/'research/notes/bigger_encoder.md').write_text('\n'.join(lines)+'\n')
    print(f'Report written. Mean={means.mean():.6f}; effective rank={pooled["rank"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
