#!/usr/bin/env python
"""
Render 4 high-resolution diagnostic figures explaining how 0.7352 PR-AUC
is achieved, validation datasets, and prediction + ground-truth distributions.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "research" / "figures"
DATA_PATH = FIG_DIR / "eval_07352_details.json"

# Clean modern palette
C_NAVY = "#0F172A"
C_SLATE = "#475569"
C_MUTED = "#94A3B8"
C_LIGHT = "#F8FAFC"
C_GRID = "#E2E8F0"
C_BLUE = "#2563EB"
C_INDIGO = "#4F46E5"
C_TEAL = "#0D9488"
C_GREEN = "#16A34A"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_CORAL = "#E11D48"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.labelcolor": C_NAVY,
    "xtick.color": C_SLATE,
    "ytick.color": C_SLATE,
    "text.color": C_NAVY,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def plot_fig1_cohorts_and_gt(data: dict):
    tasks = data["tasks"]
    fig = plt.figure(figsize=(16, 7.8), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.28)

    # Left panel: Pretrain vs Validation Cohort Breakdown
    ax0 = fig.add_subplot(gs[0, 0])
    # Counts read from the four shards recorded in the 0.7352 checkpoints
    # (a3_masktoken_s42/s0/s1) and from the aligned eval frames.
    cohorts_summary = [
        ("Pretrain: AZT1D", 25, 1063, "#64748B", "Pretraining (Frozen)"),
        ("Pretrain: Manchester", 17, 1636, "#64748B", "Pretraining (Frozen)"),
        ("Pretrain: Colas 2019", 208, 208, "#64748B", "Pretraining (Frozen)"),
        ("Pretrain: Big Ideas Lab", 16, 150, "#64748B", "Pretraining (Frozen)"),
        ("Val: CGMacros (4 tasks)", 45, 533, C_BLUE, "Held-Out Eval"),
        ("Val: Shanghai split (3 tasks)", 42, 567, C_TEAL, "Held-Out Eval (12 T1D + 30 T2D)"),
        ("Val: Hall 2018 (5 tasks)", 57, 473, C_INDIGO, "Held-Out Eval"),
    ]
    y_pos = np.arange(len(cohorts_summary))[::-1]
    names = [c[0] for c in cohorts_summary]
    subjs = [c[1] for c in cohorts_summary]
    days = [c[2] for c in cohorts_summary]
    colors = [c[3] for c in cohorts_summary]

    bars = ax0.barh(y_pos, subjs, height=0.58, color=colors, alpha=0.9, edgecolor="none")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(names, fontsize=9.5, fontweight="bold")
    ax0.set_xlabel("Distinct subjects", fontsize=10, fontweight="bold")
    ax0.set_xlim(0, 360)
    ax0.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.6)
    ax0.set_axisbelow(True)
    ax0.axhline(2.5, color=C_NAVY, linestyle=":", linewidth=1.2, alpha=0.6)
    ax0.text(175, 2.68, "No shared subject IDs  ·  266 pretrain vs 144 eval",
             fontsize=8.3, fontweight="bold", color=C_NAVY, ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

    for bar, s, d in zip(bars, subjs, days):
        ax0.text(s + 1.8, bar.get_y() + bar.get_height() / 2,
                 f"{s} subj  ({d} CGM days)", va="center", ha="left", fontsize=8.8, color=C_NAVY, fontweight="medium")

    ax0.set_title("A. What the 0.7352 checkpoints were trained on, and what they were scored on\nPretrain: 4 shards, 266 subjects, 3,057 days. Eval: 144 subjects, 1,573 days.",
                  fontsize=11, fontweight="bold", loc="left", pad=12)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Right panel: Ground-Truth Class Distribution across 12 Tasks
    ax1 = fig.add_subplot(gs[0, 1])
    y_idx = np.arange(len(tasks))[::-1]
    n_pos = np.array([t["n_pos"] for t in tasks])
    n_neg = np.array([t["n_neg"] for t in tasks])
    n_drop = np.array([t["n_dropped"] for t in tasks])
    labels_y = [f"{t['short_name']}  [{t['clinical_rule']}]" for t in tasks]

    ax1.barh(y_idx, n_pos, height=0.62, color=C_TEAL, label="Ground-Truth Positive (y = 1)")
    ax1.barh(y_idx, n_neg, left=n_pos, height=0.62, color="#CBD5E1", label="Ground-Truth Negative (y = 0)")
    ax1.barh(y_idx, n_drop, left=n_pos + n_neg, height=0.62, color="#F8FAFC",
             edgecolor="#94A3B8", hatch="///", label="Missing Lab Dropped (NaN guard)")

    for i, t in enumerate(tasks):
        yi = y_idx[i]
        tot = t["n"] + t["n_dropped"]
        prev_pct = 100.0 * t["prevalence"]
        flag = "  [4 pos -> 4-fold CV]" if t["n_pos"] < 5 else ""
        drop_txt = f", {t['n_dropped']} NaN dropped" if t["n_dropped"] > 0 else ""
        ax1.text(tot + 1.0, yi,
                 f"{t['n_pos']}/{t['n']} pos ({prev_pct:.1f}%){drop_txt}{flag}",
                 va="center", ha="left", fontsize=8.4, color=C_NAVY, fontweight="medium")
        if t["n_pos"] >= 6:
            ax1.text(t["n_pos"] / 2, yi, f"{t['n_pos']}", va="center", ha="center",
                     fontsize=8, color="white", fontweight="bold")
        if t["n_neg"] >= 6:
            ax1.text(t["n_pos"] + t["n_neg"] / 2, yi, f"{t['n_neg']}", va="center", ha="center",
                     fontsize=8, color=C_NAVY)

    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(labels_y, fontsize=8.8, fontweight="bold")
    ax1.set_xlabel("Validation Cohort Subjects per Task", fontsize=10, fontweight="bold")
    ax1.set_xlim(0, 86)
    ax1.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    ax1.set_title("B. Ground-Truth Label Distribution & Clinical Thresholds (12 Tasks)\n(Mean Positive Prevalence = 38.4% across 12 Tasks; 41.0% ex. Shanghai Obesity)",
                  fontsize=11, fontweight="bold", loc="left", pad=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.suptitle("Validation sets behind 0.7352, and the ground-truth counts on each task",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.text(0.18, 0.02,
             "Shanghai T2D pretraining (70 subjects) and the BrisT1D / HUPA add were separate runs. They are not in this score. Colas is one day per subject.",
             fontsize=8.2, color=C_SLATE)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.87, bottom=0.10)
    out = FIG_DIR / "fig1_val_cohorts_groundtruth.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Rendered {out}")


def plot_fig2_pred_vs_gt_distributions(data: dict):
    tasks = data["tasks"]
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 11.2), dpi=220)
    axes = axes.flatten()
    rng = np.random.default_rng(42)

    for idx, t in enumerate(tasks):
        ax = axes[idx]
        subjs = t["subjects"]
        p_neg = np.array([s["p_v3"] for s in subjs if s["y"] == 0])
        p_pos = np.array([s["p_v3"] for s in subjs if s["y"] == 1])

        # Boxplot + jittered strip plot of individual validation subjects
        bp = ax.boxplot(
            [p_neg, p_pos],
            positions=[0, 1],
            widths=0.42,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=C_NAVY, linewidth=2.0),
            boxprops=dict(linewidth=1.0),
            whiskerprops=dict(color=C_SLATE, linewidth=1.0),
            capprops=dict(color=C_SLATE, linewidth=1.0),
        )
        bp["boxes"][0].set_facecolor("#CBD5E1")
        bp["boxes"][0].set_alpha(0.65)
        bp["boxes"][1].set_facecolor("#99F6E4" if t["beats_control"] else "#FDE68A")
        bp["boxes"][1].set_alpha(0.75)

        # Jittered subject points
        j_neg = rng.uniform(-0.13, 0.13, size=len(p_neg))
        j_pos = rng.uniform(-0.13, 0.13, size=len(p_pos))
        ax.scatter(np.zeros_like(p_neg) + j_neg, p_neg, s=26, color="#475569", alpha=0.82,
                   edgecolors="white", linewidths=0.4, zorder=4, label="y=0 (Neg)")
        ax.scatter(np.ones_like(p_pos) + j_pos, p_pos, s=30,
                   color=C_TEAL if t["beats_control"] else C_AMBER, alpha=0.90,
                   edgecolors="white", linewidths=0.5, zorder=5, label="y=1 (Pos)")

        # Connect class means with a dashed line
        m_neg = t["pred_dist_v3"]["neg_mean"]
        m_pos = t["pred_dist_v3"]["pos_mean"]
        ax.plot([0, 1], [m_neg, m_pos], color=C_NAVY, linestyle="--", linewidth=1.2, marker="D", markersize=4.5, zorder=6)
        ax.axhline(0.5, color="#94A3B8", linestyle=":", linewidth=0.9, alpha=0.7)

        # Annotate means and separation gap
        gap = t["pred_dist_v3"]["separation_gap"]
        ax.text(0, -0.11, f"μ₀={m_neg:.2f}", ha="center", va="top", fontsize=7.8, color=C_SLATE, fontweight="bold")
        ax.text(1, -0.11, f"μ₁={m_pos:.2f}", ha="center", va="top", fontsize=7.8,
                color=C_TEAL if t["beats_control"] else C_AMBER, fontweight="bold")

        badge_color = C_GREEN if t["beats_control"] else C_AMBER
        sign = "+" if t["delta_vs_control"] >= 0 else ""
        ax.set_title(
            f"{t['short_name']}\n"
            f"v3 PR-AUC: {t['v3_pr_auc_mean']:.3f} vs Ctrl {t['control_pr_auc_mean']:.3f} ({sign}{t['delta_vs_control']:.3f})",
            fontsize=9.0, fontweight="bold", color=C_NAVY, pad=6
        )
        ax.text(0.5, 1.03, f"Δμ = +{gap:.2f}  |  ROC-AUC = {t['oof_roc_auc_v3']:.2f}",
                ha="center", va="bottom", fontsize=7.6, color=badge_color, fontweight="bold",
                transform=ax.get_xaxis_transform())

        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"GT Neg (y=0)\nn={t['n_neg']}", f"GT Pos (y=1)\nn={t['n_pos']}"], fontsize=8.2, fontweight="bold")
        ax.set_ylim(-0.18, 1.08)
        ax.set_xlim(-0.45, 1.45)
        if idx % 4 == 0:
            ax.set_ylabel("Out-of-Fold P(y = 1 | x)", fontsize=8.8, fontweight="bold")
        ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Out-of-Fold Predicted Probability vs. Ground-Truth Class Distributions Across All 12 Tasks\n"
        "(Each dot = 1 held-out validation subject averaged over 3 checkpoints × 10 StratifiedKFold CV seeds; balanced LogisticRegression probe)",
        fontsize=12.8, fontweight="bold", y=0.98
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.06, hspace=0.46, wspace=0.25)
    out = FIG_DIR / "fig2_prediction_vs_groundtruth_distributions.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Rendered {out}")


def plot_fig3_pr_curves(data: dict):
    tasks = data["tasks"]
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 11.0), dpi=220)
    axes = axes.flatten()

    for idx, t in enumerate(tasks):
        ax = axes[idx]
        rec = np.array(t["pr_curves"]["recall_grid"])
        v3_m = np.array(t["pr_curves"]["v3"]["mean"])
        v3_s = np.array(t["pr_curves"]["v3"]["std"])
        hc_m = np.array(t["pr_curves"]["control"]["mean"])
        r128_m = np.array(t["pr_curves"]["raw128"]["mean"])
        prev = t["prevalence"]

        ax.fill_between(rec, np.clip(v3_m - v3_s, 0, 1), np.clip(v3_m + v3_s, 0, 1),
                        color=C_BLUE, alpha=0.16, label="v3 ±1 SD (30 runs)")
        ax.plot(rec, v3_m, color=C_BLUE, linewidth=2.2, label=f"A3-TopK v3 ({t['v3_pr_auc_mean']:.3f})")
        ax.plot(rec, r128_m, color=C_INDIGO, linewidth=1.4, linestyle="-.", alpha=0.85,
                label=f"128-D A3 ({t['raw128_pr_auc_mean']:.3f})")
        ax.plot(rec, hc_m, color=C_AMBER, linewidth=1.7, linestyle="--",
                label=f"6-Stat Ctrl ({t['control_pr_auc_mean']:.3f})")
        ax.axhline(prev, color=C_MUTED, linewidth=1.1, linestyle=":",
                   label=f"Prevalence ({prev:.2f})")

        status = "BEATS CTRL" if t["beats_control"] else "TRAILS CTRL"
        badge_bg = "#DCFCE7" if t["beats_control"] else "#FEF3C7"
        badge_fg = "#166534" if t["beats_control"] else "#92400E"
        sign = "+" if t["delta_vs_control"] >= 0 else ""
        ax.text(0.04, 0.08, f"{status} ({sign}{t['delta_vs_control']:.3f})",
                transform=ax.transAxes, fontsize=7.6, fontweight="bold", color=badge_fg,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor="none"))

        ax.set_title(f"{t['short_name']}  (pos={t['n_pos']}/{t['n']})", fontsize=9.2, fontweight="bold", pad=5)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        if idx >= 8:
            ax.set_xlabel("Recall (Sensitivity)", fontsize=8.5, fontweight="bold")
        if idx % 4 == 0:
            ax.set_ylabel("Precision (PPV)", fontsize=8.5, fontweight="bold")
        ax.grid(True, color=C_GRID, linestyle="--", linewidth=0.5)
        ax.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.88, edgecolor="#E2E8F0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Precision–Recall Curves Across All 12 Tasks: A3-TopK v3 (0.7352) vs. 128-D A3 Base (0.7096) vs. 6-Stat Control (0.6678)\n"
        "(Curves averaged over 3 checkpoints × 10 StratifiedKFold seeds = 30 out-of-fold evaluations; shaded band = ±1 SD)",
        fontsize=12.5, fontweight="bold", y=0.98
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.06, hspace=0.38, wspace=0.22)
    out = FIG_DIR / "fig3_pr_curves_12tasks.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Rendered {out}")


def plot_fig4_how_07352_achieved(data: dict):
    tasks = data["tasks"]
    # Directions 1-4 are the Hadamard-rotated top-4 components stored in
    # models/pca/a3_top4_*.npz. They are not raw PC1-PC4 and have no
    # physiological names. The eight statistics are func_names in that file.
    feat_names = [
        "Dir 1", "Dir 2", "Dir 3", "Dir 4",
        "Mean", "SD", "% < 70", "% > 180",
        "Max 30m rate", "Overnight mean", "ACF 30 min", "ACF 0-3 h",
    ]

    fig = plt.figure(figsize=(16.5, 10.5), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.0, 1.15], hspace=0.36, wspace=0.25)

    # Panel A: Step-by-step progression waterfall (How 0.7352 is achieved)
    ax0 = fig.add_subplot(gs[0, 0])
    # All four bars are the same three frozen checkpoints, rescored 20 Oct 2026.
    # They are alternative inputs to the probe, not a training timeline.
    steps = [
        ("6-stat\ncontrol", 0.6677, C_AMBER, "Handcrafted 6-D"),
        ("Encoder\nalone, 128-D", 0.7097, C_INDIGO, "Raw mean-pool"),
        ("8 stats,\nno model", 0.7148, "#0284C7", "Trace statistics only"),
        ("v3 readout\n4 dir + 8 stats", 0.7352, C_BLUE, "Champion"),
    ]
    x_pos = np.arange(len(steps))
    vals = [s[1] for s in steps]
    cols = [s[2] for s in steps]
    bars = ax0.bar(x_pos, vals, width=0.58, color=cols, alpha=0.92)
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels([s[0] for s in steps], fontsize=8.2, fontweight="bold")
    ax0.set_ylim(0.55, 0.86)
    ax0.set_ylabel("12-Task Mean PR-AUC", fontsize=9.5, fontweight="bold")
    ax0.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.6)
    ax0.set_axisbelow(True)

    for bar, s in zip(bars, steps):
        ax0.text(bar.get_x() + bar.get_width() / 2, s[1] + 0.012,
                 f"{s[1]:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_NAVY)

    ax0.set_title("A. Same frozen checkpoints, four different inputs to the probe\n8 stats beat the encoder alone. Adding 4 encoder directions takes 0.7148 to 0.7352.",
                  fontsize=10.5, fontweight="bold", loc="left", pad=10)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panel B: 12-D Standardized Probe Coefficient Heatmap across 12 Tasks
    ax1 = fig.add_subplot(gs[0, 1])
    coef_mat = np.array([t["mean_standardized_coef_12d"] for t in tasks])  # (12 tasks, 12 features)
    im = ax1.imshow(coef_mat, cmap="RdBu_r", aspect="auto", vmin=-1.35, vmax=1.35)
    ax1.set_xticks(np.arange(len(feat_names)))
    ax1.set_xticklabels(feat_names, rotation=32, ha="right", fontsize=7.8, fontweight="bold")
    ax1.set_yticks(np.arange(len(tasks)))
    ax1.set_yticklabels([t["short_name"] for t in tasks], fontsize=8.0, fontweight="bold")
    ax1.axvline(3.5, color=C_NAVY, linewidth=1.8, linestyle="--")
    ax1.text(1.5, -0.7, "4 encoder directions", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_INDIGO)
    ax1.text(7.5, -0.7, "8 glucose statistics, computed from the trace", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.03, pad=0.02)
    cbar.set_label("Standardized probe weight", fontsize=8.0, fontweight="bold")
    ax1.set_title("B. Probe weights per task\nRed pushes toward the positive class. Directions 1-4 are a rotation of the top 4 components, not raw PCs.",
                  fontsize=10.5, fontweight="bold", loc="left", pad=18)

    # Panel C: Per-Task Grouped Bar Comparison across all 12 tasks
    ax2 = fig.add_subplot(gs[1, :])
    x = np.arange(len(tasks))
    w = 0.20
    prev_v = [t["prevalence"] for t in tasks]
    ctrl_v = [t["control_pr_auc_mean"] for t in tasks]
    s8_v = [t["stats8_pr_auc_mean"] for t in tasks]
    v3_v = [t["v3_pr_auc_mean"] for t in tasks]

    ax2.bar(x - 1.5 * w, prev_v, width=w, color="#CBD5E1", label="Ground-Truth Prevalence (Chance = 0.384)")
    ax2.bar(x - 0.5 * w, ctrl_v, width=w, color=C_AMBER, alpha=0.88, label="6-Stat Handcrafted Control (0.668)")
    ax2.bar(x + 0.5 * w, s8_v, width=w, color="#0284C7", alpha=0.88, label="8-Stat v3 Functionals Only — No Model (0.715)")
    ax2.bar(x + 1.5 * w, v3_v, width=w, color=C_BLUE, label="v3: 4 encoder directions + 8 stats (0.7352, wins 10/12)")

    for i, t in enumerate(tasks):
        top_y = max(ctrl_v[i], s8_v[i], v3_v[i])
        diff = t["delta_vs_control"]
        col = C_GREEN if diff > 0 else C_RED
        sign = "+" if diff > 0 else ""
        ax2.text(x[i] + 1.5 * w, v3_v[i] + 0.012, f"{v3_v[i]:.3f}\n({sign}{diff:.3f})",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)

    ax2.set_xticks(x)
    ax2.set_xticklabels([t["short_name"].replace(" · ", "\n") for t in tasks], fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Task PR-AUC (5-Fold CV × 10 Seeds)", fontsize=9.5, fontweight="bold")
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", ncol=4, fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax2.set_title("C. Per-Task Ablation Breakdown: Prevalence Floor vs. 6-Stat Control vs. 8-Stat Only vs. A3-TopK v3 Combined",
                  fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("How 0.7352 is produced: the probe inputs, and the score on each task",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.90, bottom=0.08)
    out = FIG_DIR / "fig4_how_07352_achieved_ablation.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Rendered {out}")


def plot_summary_pack(data: dict):
    """Three images sized to be readable as standalone images. Counts and scores
    are the 20 Oct 2026 rescore of a3_masktoken_s42/s0/s1."""
    tasks = data["tasks"]

    # 1. Pretrain vs validation cohorts
    fig, ax = plt.subplots(figsize=(11.2, 6.2), dpi=200)
    rows = [
        ("Pretrain  AZT1D", 25, 1063, "#64748B"),
        ("Pretrain  Manchester", 17, 1636, "#64748B"),
        ("Pretrain  Colas 2019", 208, 208, "#64748B"),
        ("Pretrain  Big Ideas Lab", 16, 150, "#64748B"),
        ("Eval  CGMacros, 4 tasks", 45, 533, C_BLUE),
        ("Eval  Shanghai split, 3 tasks", 42, 567, C_TEAL),
        ("Eval  Hall 2018, 5 tasks", 57, 473, C_INDIGO),
    ]
    y = np.arange(len(rows))[::-1]
    bars = ax.barh(y, [r[1] for r in rows], height=0.62, color=[r[3] for r in rows])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11, fontweight="bold")
    ax.set_xlabel("Distinct subjects", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 420)
    ax.axhline(2.5, color=C_NAVY, linestyle=":", linewidth=1.1)
    ax.text(210, 2.72, "No shared subject IDs", fontsize=10, fontweight="bold", ha="center", color=C_NAVY)
    for bar, (_, n, days, _) in zip(bars, rows):
        ax.text(n + 6, bar.get_y() + bar.get_height() / 2, f"{n} subjects, {days} days",
                va="center", fontsize=10, color=C_NAVY)
    ax.set_title("What the 0.7352 checkpoints were trained on, and what they were scored on\n"
                 "Pretrain: 4 shards, 266 subjects, 3,057 days.   Eval: 3 cohorts, 144 subjects, 1,573 days.",
                 fontsize=12, fontweight="bold", loc="left", pad=12)
    ax.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(0.12, 0.02,
             "Shanghai T2D pretraining (70) and the BrisT1D / HUPA add were separate runs and are not in this score. Colas is one day per subject.",
             fontsize=9, color=C_SLATE)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.84, bottom=0.12)
    out = FIG_DIR / "summary_1_cohorts.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Rendered {out}")

    # 2. Ground truth counts
    fig, ax = plt.subplots(figsize=(12.4, 7.2), dpi=200)
    y = np.arange(len(tasks))[::-1]
    n_pos = np.array([t["n_pos"] for t in tasks])
    n_neg = np.array([t["n_neg"] for t in tasks])
    n_drop = np.array([t["n_dropped"] for t in tasks])
    ax.barh(y, n_pos, height=0.66, color=C_TEAL, label="Positive")
    ax.barh(y, n_neg, left=n_pos, height=0.66, color="#CBD5E1", label="Negative")
    ax.barh(y, n_drop, left=n_pos + n_neg, height=0.66, color="#F8FAFC",
            edgecolor="#94A3B8", hatch="///", label="Missing lab, dropped")
    labels = []
    for t in tasks:
        labels.append(t["short_name"].replace(" · ", "\n"))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, fontweight="bold")
    for i, t in enumerate(tasks):
        extra = ""
        if t["n_dropped"]:
            extra += f", {t['n_dropped']} dropped"
        if t["n_pos"] < 5:
            extra += ", 4-fold"
        ax.text(t["n"] + t["n_dropped"] + 1.2, y[i],
                f"{t['n_pos']} / {t['n']} positive ({100 * t['prevalence']:.0f}%){extra}\n{t['clinical_rule']}",
                va="center", fontsize=8.4, color=C_NAVY)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Subjects", fontsize=11, fontweight="bold")
    ax.set_title("Ground truth on the 12 tasks\nMean positive rate 38%. Shanghai obesity has 4 positives.",
                 fontsize=13, fontweight="bold", loc="left", pad=10)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    ax.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.86, bottom=0.08)
    out = FIG_DIR / "summary_2_groundtruth.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Rendered {out}")

    # 3. How the number is produced, plus per-task scores
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(12.6, 8.4), dpi=200,
                                   gridspec_kw={"height_ratios": [1, 1.7]})
    names = ["6-stat control", "Encoder alone\n128-D", "8 stats\nno model", "v3 readout\n4 directions + 8 stats"]
    vals = [0.6677, 0.7097, 0.7148, 0.7352]
    cols = [C_AMBER, C_INDIGO, "#0284C7", C_BLUE]
    bars = ax0.bar(np.arange(4), vals, width=0.62, color=cols)
    for bar, v in zip(bars, vals):
        ax0.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax0.set_xticks(np.arange(4))
    ax0.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax0.set_ylim(0.58, 0.82)
    ax0.set_ylabel("12-task mean PR-AUC", fontsize=10, fontweight="bold")
    ax0.set_title("Same three checkpoints. Only the probe inputs change.\n"
                  "The 8 statistics beat the encoder. The 4 encoder directions add the last 0.020.",
                  fontsize=12, fontweight="bold", loc="left")
    ax0.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.6)
    ax0.set_axisbelow(True)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    x = np.arange(len(tasks))
    w = 0.2
    ax1.bar(x - 1.5 * w, [t["prevalence"] for t in tasks], width=w, color="#CBD5E1", label="Prevalence")
    ax1.bar(x - 0.5 * w, [t["control_pr_auc_mean"] for t in tasks], width=w, color=C_AMBER, label="6-stat control")
    ax1.bar(x + 0.5 * w, [t["stats8_pr_auc_mean"] for t in tasks], width=w, color="#0284C7", label="8 stats, no model")
    ax1.bar(x + 1.5 * w, [t["v3_pr_auc_mean"] for t in tasks], width=w, color=C_BLUE, label="v3")
    short = ["CGM\nDiabetes", "CGM\nIR", "CGM\nLipids", "CGM\nObesity",
             "SH\nHypo", "SH\nLipids", "SH\nObesity", "Hall\nDiabetes",
             "Hall\nGlucotype", "Hall\nIR", "Hall\nLipids", "Hall\nObesity"]
    for i, t in enumerate(tasks):
        d = t["delta_vs_control"]
        ax1.text(x[i] + 1.5 * w, t["v3_pr_auc_mean"] + 0.015,
                 f"{t['v3_pr_auc_mean']:.3f}\n({d:+.3f})",
                 ha="center", va="bottom", fontsize=7,
                 color=C_GREEN if d > 0 else C_RED, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("PR-AUC", fontsize=10, fontweight="bold")
    ax1.set_title("Per task. The number in parentheses is v3 minus the 6-stat control. Two tasks are still behind.",
                  fontsize=11, fontweight="bold", loc="left")
    ax1.legend(loc="upper right", ncol=4, fontsize=8.5, frameon=True)
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    fig.suptitle("How 0.7352 PR-AUC is produced", fontsize=14, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.07, hspace=0.42)
    out = FIG_DIR / "summary_3_how.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Rendered {out}")


def main():
    data = json.loads(DATA_PATH.read_text())
    plot_fig1_cohorts_and_gt(data)
    plot_fig2_pred_vs_gt_distributions(data)
    plot_fig3_pr_curves(data)
    plot_fig4_how_07352_achieved(data)
    plot_summary_pack(data)


if __name__ == "__main__":
    main()
