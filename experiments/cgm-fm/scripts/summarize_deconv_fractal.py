#!/usr/bin/env python
"""Summarise models/eval/deconv_fractal/results_long.csv into markdown tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "models" / "eval" / "deconv_fractal"
res = pd.read_csv(D / "results_long.csv")
res["tid"] = res["cohort"] + "/" + res["task"]
main = res[~res["exploratory"]]
expl = res[res["exploratory"]]

# --- baseline reproduction vs stored spectral_temporal_v3 JSONs ---
rep = []
for ck in ["s42", "s0", "s1"]:
    for s in range(10):
        js = json.loads((ROOT / f"models/eval/spectral_temporal_v3/a3_masktoken_{ck}_seed{s}.json").read_text())
        ref = {f"{r['cohort']}/{r['task']}": r["pr_auc_mean"] for r in js["results"]}
        ours = main[(main.variant == "v3") & (main.ckpt == ck) & (main.seed == s)].set_index("tid")["pr_auc"]
        rep.append(max(abs(ours[k] - ref[k]) for k in ref))
print(f"baseline reproduction: max |dPR-AUC| vs stored v3 JSON = {max(rep):.2e}")

IR = ["cgmacros/insulin_resistance", "hall/insulin_resistance"]
OB = ["cgmacros/obesity", "shanghai_split/obesity", "hall/obesity"]
OB2 = ["cgmacros/obesity", "hall/obesity"]
SHOB = "shanghai_split/obesity"

# per (variant, ckpt, seed) 12-task mean
m12 = main.groupby(["variant", "ckpt", "seed"])["pr_auc"].mean().unstack("variant")
m11 = main[main.tid != SHOB].groupby(["variant", "ckpt", "seed"])["pr_auc"].mean().unstack("variant")
task = main.groupby(["variant", "tid"])["pr_auc"].mean().unstack("tid")
etask = expl.groupby(["variant", "tid"])["pr_auc"].mean().unstack("tid")

order = list(dict.fromkeys(res["variant"]))
base12 = m12["v3"]
rows = []
for v in order:
    d = m12[v] - base12
    d11 = m11[v] - m11["v3"]
    ck = m12[v].groupby("ckpt").mean()
    rows.append({
        "variant": v,
        "s42": ck["s42"], "s0": ck["s0"], "s1": ck["s1"],
        "12task": m12[v].mean(), "d12": d.mean(), "pos30": int((d > 1e-9).sum()), "neg30": int((d < -1e-9).sum()),
        "11task": m11[v].mean(), "d11": d11.mean(),
        "dIR": (task.loc[v, IR] - task.loc["v3", IR]).mean(),
        "dOB3": (task.loc[v, OB] - task.loc["v3", OB]).mean(),
        "dOB2": (task.loc[v, OB2] - task.loc["v3", OB2]).mean(),
        "dBeta": (etask.loc[v] - etask.loc["v3"]).mean(),
        "wins12": int((task.loc[v] - task.loc["v3"] > 0.002).sum()),
        "loss12": int((task.loc[v] - task.loc["v3"] < -0.002).sum()),
    })
summ = pd.DataFrame(rows)
summ.to_csv(D / "summary.csv", index=False)

def f(x, p=4, sign=False):
    return f"{x:+.{p}f}" if sign else f"{x:.{p}f}"

lines = ["| Variant | s42 | s0 | s1 | 3-ckpt 12-task | Δ12 vs v3 | (+/−)/30 | 11-task | Δ11 | ΔIR (2) | ΔObesity (3) | ΔObesity (2, no sh_ob) | Δβ-proxy (2, expl.) | task W/L (±0.002) |",
         "|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|"]
for r in rows:
    lines.append(f"| `{r['variant']}` | {f(r['s42'])} | {f(r['s0'])} | {f(r['s1'])} | **{f(r['12task'])}** | "
                 f"**{f(r['d12'], sign=True)}** | {r['pos30']}/{r['neg30']} | {f(r['11task'])} | {f(r['d11'], sign=True)} | "
                 f"{f(r['dIR'],3,True)} | {f(r['dOB3'],3,True)} | {f(r['dOB2'],3,True)} | {f(r['dBeta'],3,True)} | {r['wins12']}/{r['loss12']} |")
(D / "summary_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# per-task delta table
tids = list(task.columns)
hdr = "| Variant | " + " | ".join(t.replace("shanghai_split", "sh").replace("cgmacros", "cgm").replace("insulin_resistance", "IR").replace("hyperlipidemia", "lipid").replace("glucotype_severe", "gt_sev").replace("hypoglycemia", "hypo") for t in tids) + " | cgm/β | hall/β |"
pt = [hdr, "|---|" + "---:|" * (len(tids) + 2)]
pt.append("| `v3` (abs) | " + " | ".join(f"{task.loc['v3', t]:.3f}" for t in tids) + " | "
          + " | ".join(f"{etask.loc['v3', t]:.3f}" for t in etask.columns) + " |")
for v in order[1:]:
    pt.append(f"| `{v}` | " + " | ".join(f"{task.loc[v, t]-task.loc['v3', t]:+.3f}" for t in tids) + " | "
              + " | ".join(f"{etask.loc[v, t]-etask.loc['v3', t]:+.3f}" for t in etask.columns) + " |")
(D / "per_task_table.md").write_text("\n".join(pt) + "\n")
print("\n".join(pt))
print(expl.groupby("tid")[["n", "n_pos"]].first())

diag = json.loads((D / "diagnostics.json").read_text())
ops = list(diag["orthogonality"].keys())
dl = ["| Operator | Pretrain prior μ | ICC cgm | ICC sh | ICC hall | max |r| vs v3 functional | (with) | R² from v3 12-D |",
      "|---|---:|---:|---:|---:|---:|---|---:|"]
for k in ops:
    o = diag["orthogonality"][k]
    ic = diag["icc"]
    dl.append(f"| `{k}` | {diag['prior_mu'][k]:.3f} | {ic['cgmacros'][k]:.2f} | {ic['shanghai_split'][k]:.2f} | {ic['hall'][k]:.2f} | "
              f"{o['max_abs_r_func']:.2f} | `{o['max_r_with']}` ({o['r_signed']:+.2f}) | {o['r2_from_v3_12d']:.2f} |")
(D / "diag_table.md").write_text("\n".join(dl) + "\n")
print("\n".join(dl))

at = diag["label_assoc"]
keys = list(at.keys())
al = ["| Operator | " + " | ".join(k.replace("shanghai_split", "sh").replace("cgmacros", "cgm").replace("insulin_resistance", "IR").replace("hyperlipidemia", "lipid").replace("glucotype_severe", "gt_sev").replace("hypoglycemia", "hypo").replace("betacell_homab_low", "β") for k in keys) + " |",
      "|---|" + "---:|" * len(keys)]
for k in ops:
    al.append(f"| `{k}` | " + " | ".join(f"{at[t][k]:+.2f}" for t in keys) + " |")
(D / "assoc_table.md").write_text("\n".join(al) + "\n")
print("\n".join(al))
