# CGM-FM Compute-Ready Checklist (Fresh GPU Box / RunPod / Colab Pro)

## 1. Hardware & Storage Requirements

### Compute
- **Model footprint:** `625,536` trainable parameters (`1,029,760` total with EMA target branch; `src/cgmfm/model.py`).
- **VRAM needed:** `< 2 GB` FP32 at `batch_size=128` (`48` tokens of dim `128`). Any modern GPU (RTX 4090, A100, L4, T4, RTX 3090, or 2080 Ti) or Apple Silicon M3 (`mps`/`cpu`) fits the model with wide headroom.
- **Wall-clock reference (CPU smoke test):**
  - **RTX 4090:** `~3 minutes` for `120` epochs on `5,002` subject-days (`39` batches/epoch).
  - **Apple M3 CPU (`device=cpu`, `--num-workers 0`):** `1s/epoch` on `520` subject-days (`4` batches/epoch) and `8s/epoch` (`~16 minutes` for `120` epochs, `~20 minutes` for `150` epochs) on `3,056` subject-days (`23` batches/epoch, the exact size of the 4-dataset clean holdout corpus `baseline_v9_hallheldout`).

### Disk Volume
| Directory | Contents | Approx. Size | Citation |
|---|---|---|---|
| `data/raw/` | 7 wired datasets (`shanghai_t1dm_t2dm`, `big_ideas_lab`, `cgmacros` via Figshare CC BY 4.0, `colas_2019`, `hall_2018`, `azt1d`, `manchester_t1d_uom`) + extracted CSV/XLS/SQLite files | `~1.5 GB` (`~792 MB` archives + extracted trees; `~657.5 MB` for CGMacros zip, `~741 MB` for AZT1D zip) | `research/datasets/dataset_catalog.md:34-40,60-72` |
| `data/processed/` | Day-grid `.npz` shards + `pretrain_holdout/*.npz` + optional `synthetic_*.npz` | `< 100 MB` | `scripts/build_pretrain_corpus.py:255-290` |
| `models/checkpoints/` | `best.pt` and `last.pt` per run (`~4.2 MB` per checkpoint) | `< 100 MB` | `scripts/pretrain_baseline.py:195-201` |
| **Recommended Volume** | Current 7-dataset pipeline + scratch + logs | **`10 GB` minimum** (`50 GB+` if pulling D1NAMO `10.18 GB`, BIG IDEAs wearable zip `5 GB`, or AI-READI mini-set `180 GB`) | `research/datasets/dataset_catalog.md:42,50,90-91` |

---

## 2. Environment Setup (`requirements.txt`)

```bash
git clone <repo-url> cgmfm
cd cgmfm
git checkout eval-integrity

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install pinned dependencies (numpy==2.1.2, openpyxl==3.1.5, pandas==2.2.3,
# scikit-learn==1.5.2, torch==2.5.1)
pip install -r requirements.txt

# Required if Shanghai T2DM .xls (BIFF8) files are parsed via pandas.read_excel
pip install xlrd
```

---

## 3. Raw Data Placement (`data/raw/`)

Place or extract each dataset into the exact paths expected by `scripts/build_pretrain_corpus.py` and `scripts/eval_harness.py`:

```bash
mkdir -p data/raw

# 1. Shanghai T1DM + T2DM (~20 MB extracted; Figshare CC BY 4.0)
# Expects: data/raw/shanghai_t1dm_t2dm/extracted/**/Shanghai_T*DM/*.xls*
#      and data/raw/shanghai_t1dm_t2dm/extracted/**/Shanghai_T*DM_Summary.xlsx
mkdir -p data/raw/shanghai_t1dm_t2dm/extracted
curl -L "https://ndownloader.figshare.com/files/42966622" -o data/raw/shanghai_t1dm_t2dm/diabetes_datasets.zip
unzip -q data/raw/shanghai_t1dm_t2dm/diabetes_datasets.zip -d data/raw/shanghai_t1dm_t2dm/extracted

# 2. BIG IDEAs Lab (~2.5 MB CGM + Demographics; PhysioNet v1.1.2 Open Access)
# Expects: data/raw/big_ideas_lab/001/Dexcom_001.csv ... 016/Dexcom_016.csv
#      and data/raw/big_ideas_lab/Demographics.csv
wget -r -N -c -np -nH --cut-dirs=3 \
  -R "*.edf,*.avi,BVP*,EDA*,HR*,IBI*,TEMP*,ACC*" \
  -P data/raw/big_ideas_lab/ \
  https://physionet.org/files/big-ideas-glycemic-wearable/1.1.2/

# 3. Hall et al. 2018 (~6.2 MB; PLOS Biology S10 TSV + S14 SQLite)
# Expects: data/raw/hall_2018/hall2018_s010_data
#      and data/raw/hall_2018/s014_glucotype_clinical.sqlite
mkdir -p data/raw/hall_2018
curl -L "https://doi.org/10.1371/journal.pbio.2005143.s010" -o data/raw/hall_2018/s010.gz
gunzip -c data/raw/hall_2018/s010.gz > data/raw/hall_2018/hall2018_s010_data
curl -L "https://doi.org/10.1371/journal.pbio.2005143.s014" -o data/raw/hall_2018/s014_glucotype_clinical.sqlite

# 4. Colas et al. 2019 (~1.4 MB; PLOS ONE S1 zip)
# Expects: data/raw/colas_2019/extracted/**/case*.csv
mkdir -p data/raw/colas_2019/extracted
curl -L "https://doi.org/10.1371/journal.pone.0225817.s001" -o data/raw/colas_2019/s001.zip
unzip -q data/raw/colas_2019/s001.zip -d data/raw/colas_2019/extracted

# 5. AZT1D (~741 MB; Mendeley Data CC BY 4.0)
# Expects: data/raw/azt1d/extracted/AZT1D 2025/CGM Records/Subject N/Subject N.csv
mkdir -p data/raw/azt1d/extracted
# Download AZT1D_2025.zip from https://data.mendeley.com/datasets/gk9m674wcx/1 into data/raw/azt1d/
unzip -q data/raw/azt1d/AZT1D_2025.zip -d data/raw/azt1d/extracted

# 6. Manchester / T1D-UOM (~6.5 MB; GitHub / Zenodo CC BY 4.0)
# Expects: data/raw/manchester_t1d_uom/extracted/**/Glucose Data/UoMGlucose*.csv
mkdir -p data/raw/manchester_t1d_uom/extracted
curl -L "https://github.com/sharpic/ManchesterCSCoordinatedDiabetesStudy/archive/refs/heads/main.zip" \
  -o data/raw/manchester_t1d_uom/manchester.zip
unzip -q data/raw/manchester_t1d_uom/manchester.zip -d data/raw/manchester_t1d_uom/extracted
# Extract nested Glucose Data zip(s) if packaged inside the repo archive:
find data/raw/manchester_t1d_uom/extracted -name "*.zip" -execdir unzip -q -o {} \;

# 7. CGMacros (~657.5 MB; Figshare / Scientific Data CC BY 4.0 ONLY — never PhysioNet CC BY-NC-SA)
# Expects: data/raw/cgmacros/extracted/CGMacros/CGMacros-NNN/CGMacros-NNN.csv
#      and data/raw/cgmacros/extracted/CGMacros/bio.csv
mkdir -p data/raw/cgmacros/extracted
curl -L "https://ndownloader.figshare.com/files/56754167" -o data/raw/cgmacros/cgmacros_figshare.zip
unzip -q data/raw/cgmacros/cgmacros_figshare.zip -d data/raw/cgmacros/extracted
```

---

## 4. Zero-to-Training & Evaluation Commands

```bash
# Step 1: Smoke-test the model + training loop (no raw data needed)
python3 scripts/pretrain_baseline.py --synthetic --epochs 2 --batch-size 32 --num-workers 0

# Step 2: Build all evaluation shards in data/processed/*.npz
python3 scripts/build_pretrain_corpus.py --dataset all

# Step 3: Build leak-free pretraining shards in data/processed/pretrain_holdout/*.npz
# (Automatically excludes cgmacros_*, shanghai_*, and hall_* subjects)
python3 scripts/build_pretrain_corpus.py --dataset all --holdout-eval-cohorts

# Step 4: Pretrain baseline on the 4 held-out pretraining shards (59,076 hrs / 266 subjects)
python3 scripts/pretrain_baseline.py \
  --shards "data/processed/pretrain_holdout/*.npz" \
  --run-name baseline_v9_repro \
  --epochs 150 \
  --batch-size 128 \
  --lr 1e-4 \
  --vicreg-var-weight 25.0 \
  --vicreg-cov-weight 1.0

# Step 5: Run the 12-task / 3-cohort linear probe evaluation with provenance + append mode
python3 scripts/eval_harness.py \
  --checkpoint models/checkpoints/baseline_v9_repro/best.pt \
  --pretrain-shards "data/processed/pretrain_holdout/*.npz" \
  --seed 0 \
  --append \
  --out research/notes/eval_results.md
```
