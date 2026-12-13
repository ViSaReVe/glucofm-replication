# CGM-FM Dataset Catalog

Compiled 2026-09-14. Goal: catalog every publicly known CGM dataset suitable for (a) self-supervised
pretraining and/or (b) the 7-task phenotype-classification / postprandial-response downstream benchmark
that GlucoFM (arXiv 2605.30865) uses, so CGM-FM can exceed GlucoFM's **109,066 hours / 477 participants**
pretraining corpus and match or exceed its eval protocol. See `research/papers/glucofm_notes.md` for the
full GlucoFM technical breakdown this catalog is built to beat.

**Note on scope**: this catalog was assembled by parallel research passes in one session (hence a few
redundant/duplicate raw downloads of the same small files — harmless). A separate, out-of-scope
side effect of that session — a git repo, planning docs, `src/cgmfm/`,
`scripts/pretrain_baseline.py`, a smoke-tested model skeleton, and a published Claude Artifact — was
**not requested** by this data-collection task and was not created by the process that wrote this file;
it is flagged separately for the project owner to review, not treated as authoritative context here.

## Legend
- **Access**: `OPEN` = direct download, no login/registration. `REG` = free account/registration required but
  no formal DUA review (e.g., PhysioNet open-access tier, GitHub). `DUA` = formal Data Use Agreement /
  credentialed access / approval process required.
- **Downloaded**: whether this research pass has already pulled the
  data into `data/raw/`.

---

## License compliance

- **CGMacros** must be ingested via the Figshare / Scientific Data release (**CC BY 4.0**), never the PhysioNet mirror (**CC BY-NC-SA 4.0**). Done Oct 21, 2026. `data/raw/cgmacros/CGMacros.zip` is the Figshare file ([DOI 10.6084/m9.figshare.29733005.v1](https://doi.org/10.6084/m9.figshare.29733005.v1), file 56754167, 657,529,467 bytes, MD5 `a86735b86634a5025cfb9ec1bd0dd513`). The earlier PhysioNet-sourced copy was byte-identical, so the processed shard and every result built on it are unchanged.
- **`uc_ht_t1dm` parser TODO is license-blocked.** Its companion paper is **CC BY-NC-ND 4.0**. Do not build that parser for commercial use.

## 1. Pretraining-suitable datasets (unlabeled or lightly-labeled CGM traces)

| Dataset | Host | Participants | CGM Hours (approx.) | Population | Interval | Meal/Insulin/Activity/Labs | Access | Downloaded? | Size on disk |
|---|---|---|---|---|---|---|---|---|---|
| **ShanghaiT1DM + ShanghaiT2DM** | [Figshare collection](https://figshare.com/collections/Diabetes_Datasets_ShanghaiT1DM_and_ShanghaiT2DM/6310860) | 12 T1DM + 100 T2DM = 112 | ~3–14 days/patient; GlucoFM reports 12,414h (pretrain split, T2DM only) + 15,634h (eval split) | T1D, T2D | 15 min (some 5 min) | Meals (diet), insulin doses, non-insulin agents, capillary BG, blood ketone, labs (lipids, HbA1c-adjacent) in summary sheets | **OPEN** (Figshare, no login) | **YES** | `data/raw/shanghai_t1dm_t2dm/` — `data.zip` (3.4MB) + `diabetes_datasets.zip` (3.7MB), extracted (~20MB total) |
| **BIG IDEAs Lab Glycemic Variability & Wearable Device Data** | [PhysioNet v1.1.2](https://physionet.org/content/big-ideas-glycemic-wearable/1.1.2/) | 16 | ~3,017h (per GlucoFM) | Healthy/high-normoglycemic | 5 min (Dexcom G6) | Food log (photos+macros), HbA1c + gender in Demographics.csv, wearable PPG/EDA/accel/HR/temp (not downloaded — too large) | **OPEN** (PhysioNet open-access, no login for wget) | **YES** (CGM + food log + demographics only; full 5GB wearable-signal zip skipped, URL noted below) | `data/raw/big_ideas_lab/` — 2.5MB (34 files: Dexcom_*.csv, Food_Log_*.csv ×16, Demographics.csv, LICENSE.txt) |
| **CGMacros** | Figshare / Scientific Data release (**CC BY 4.0**). Do not use the [PhysioNet v1.0.0](https://physionet.org/content/cgmacros/1.0.0/) mirror (**CC BY-NC-SA 4.0**). | 45 (15 healthy, 16 pre-diabetes, 14 T2D) | ~10 days × 45 ≈ 450 subject-days; GlucoFM eval-split reports 21,374h | Healthy, prediabetic, T2D | Dual sensor: Libre Pro 15 min + Dexcom G6 Pro 5 min | Meal photos + macros (known composition), activity tracker, labs (blood panel), gut microbiome profile, anthropometrics | **OPEN via Figshare / Scientific Data (CC BY 4.0) only.** PhysioNet mirror is CC BY-NC-SA 4.0 and must not be ingested. | **YES** — Figshare release, downloaded Oct 21, 2026; MD5 `a86735b86634a5025cfb9ec1bd0dd513` | `data/raw/cgmacros/CGMacros.zip` (657 MB) + `extracted/`; provenance in `data/raw/cgmacros/PROVENANCE.md` |
| **Colas et al. 2019 (healthy/non-diabetic France)** | [PLOS ONE 10.1371/journal.pone.0225817](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0225817), S1 File | 208 (17 developed T2D during follow-up) | ~9,544h (per GlucoFM) | Healthy at baseline, mixed outcome | iPro2 (Medtronic), 5 min | Age, sex, BMI, glycaemia, HbA1c, follow-up T2D outcome label | **OPEN** (PLOS supplementary file, no login) | **YES** | `data/raw/colas_2019/` — `s001.zip` (688KB) + `extracted/` |
| **Hall et al. 2018 "Glucotypes" (Stanford/Snyder lab)** | [PLOS Biology 10.1371/journal.pbio.2005143](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.2005143), S1/S5 Data | 57 | ~7,090h (GlucoFM eval split) | Healthy + pre-diabetic (non-diagnosed) | Dexcom G4, 5 min | A1c, BMI, fasting glucose, OGTT, SSPG (insulin resistance proxy), hs-CRP, standardized-meal timestamps, **glucotype label** | **OPEN** (PLOS supplementary, no login) | **YES** | `data/raw/hall_2018/` — `s010.gz` (765KB) + decompressed `hall2018_s010_data` (5.7MB) |
| **AZT1D (Arizona/Mayo Clinic T1D)** | [Mendeley Data](https://data.mendeley.com/datasets/gk9m674wcx/1) / [arXiv 2506.14789](https://arxiv.org/abs/2506.14789) | 25 | ~26,707h | T1D on automated insulin delivery (AID) | Dexcom G6 Pro, 5 min | Insulin (bolus/basal via Tandem t:slim X2), carb intake, device mode (regular/sleep/exercise) | **OPEN** (Mendeley Data, no login) | **YES** | `data/raw/azt1d/AZT1D_2025.zip` (~741MB) |
| **UC_HT_T1DM (Chile)** | [GitHub — fisiologiacuantitativauc/UC_HT_T1DM](https://github.com/fisiologiacuantitativauc/UC_HT_T1DM) | 20 (11 healthy, 9 T1D) | Not yet computed — multi-day per subject | Healthy + T1D | Medtronic Guardian 3, 5 min | Heart rate, steps, carbs (IGAR), insulin (T1D only) | **License-blocked for commercial use.** Companion paper is CC BY-NC-ND 4.0. Do not build the `uc_ht_t1dm` parser. | **YES** (files on disk; parser TODO is license-blocked) | `data/raw/uc_ht_t1dm/` — 7.3MB (glucose/HR/steps/carbs/IGAR xlsx per subject) |
| **UCI "Diabetes Data Set" (classic 70-patient insulin/glucose)** | [UCI ML Repo](https://archive.ics.uci.edu/dataset/34/diabetes) | 70 | Low-frequency SMBG, not true CGM (4/day typical) | T1D | Event-based, not continuous | Insulin dose events, meal-adjacent glucose readings | **OPEN** | **YES** | `data/raw/uci_diabetes/` — 448KB, `diabetes-data.tar.Z` extracted |
| **D1NAMO** | [Zenodo 1421616](https://zenodo.org/records/1421616) (full multimodal, `D1NAMO.tgz`) | 29 (20 healthy, 9 T1D) | 3–4 days/subject, 5-min CGM | Healthy + T1D | 5 min | ECG, breathing, accelerometry, annotated food photos | **OPEN** (Zenodo, no login) | **PARTIAL** — full archive is **10.18GB, over the 2GB single-file cap, not downloaded**; UC_HT_T1DM (above) is a distinct but related lighter dataset from the same research area already acquired. Full D1NAMO URL: `https://zenodo.org/record/1421616/files/D1NAMO.tgz` |
| **"Wear-CGM" (GlucoFM's private Google/Fitbit corpus)** | Google-internal (IRB Pro00059582, Pro00069880) | 192 | 75,330h (**69% of GlucoFM's entire pretraining corpus**) | Not disclosed | Dexcom G6 Pro, 5 min | Unknown | **PRIVATE — not obtainable.** This is GlucoFM's single largest data advantage; CGM-FM must out-aggregate it from public sources instead. | NO | — |
| **T1DiabetesGranada** | [Zenodo/DigiBug, Spain](https://digibug.ugr.es/handle/10481/91561) | 736 | **257,780 patient-days** (~6.2M hours if continuous — likely the single largest public T1D CGM cohort found) | T1D | Not fully confirmed (likely 5–15 min, real-world clinical CGM) | Demographics, biochemical parameters (labs), 4-year longitudinal span | **DUA** (Zenodo — sign in, accept DUA, justify use) | NO | — |
| **DiaTrend** | [Synapse syn38187184](https://doi.org/10.7303/syn38187184) | 54 | 27,561 CGM-days ≈ 661,000h raw (5-min Dexcom/Abbott/Medtronic) | T1D + T2D | 5 min | Insulin pump (basal/bolus), carb logs, pump settings (I:C ratio) | **DUA** (Synapse — certified user + Intended Data Use statement) | NO | — |
| **T1DEXI (Type 1 Diabetes Exercise Initiative)** | [Vivli PR00008428](https://doi.org/10.25934/PR00008428) | ~497 | 4 weeks × 497 ≈ high tens-of-thousands of hours | T1D, adults on AID/pump/MDI | 5 min (various CGMs) | Structured exercise sessions, AID/pump data, activity | **DUA** (Vivli data-request + Helmsley/NIDDK approval) | NO | Apply — high priority (see §3) |
| **ReplaceBG** | [Jaeb public.jaeb.org/dataset/546](https://public.jaeb.org/dataset/546) | 208 | 6-month RCT, paired CGM+SMBG | T1D adults | 5 min (Dexcom) | Carb data, SMBG | **DUA** (Jaeb Data Use Agreement) | NO | — |
| **Jaeb/T1D Exchange public dataset library** (TIGHT, PEDAP, AIDE T1D, CLVer, IOBP2, GLAM, DCLP3/DCLP5, iDCL) | [public.jaeb.org](https://public.jaeb.org/datasets/diabetes) | Varies (100s–1000s across trials) | Large aggregate — many are 6-month RCTs with dense CGM | T1D (pediatric, adult, pregnancy subsets) | 5 min (Dexcom/Tandem Control-IQ) | Insulin (AID system logs), some with lipid/HbA1c labs | Mixed — several listed as directly downloadable ZIPs, others require DUA; **verify per-study before assuming OPEN** | NO | High-value cluster — see §3 |
| **Tidepool Big Data Donation Project** | [tidepool.org/bigdata](https://www.tidepool.org/bigdata) | 1,100+ donated datasets | Unknown aggregate (likely very large — multi-year real-world pump+CGM) | T1D + T2D, real-world donors | 5 min (mixed devices) | Insulin pump, CGM, meal bolus calculator entries | **DUA** (licensing agreement + fee, case-by-case free for academic) | NO | High priority — see §3 |
| **AI-READI (NIH Bridge2AI)** | [FAIRhub — v3](https://doi.org/10.60775/fairhub.3), [100-participant mini-set](https://doi.org/10.60775/fairhub.4) | 2,280 (v3); target 4,000; mini-set 100 | Not yet CGM-hour-computed — multimodal (CGM + ECG + retinal imaging + activity + labs) | T2D-focused, equity-oriented multi-site US cohort | Not confirmed (likely 5–15 min) | Vitals, ECG, ophthalmic imaging, physical activity, labs | **REG** (FAIRhub account, described as open-ish research-data platform — verify exact DUA terms before bulk pull) | NO | Very high priority — largest labeled multimodal cohort found; mini 180GB set is a good first pull |
| **Zenodo 5013173 / T1D Exchange non-diabetic reference (Shah et al. 2019)** | [Zenodo](https://zenodo.org/records/5013173) / [public.jaeb.org/dataset/559](https://public.jaeb.org/dataset/559) | 153–168 | Up to 10 days/participant, blinded Dexcom G6 | Healthy, non-diabetic, ages 6–80 | 5 min | Reference glucose ranges by age/gender | Zenodo record itself only hosts a supplemental DOCX (**OPEN**, CC0) — actual CGM traces are on Jaeb (**DUA**, attribution required) | NO (raw traces) | — |
| **T1D-UOM = Manchester CS Coordinated Diabetes Study** (confirmed same dataset — GitHub repo `sharpic/ManchesterCSCoordinatedDiabetesStudy` auto-archived to Zenodo 15169264 as `T1D-UOM`, Sci Data paper [10.1038/s41597-025-05695-1](https://www.nature.com/articles/s41597-025-05695-1)) | [Zenodo](https://zenodo.org/records/15169264) / [GitHub](https://github.com/sharpic/ManchesterCSCoordinatedDiabetesStudy) | 16–17 (paper says 17, repo folder count ~16) | 3 months/participant, real-world | T1D | Glucose to the second (device-native), insulin/nutrition hourly | Basal+bolus insulin, carbs/protein/fat/fibre, activity (steps/calories/MET), sleep — one of the richest label sets in this catalog | **OPEN** (Zenodo, CC-BY-4.0, no login) | **YES** | `data/raw/manchester_t1d_uom/ManchesterCSCoordinatedDiabetesStudy-V1.0.1.zip` (6.5MB, 127 files, verified valid zip) |
| **Synthetic CGM corpus (940,000h, HbA1c-stratified)** | Referenced in a 2025 PMC review (exact source not re-confirmed this pass) | Synthetic (not real subjects) | 940,000h | Synthetic, stratified by target HbA1c | Not confirmed | Synthetic — useful only as augmentation, not for phenotype labels | Likely OPEN — **needs source re-verification before use** | NO | Low priority (synthetic ≠ real distribution; useful only as pretraining augmentation, never for eval) |
| **Awesome-CGM catalog (meta-resource)** | [github.com/IrinaStatsLab/Awesome-CGM](https://github.com/IrinaStatsLab/Awesome-CGM) (aka irinagain/Awesome-CGM) | N/A — index | N/A | N/A | N/A | Indexes: Aleppo (2017, 225 T1D, 6mo Dexcom G4), Anderson (2016, closed-loop AP), Brown (2019, 168, DCLP3-related), Buckingham (2007, 47 pediatric), Chase (2005, 200, GlucoWatch), Lynch (2022, 90, bionic pancreas), Wadwa (2023, 102, young children), Broll (2021, 5, T2D), Åm (2018, porcine) | **OPEN** (GitHub wiki + R/Shiny GUI for standardized download/preprocessing of many of the above) | Reference only | Use this as the **primary automation tool** — its R package (`iglu`) + Shiny GUI can bulk-fetch/standardize many rows in this table automatically |
| **Glucose-ML (meta-collection)** | [arXiv 2507.14077](https://arxiv.org/abs/2507.14077) | 2,500+ (aggregated across 10 datasets) | 300,000+ subject-days, 38M glucose samples, 4 countries | T1D, T2D, prediabetes, no diabetes | Mixed | Aggregates + comparative analysis of 10 public datasets (large overlap with this table) | Meta-resource — **OPEN** paper, follow its dataset list to cross-check completeness of this catalog | Reference only | Cross-check source before final corpus assembly |
| **MetaboNet** | [arXiv 2601.11505](https://arxiv.org/abs/2601.11505) | 3,135 | 1,228 patient-years overlapping CGM+insulin | T1D | Mixed | Insulin pump dosing, carbs, activity where present | **License-blocked for commercial use** (restricts commercial use; confirmed Oct 28, 2026). Excluded (Tier 3). | NO | Excluded for commercial training |

---

## 2. Downloaded data summary (`data/raw/`, ~792MB total)

| Directory | Approx. size | Status |
|---|---|---|
| `shanghai_t1dm_t2dm/` | ~20MB | Complete, extracted (12 T1DM + 100 T2DM patient files) |
| `big_ideas_lab/` | 2.5MB | Complete — CGM + food log + demographics for all 16 participants (raw wearable PPG/EDA/accel skipped — 5GB, over cap; URL noted in §3) |
| `cgmacros/` | ~24MB | **Incomplete** — DataDictionary.pdf + DataDictionary_Bio.csv complete, main zip partial (~24MB/657MB, growing slowly). Root cause updated: the background pull wasn't just link-throttled — the host ran out of memory (multiple large concurrent downloads across parallel research passes exhausted RAM+swap: `free -h` showed <350MB free / swap ~100% full) and the OS killed at least one download process mid-transfer. **Before resuming, first free host memory** (check `free -h`; consider running only one large `wget` at a time rather than several concurrent multi-hundred-MB pulls), then `wget -c -r -N -np https://physionet.org/files/cgmacros/1.0.0/` |
| `colas_2019/` | ~1.4MB | Complete, extracted (208 case CSVs) |
| `hall_2018/` | ~6.2MB | Complete, S1 data (decompressed) |
| `azt1d/` | 741MB | Complete, verified valid zip (2,660 entries) |
| `uc_ht_t1dm/` | 7.3MB | Complete (20 subjects, glucose/HR/steps/carbs/IGAR) |
| `uci_diabetes/` | ~635KB | Complete (70-patient classic dataset + zip) |
| `manchester_t1d_uom/` | 6.5MB | Complete, verified valid zip (127 files) — same dataset as Zenodo "T1D-UOM" |
| `d1namo/` | not downloaded | Skipped — 10.18GB exceeds 2GB cap; URL noted in §3 |

Run `df -h /` before any further large pulls — ~108GB free on `/` at time of writing.

---

## 3. Gated/DUA datasets — how a human applies (do NOT attempt automated signup)

| Dataset | Apply at | Process |
|---|---|---|
| **T1DEXI** | https://doi.org/10.25934/PR00008428.1 | Register a free Vivli account → submit a Data Access Request describing research purpose → Vivli Data Access Committee + Helmsley Charitable Trust review (typically weeks) → sign DUA → download via Vivli's secure research environment or direct package. |
| **Tidepool Big Data Donation Project** | https://www.tidepool.org/bigdata | Fill out the interest form on the page → Tidepool contacts you to discuss use case (academic vs. commercial) → sign a licensing agreement (fees may apply; free case-by-case for academic/nonprofit) → receive dataset access. |
| **DiaTrend** | https://doi.org/10.7303/syn38187184 (Synapse) | Create a Synapse account → become a "Synapse Certified User" (short identity-verification quiz) → submit an Intended Data Use statement on the dataset page → agree to Conditions of Use → access granted, typically fast (automated after certification). |
| **ReplaceBG + Jaeb/T1D Exchange trial datasets (TIGHT, PEDAP, IOBP2, DCLP3/5, etc.)** | https://public.jaeb.org/datasets/diabetes and per-dataset pages (e.g. https://public.jaeb.org/dataset/546) | Some are directly downloadable ZIPs once you register a free Jaeb account and accept their Terms of Use (no committee review); others (especially newer trials) require an explicit Data Use Agreement submitted to JCHR. Check each study page individually — access tier varies per dataset even within Jaeb's own library. |
| **OhioT1DM (2018 + 2020)** | http://smarthealth.cs.ohio.edu/OhioT1DM-dataset.html or email razvan.bunescu@charlotte.edu | Sign a Data Use Agreement (binding legal document between Ohio University/UNC Charlotte and your home institution) → email the DUA to Dr. Bunescu → receive an encrypted archive + decompression password, ~1 week turnaround. |
| **T1DiabetesGranada** | https://digibug.ugr.es/handle/10481/91561 (Zenodo-hosted) | Log into Zenodo → accept the dataset's Data Usage Agreement → submit a request with full name, email, and a written justification of intended use → approval granted by the data curators. |
| **AI-READI (Bridge2AI)** | https://fairhub.io (dataset DOIs: https://doi.org/10.60775/fairhub.3 full, https://doi.org/10.60775/fairhub.4 mini) | Create a FAIRhub account → agree to the dataset's usage terms (framework is designed to be broadly open for research reuse, but confirm exact DUA text on the dataset page before bulk download) → download via FAIRhub's client or direct links. Start with the 100-participant/180GB mini-set to validate pipelines before pulling the full 3.8TB v3 release. |
| **Big Ideas Lab full wearable-signal archive (PPG/EDA/accel/HR/temp, 5GB)** | https://physionet.org/content/big-ideas-glycemic-wearable/get-zip/1.1.2/ | No credentialing needed (open-access PhysioNet project) — just exceeds this session's 2GB single-file budget. A human can `wget` this directly at any time with no login. |
| **D1NAMO full multimodal archive (10.18GB)** | https://zenodo.org/record/1421616/files/D1NAMO.tgz | No credentialing needed (open Zenodo record) — just exceeds this session's 2GB budget. Download directly with `wget`/`curl` whenever more disk/bandwidth budget is available. |

---

## 4. Pretraining-corpus math: can CGM-FM exceed 109,066h / 477 participants?

Using only the datasets already **fully open and downloaded or downloadable without a DUA** in the table above
(Shanghai, Big Ideas Lab, CGMacros, Colas, Hall, AZT1D, UC_HT_T1DM, T1D-UOM/Manchester, D1NAMO-full-if-pulled),
participant count alone already reaches roughly **12+16+45+208+57+25+20+17+29 ≈ 429** — close to GlucoFM's 477
but not yet past it on hours, since GlucoFM's corpus is dominated by its private 75,330h Wear-CGM set.

**The single highest-leverage move is T1DiabetesGranada** (736 patients, 257,780 patient-days ≈ multiple
millions of raw CGM hours) — acquiring this one DUA-gated dataset alone would roughly **10x** GlucoFM's total
pretraining hours and participant count in one shot. Combined with T1DEXI (~497 participants), Tidepool
(1,100+ donated datasets), DiaTrend (54, dense multi-modal), and the Jaeb public trial library (hundreds to
low-thousands more, several already open-ish), CGM-FM can plausibly reach **1,000–2,500+ participants and
500,000+ hours** — several multiples of GlucoFM's corpus — without ever needing Google's private Wear-CGM data.

---

## 5. Recommended split: pretraining vs. held-out downstream eval

To claim a fair, comparable win over GlucoFM, CGM-FM should **mirror GlucoFM's own eval cohorts as a held-out
set** (so results are directly comparable) and use everything else for pretraining:

**Hold out for the 7-task / postprandial-response downstream benchmark (do NOT pretrain on these):**
1. **CGMacros** — same cohort GlucoFM evaluates on; directly comparable PR-AUC numbers possible.
2. **ShanghaiT2DM** (eval split) — same.
3. **Hall (2018) "Glucotype"** — same; also the only dataset in this catalog with a native glucotype label.
4. **"Stanford" cohort** — GlucoFM's 4th eval cohort traces to the Snyder-lab CGM line (same lineage as Hall);
   exact dataset identity still unconfirmed (see Gaps in `glucofm_notes.md`) — **follow-up needed** to locate
   and acquire an equivalent Stanford non-diabetic cohort (candidates: the ~7,000-participant CGMap cohort,
   https://www.cell.com/cell-metabolism/fulltext/S1550-4131(23)00129-8, code at
   https://github.com/ayya-keshet/CGMap) as either a direct match or a superset substitute.
5. Add T1DiabetesGranada or DiaTrend as an **additional, GlucoFM-doesn't-have** eval cohort once acquired —
   strengthens the "beats GlucoFM on more/harder cohorts" claim.

**CGMap follow-up (resolved this pass):** CGMap (Keshet et al. 2023, *Cell Metabolism*) is confirmed as
>7,000 non-diabetic individuals (ages 40–70), CGM data collected 2019–2022 via the Israeli Clalit health fund,
Snyder-lab/Weizmann collaboration — the strongest candidate for GlucoFM's unidentified "Stanford" eval cohort
(same non-diabetic-reference-range research line as Hall 2018). However, the [GitHub repo](https://github.com/ayya-keshet/CGMap)
only hosts **aggregated percentile/reference tables and an analysis tool**, not raw individual-level CGM traces —
the Cell Metabolism paper's data-availability page was inaccessible to automated fetch (403) this pass. Raw
CGMap data is almost certainly **gated** (Clalit patient data, Israeli health-privacy law) and would need a
direct data-access request to the Snyder lab / Clalit Research Institute — treat as a DUA-tier follow-up, not
an open download, until confirmed otherwise.

**Everything else → pretraining corpus:** Shanghai T1DM+T2DM (pretrain split), BIG IDEAs Lab, Colas 2019,
AZT1D, UC_HT_T1DM, D1NAMO, UCI (low value, tabular/SMBG only), plus every gated dataset once access is
granted (T1DEXI, Tidepool, DiaTrend, Jaeb library, AI-READI, T1DiabetesGranada if not reserved for eval).

---

## 5b. Note on Kaggle mirrors

Kaggle hosts several re-uploads of datasets already in this catalog under their own slugs (e.g. "D1NAMO ECG
Glucose Data", assorted "Shanghai T1DM/T2DM" and "OhioT1DM-style" re-packagings). These are **not independent
data** — same subjects/hours as the canonical Figshare/Zenodo/PhysioNet sources above — and Kaggle downloads
require a Kaggle account (registration-gated), so the canonical direct sources in §1/§3 are strictly better:
open, no login, and authoritative. Not worth separate rows; flagged here so they aren't mistakenly double-counted
as additional corpus volume.

## 6. Commercial / market context: AI-driven CGM & metabolic-health analytics players

Not data sources — included for competitive positioning only.

| Company | What they do | CGM relationship | Published research? |
|---|---|---|---|
| **January AI** | Consumer metabolic-health app; predicts postprandial glucose response from food photos/logs + wearable data, with or without a CGM | Software layer; also markets a no-CGM glucose-prediction mode ("Signature") | Yes — "Sugar Challenge" study (glucose-response prediction accuracy); co-founded by Stanford's Dr. Michael Snyder (also linked to the Hall/Snyder-lab CGM research lineage in §1) |
| **Levels Health** | Consumer metabolic-health app/dashboard on top of Dexcom/Abbott sensors; scoring + coaching | Software layer only (no hardware) | Some internal blog-style research/whitepapers; no major peer-reviewed output found this pass |
| **Nutrisense** | CGM-based nutrition coaching app + human dietitian support | Software + service layer on Dexcom/Abbott sensors | Limited; notable market event — **being acquired by Dexcom** per 2026 reporting, part of Dexcom's push into biosensing+AI+coaching convergence |
| **Signos** | AI-driven weight-management app using CGM data | Software layer on Abbott/Dexcom sensors | Some clinical-pilot style publications/pilots referenced in press; not deeply peer-reviewed |
| **Supersapiens** | Athlete-focused glucose monitoring/performance app (Abbott-backed) | Software layer, historically tied to Abbott Libre Sense sensor | Limited public research; status/scope should be re-verified (market signals suggest a narrower athlete-only niche vs. broader consumer competitors) |
| **Abbott Lingo** | Abbott's own OTC/consumer biosensor + app (non-diabetic metabolic wellness) | Hardware + software (Abbott's own CGM) | Abbott publishes some validation/clinical studies for Lingo's sensor accuracy; FDA-cleared June 2024 |
| **Dexcom Stelo** | Dexcom's own OTC CGM + software layer, targeted at prediabetes/non-insulin T2D/general wellness | Hardware + software (Dexcom's own CGM) | Dexcom publishes sensor validation studies; FDA-cleared March 2024; Stelo is also the acquisition vehicle context for the Nutrisense deal above |
| **Ultrahuman (M1 / Cyborg)** | Wearable + CGM metabolic-health platform, strong India/APAC presence | Hardware partnership + software ("Metabolic Score" algorithm) | Yes — multiple peer-reviewed/medRxiv publications (e.g. Scientific Reports 2024 Ultrahuman M1 observational study, N=105 non/pre-diabetic Indians; Ultra30 coaching-program studies) — more research-forward than most peers in this list |
| **Veri** | Consumer CGM/metabolic-health app | Software layer | Limited public peer-reviewed research found |
| **Zoe** | Broader personalized-nutrition platform (microbiome + blood fat + glucose, uses at-home test kits and CGM in study arms) | Partial CGM use (primarily in its research studies, e.g. PREDICT), broader than pure-CGM competitors | Yes — Zoe has a substantial peer-reviewed research program (PREDICT studies) predating most CGM-app competitors |

**Market read for CGM-FM:** all of these are consumer-facing software/coaching layers on top of Abbott's or
Dexcom's own hardware — none currently publish a CGM *foundation model* comparable to GlucoFM, CGMformer,
GluFormer, or CGM-JEPA. Dexcom's Stelo + Nutrisense-acquisition move, and Abbott's own Lingo research output,
signal that the CGM hardware incumbents are moving up the stack into AI/software territory themselves — a
relevant competitive/partnership consideration for CGM-FM's eventual product strategy.

---

## 7. Open follow-ups for next research pass
- **CGMap raw-data access** — confirmed CGMap (Cell Metabolism 2023, Keshet et al.) is the strongest candidate
  for GlucoFM's "Stanford" eval cohort (7,000+ non-diabetic, Snyder-lab/Weizmann, Clalit health-fund data) but
  its GitHub repo only ships aggregated reference tables, not raw per-subject traces — raw data is almost
  certainly gated behind a Clalit Research Institute data request. Needs a direct email/request to confirm
  terms; not yet attempted (falls under "do not attempt automated signup" for gated data).
- ~~Verify T1D-UOM and Manchester CS Coordinated Diabetes Study access~~ — **resolved this pass**: confirmed
  they are the *same* dataset (GitHub→Zenodo auto-archive), fully open, and downloaded (6.5MB, 127 files,
  `data/raw/manchester_t1d_uom/`).
- **CGMacros** — resolved Oct 21, 2026: the local zip is now the Figshare (CC BY 4.0) download and matches the earlier copy byte for byte. Do not download from the PhysioNet mirror (CC BY-NC-SA 4.0).
- **MetaboNet** — confirmed Oct 28, 2026: restricts commercial use and is excluded from commercial training (Tier 3).
- Re-confirm the "940,000 hours synthetic CGM" claim's original source before citing it anywhere formal.
