# Mapping Desert Solar Farms with Sentinel-2: Radiometric Shift, False Alarms, and Foundation-Model Adaptation

[![Preprint DOI](https://img.shields.io/badge/EarthArXiv-10.31223%2FX5SC1Q-blue.svg)](https://doi.org/10.31223/X5SC1Q)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Preprint PDF](https://img.shields.io/badge/Manuscript-PDF%20(17%20pp)-b31b1b.svg)](reports/paper_draft/main.pdf)
[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24894723.svg)](https://doi.org/10.5281/zenodo.24894723)

**Author:** Junaid Ahmed (`junaiddbz01@gmail.com` | [ORCID](https://orcid.org/0009-0009-5813-2552))  
**Preprint:** [EarthArXiv (`doi:10.31223/X5SC1Q`)](https://doi.org/10.31223/X5SC1Q) | [PDF](reports/paper_draft/main.pdf) | [LaTeX source](reports/paper_draft/main.tex) | [Markdown summary](reports/paper_draft/manuscript.md) | [Certified tables](reports/paper_draft/tables_certified.md)

---

## Overview

Automated utility-scale solar photovoltaic (PV) mapping across hyper-arid deserts faces three compounding failure modes: **temperate-to-desert radiometric shift**, **high-albedo mineral false alarms**, and **confounding evaluation protocols** (validation geography, stopping rules, and operating-point calibration).

This repository provides the frozen, strictly country-isolated **1,629-chip Sentinel-2 L2A benchmark** (`10 m`, 6 HLS bands; manifest SHA-256 `ee8a3c5df4b7f392f2166e231e45969e1fb997659a0913868896c89c405b4935`), an exploratory **73-chip spatially disjoint 6-country external desert check**, all **66 audited experiment JSON logs**, cryptographic figure provenance, and full verification/retraining code.

---

## Key Findings at a Glance

1. **Multi-Seed Radiometric Shift & Unsupervised TTA Precision Cost (`H1` Supported):**
   Across three temperate `ResNet-50` `Source U-Net 6B` seeds (`{7, 42, 2024}`), zero-shot desert transfer drops **23 pp** (`0.746 -> 0.520` IoU). Zero-step target Welford alignment is seed-sensitive (`0.571 ± 0.088`, `p = 0.697`), whereas unsupervised `AdaBN` and `TENT` over 267 unlabeled MENA chips reliably recover **0.733 IoU** (`p_H = 0.045 / 0.030`) and **0.84 All-AP**—but inflate desert false alarms roughly **4×** at the default `0.50` cutoff (`9.84% / 9.05%` FPR@5, `5.9–7.0 ha/100 km²`; `13.65% / 12.38%` under Morocco-tuned thresholds).
2. **Zero-Source Foundation-Model Trade-Offs & Operating-Point Calibration (`H2` Protocol-Dependent, `H3` Inconclusive, `H4` Rejected):**
   Without temperate PV weights, `DINOv2-LoRA` matches scratch `Target U-Net` on 113-site pixel IoU (`0.614` vs. `0.623–0.631`, `p = 0.794`), while cutting **20-site desert false alarms 4.8–7.7×** across 10 seeds (`2.81%–4.52%` vs. `21.52%`, Wilcoxon `p_H = 0.0215`). Its large fixed-`0.50` IoU lead over static single-date `Prithvi-100M` (`+21 pp`, `p_H = 0.020`) narrows on positive-chip AP (`+5 pp`, `p_H = 1.000`) because **56.7%** of Prithvi-6B LoRA foreground probabilities fall below `0.50` (explaining part, though not all, of the deficit; `All-AP` still lags by `27–39 pp`, `0.737` vs. `0.343–0.468`).
3. **Evaluation Hygiene, Preliminary Gulf CV & External Consistency:**
   Radiometrically darker semi-arid Morocco validation shows no detectable rank correlation across 10-seed ensembles (`rho = -0.071`, `p = 0.906`) and inflates matched 210-control false alarms under checkpoint selection (e.g., `Frozen-BN` `23.65% vs. 3.02%`; `30`-ep `Source-FT` `11.43% vs. 5.87%`; `6/7` ten-seed ensembles). Preliminary 3-fold country-disjoint Gulf CV (on the `seed=42` source initialization) selects conservative `lr = 1e-4`, which **may mitigate** worst-case seed drift (`0.722` at 113 sites, `0.741` at 20 sites, `1.59%–1.75%` `Clean-209` FPR@5) and tracks above default `3e-4` on our exploratory 6-country external check (`0.325` vs. `0.260`, overlapping 14-complex CIs).

---

## Headline Benchmark Summary (Held-Out Egypt + Algeria, 256 Chips)

Primary protocol uses **Fixed-Final** epochs on `46` curated positive chips (`39` sites / `33` clusters `<2.5 km`) and `210` stratified zero-panel desert controls (`FPR@5`: `>=5` px floor; sample SD `ddof=1`). Full 15-table certified archive: [reports/paper_draft/tables_certified.md](reports/paper_draft/tables_certified.md).

| Model & Protocol | Target Budget | Fixed-Final Pos-IoU ± SD | SiteMn | Pos-AP | All-AP | FPR@5 (`210`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Spectral Threshold (`raw`, epoch-free) | 0 sites | `0.0010` | 0.001 | — | — | 21.43% |
| Pixel Random Forest (`raw`, epoch-free) | 267 ch. | `0.2365` | 0.308 | — | 0.089 | 72.86% |
| **Source U-Net 6B** (`SrcW`, 3 seeds) | 0 sites | `0.5201 ± 0.0085` | 0.399 | 0.725 | 0.667 | 2.22% |
| **Source U-Net 6B** (`TgtW`, 0 steps, 3s) | 0 sites | `0.5713 ± 0.0884` | 0.438 | 0.811 | 0.743 | 2.54% |
| **Source U-Net 6B** (`TgtW+AdaBN`, 3s) | 267 unl. | `0.7327 ± 0.0322` | **0.617** | 0.892 | 0.842 | 9.84% |
| **Source U-Net 6B** (`TgtW+TENT`, 3s) | 267 unl. | `0.7329 ± 0.0343` | 0.612 | 0.888 | 0.841 | 9.05% |
| **Source-FT 6B** (CV `1e-4`, src-paired, 3s) | 20 sites | **`0.7409 ± 0.0199`** | 0.564 | **0.911** | **0.883** | 1.75% |
| **Source-FT 6B** (CV `1e-4`, src-paired, 3s) | All (113) | `0.7216 ± 0.0433` | 0.579 | 0.886 | 0.862 | 1.59% |
| **Source-FT 6B** (`3e-4`, src-paired, 3s) | All (113) | `0.6822 ± 0.0673` | 0.525 | 0.858 | 0.838 | 2.22% |
| **DINOv2-LoRA `Src->Tgt`** (`s=42` init, 3s) | All (113) | `0.7045 ± 0.0186` | 0.575 | 0.848 | 0.819 | 3.02% |
| **Target U-Net 6B** (FP32 ckpt / archive, 3s) | All (113) | `0.6314` / `0.6228` | 0.464 / 0.475 | 0.779 / 0.803 | 0.724 / — | 2.38% / 3.33% |
| **DINOv2-LoRA** (FP32 primary, 3s) | All (113) | `0.6142 ± 0.0498` | 0.458 | 0.785 | 0.737 | **1.43%** |
| **DINOv2-ConvProbe** (FP32, 3s) | All (113) | `0.5878 ± 0.0571` | 0.404 | 0.812 | 0.775 | **0.63%** |
| **Prithvi-6B LoRA** (`Welford`, FP32, 3s) | All (113) | `0.4057 ± 0.1077` | 0.211 | 0.734 | 0.432 | 4.60% |
| **Prithvi-RGB LoRA** (`Welford`, FP32, 3s) | All (113) | `0.3980 ± 0.0678` | 0.198 | 0.685 | 0.468 | 8.10% |
| **Prithvi-6B ConvProbe** (`Welford`, FP32, 3s) | All (113) | `0.3550 ± 0.0566` | 0.198 | 0.704 | 0.343 | 6.19% |

---

## Reproducing Our Results

### Level 1 — Zero-GPU Verification, Tables, Figures & Unit Tests (<1 min)

Works immediately after cloning this repository—no GPU, PyTorch, or raw Sentinel-2 rasters required.

```bash
git clone https://github.com/junaiddbz/desert-solar-mapping.git
cd desert-solar-mapping
pip install -r requirements-verify.txt
python reproduce.py --table                               # Verify all log/provenance schemas & print benchmark summary
python reproduce.py --figures --curves-only               # Regenerate programmatic figures & verify all 8 PNG SHA-256 hashes
python src/data/prepare_external_test.py --verify-only    # Verify 73-chip 6-country external spatial disjointness (>=58.9 km)
python src/training/cpu_statistical_audits.py             # Recompute Spearman, TOST, FPR-ratio & 162-cluster control audits on CPU
python -m unittest discover -s tests -v                   # Run full unit, schema, provenance, link & hygiene test suite
```

### Level 2 — Compiling the IEEE LaTeX Manuscript

Requires a TeX distribution (`pdflatex` + `bibtex` with `IEEEtran`). All 8 figures in [reports/paper_draft/figures/](reports/paper_draft/figures/) are already synchronized with [reports/figures/figures_provenance.json](reports/figures/figures_provenance.json).

```bash
cd reports/paper_draft
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### Level 3 — Full Dataset Export & GPU Retraining (GEE + CUDA / Colab)

Raw `float32` Sentinel-2 `.npy` chip rasters (~1.2 GB) and `.npz` prediction archives (~3.9 GB) are excluded from GitHub due to size. You can either unpack the archived chip & prediction bundles from **Zenodo** ([doi:10.5281/zenodo.24894723](https://doi.org/10.5281/zenodo.24894723), which matches the locked `manifest_sha256` `ee8a3c5d...` verbatim) or re-export fresh deterministically sorted chips directly from Google Earth Engine using our locked GeoJSON splits (which refreshes `dataset_lock.json` via `freeze_manifest.py`):

```bash
pip install -r requirements.txt                         # Or requirements-lock.txt for exact Colab CUDA pins

# 1. Export the 1,629-chip primary dataset & 73-chip external partition from Google Earth Engine
export GEE_PROJECT="<your-gee-cloud-project-id>"
python prepare_dataset.py --test-geojson data/splits/test_curated_2022.geojson --n-negatives 150 --max-source 484 --strict-20m-variance
python src/data/prepare_external_test.py --gee-project "$GEE_PROJECT" --workers 4 --strict-20m-variance
python reproduce.py --verify --data-only                  # Verify chips, masks, norm stats & dataset_lock.json

# 2. Fresh GPU retraining (omit --resume on a fresh clone so tracked reference logs are archived instead of skipped;
#    add --resume only if resuming an interrupted retrain)
python run_all_experiments.py --device cuda --include-all --include-revision-suite --include-bn-ft --save-probs
python src/training/gulf_loco_lr_cv.py --device cuda      # Must run before source-paired Source-FT
python src/training/run_multiseed_source_suite.py --device cuda

# 3. Unified FP32 Sahara, 6-country external & Prithvi calibration audits
#    (for the complete end-to-end matrix including RGB U-Nets, DINOv2 Src->Tgt, low-LR 5e-5, and
#    checkpointed ViT runs, run Sections 2-6 of notebooks/colab_runner.ipynb)
python src/training/eval_saved_checkpoints.py --device cuda --save-probs
python src/training/eval_external_partition.py --device cuda --save-probs
python src/training/eval_external_norm_controls.py --device cuda
python src/training/audit_prithvi_calibration.py --eval-neg-exact --device cuda
python src/training/checkpointed_and_external_audits.py --repo-root .
```

See [notebooks/colab_download_data.ipynb](notebooks/colab_download_data.ipynb) (primary 1,629-chip + external 73-chip GEE exporter) and [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) (complete A100 training, mechanism-isolation, and audit orchestrator) for the exact resumable Colab workflows.

---

## Repository Structure

```text
├── configs/                    # 14 YAML experiment specifications (U-Net, DINOv2, Prithvi, RGB, No-SWIR, Full-FT)
├── data/
│   ├── external_test/          # Locked 73-chip 6-country external manifest, GeoJSON & disjointness audit
│   ├── processed/chips/        # Frozen 1,629-chip manifest.json & SHA-256 dataset_lock.json
│   ├── raw/                    # Source Kruitwagen et al. polygon GeoJSONs (needed for GEE export & clearance checks)
│   └── splits/                 # Country-isolated GeoJSON splits, curation ledger, control adjudication & Welford norm stats
├── docs/                       # Hypotheses, ADRs, data audit & AI use log
├── experiments/logs/           # 65 top-level (66 total) audited experiment & statistical JSON logs
├── notebooks/                  # Resumable Google Colab GEE downloader & GPU benchmark runner
├── reports/
│   ├── figures/                # 8 certified 300-DPI manuscript figures, figures_provenance.json & visual audit sheets
│   ├── paper_draft/            # Compiled IEEE PDF (main.pdf), main.tex, references.bib, manuscript.md & tables_certified.md
│   ├── eg_label_audit.md       # Symmetric DZ/EG label curation & 33-cluster spatial audit
│   ├── flagged_control_audit.md # 210-control false-alarm & 150/150 pure-negative visual screening audit
│   └── project_summary_one_pager.md
├── src/                        # Modular data, models, training/adaptation, statistics & visualization code
├── tests/                      # 86 unit, schema, provenance, link & repository hygiene tests
├── prepare_dataset.py          # GEE dataset export, boundary audit & SHA-256 manifest lock runner
├── reproduce.py                # Benchmark verification, table printer & 300-DPI figure generator
├── run_all_experiments.py      # Resumable training & evaluation orchestrator
├── requirements.txt            # Full environment dependencies (verification + GEE + PyTorch)
├── requirements-verify.txt     # Minimal CPU-only dependencies for Level 1 verification
├── CITATION.cff                # Citation metadata for GitHub
└── LICENSE                     # MIT License
```

---

## Citation

If you use this benchmark, code, or audited experiment logs, please cite:

```bibtex
@article{ahmed2026desertsolar,
  title   = {Mapping Desert Solar Farms with Sentinel-2: Radiometric Shift, False Alarms, and Foundation-Model Adaptation},
  author  = {Ahmed, Junaid},
  year    = {2026},
  journal = {EarthArXiv},
  doi     = {10.31223/X5SC1Q}
}
```

---

## License & Transparency

- **License:** Code, configurations, and audited benchmark logs are released under the [MIT License](LICENSE). Source PV polygons derive from Kruitwagen et al. (2021, CC-BY 4.0) and TransitionZero Solar Asset Mapper (TZ-SAM, CC-BY 4.0); Sentinel-2 L2A imagery is provided by ESA Copernicus.
- **AI Assistance Disclosure:** Coding scaffolding, verification scripts, and manuscript formatting assistance are documented in [docs/ai_use_log.md](docs/ai_use_log.md). All data exports, GPU training runs, visual audits, and analyses were independently executed and verified by the author.
