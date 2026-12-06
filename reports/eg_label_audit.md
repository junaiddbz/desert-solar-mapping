# Egypt & Algeria Test-Split Label Integrity, Regional Disaggregation & Spatial Cluster Audit

**Manifest Audited:** [data/processed/chips/manifest.json](../data/processed/chips/manifest.json) (`1,629` total chips; `256` test chips; SHA-256 `ee8a3c5df4b7f392f2166e231e45969e1fb997659a0913868896c89c405b4935`)  
**Curation & Audit Ledgers:** [data/splits/test_curation_ledger.json](../data/splits/test_curation_ledger.json), [data/splits/control_adjudication_v2.json](../data/splits/control_adjudication_v2.json), [data/splits/test_curated_2022.geojson](../data/splits/test_curated_2022.geojson), [experiments/logs/cpu_supplemental_audits.json](../experiments/logs/cpu_supplemental_audits.json), [experiments/logs/drive_audit_report.json](../experiments/logs/drive_audit_report.json)  
**Scope & Timing:** Documents the pre-freeze 4-step curation from `54` initial polygons in [data/splits/test.geojson](../data/splits/test.geojson) to `39` curated positive evaluation sites (`46` chips; `1,277.68 ha` GT PV) and `210` desert controls (`60` adjacent + `150` pure negatives), symmetric `install_da` / confidence screening AND `2022` Sentinel-2 RGB imagery screening across all `24 DZ` clusters ([dz_24_cluster_2022_audit.png](figures/dz_24_cluster_2022_audit.png)), `< 2.5 km` spatial clustering (`33` physical clusters), `EG_utility` (`4` sites) vs. `EG_small` (`5` sites) sub-stratum scoring, Morocco `val` (`n=259`) vs. `train`/`test` radiometric verification, and `209`/`208` control adjudication. Re-scoring `12` finalized Fixed-Final checkpoints directly against the pre-curation `54`-polygon masks without retraining ([drive_audit_report.json](../experiments/logs/drive_audit_report.json)) confirms a uniform `-5.43 pp` to `-17.80 pp` pooled IoU drop driven by non-PV wetland `test_10942` (`0.0000–0.0326` across U-Nets; `0.3671` on `dinov2_src_init_all`) and post-`2018-08` incomplete parcel `test_10922` (`0.0255–0.1718`).

---

## 1. Reproducible 4-Step Curation Rule & Control Adjudication Lock

Starting from `54` polygons in [data/splits/test.geojson](../data/splits/test.geojson), pre-freeze label curation documented in `test_curation_ledger.json` and `control_adjudication_v2.json` followed an explicit 4-step rule (`30` Algerian sites underwent install-date and duplicate screening symmetrically below):
1. **Step 1 — Spatial Deduplication (`-6` polygons):** Drop redundant co-located polygons sharing the canonical Siwa footprint (`test_30045`, `30046`, `30048`, `30049`, `30051`, `30063`), retaining canonical `test_30042` (`1,013.6 m²` anchor; `47` draft features).
2. **Step 2 — Non-PV Visual Land-Cover Exclusion (`-1` polygon):** Drop any polygon verified on `2022` imagery as non-PV land cover regardless of Kruitwagen confidence or date (`test_10942`, `conf=C` wetland stripes with `0` PV). Conversely, retain `conf=D` `test_64566` (`<2016-06`) and `conf=C` `DZ` polygons (`test_8109`) whose polygons visually align with mapped solar arrays.
3. **Step 3 — Commissioning Cutoff (`-1` polygon):** Drop polygons with explicit post-cutoff incomplete status (`install_da > 2018-08-31`: `test_10922`, `install_da=2018-10-13` Benban), while retaining dated `<=2018-07-30` arrays and undated `conf=B` arrays matching `2022` imagery (`46` curated features in [test_curated_2022.geojson](../data/splits/test_curated_2022.geojson)).
4. **Step 4 — Footprint Retention (`46` $\to$ `39` Pos Sites + `12` Adj Anchors):** Under `min_panel_pixel_fraction = 0.001` (`65` pixels/chip), `30` Algerian features (`37` chips) and `9` Egyptian features (`9` chips) enter as positive evaluation sites (`39` total), whereas `7` sub-hectare Egyptian anchors (`30042`, `55505`, `55523`, `55528`, `55529`, `55537`, `55587`; `0.05–0.27 ha` polygons) fall below positive pixel retention on center crops and contribute `54` surrounding `hard_negative_adjacent` background chips (`6` from Algeria across `5` anchors = `60` total `hard_negative_adjacent`).
5. **Adjudicated Control Denominators (`210` $\to$ `209` / `208` + `94` Barren Isolation):** Adjacent chip `test_30042_chip0001` captures expanded real PV next to the sub-threshold `30042` anchor (`10/10` 20-site `DINOv2-LoRA` seeds; up to `8,919` px) and is excluded in `primary_clean_209`. Suez compound `test_55537_chip0005` (`5/5` core `s=42` models) and `DZ` adjacent compound `test_8120_chip0003` (`116 px DINOv2-All`, `642 px Target-20`, `0 px Source-FT 20` in `flagged_control_audit.png`) are confined to `adjacent_hard_negatives_60` and excluded (`test_55537` in `strict_clean_208`), never mixed into `confirmed_barren_94`. Under Fixed-Final evaluation (`drive_audit_report.json`), `210 -> 209 -> 208` lowers FPR@5 for `DINOv2-LoRA (All, 3s)` from **`1.59% -> 1.12% -> 0.64%`** (**`0.00%`** across `confirmed_barren_94` and `pure_anthro_56`), `DINOv2-LoRA (20, 80ep, 10s)` **`2.81% -> 2.44% -> 2.02%`**, and `Target-Welford` (`0s`) **`1.90% -> 1.44% -> 1.44%`** (secondary `Test@MA`: `2.06% -> 1.59% -> 1.12%` for `DINOv2-LoRA All` and `23.97% -> 23.92% -> 23.72%` for `Target U-Net All`).
6. **Anchor-Clustered vs. Chip-Level Controls:** Grouping the `60` adjacent controls by spatial anchor (`7` Egyptian anchors of `7–8` chips each + `5` Algerian anchors of `1–2` chips = `12` clusters, giving `162` spatial locations total with `150` pure negatives) reveals design effects of `DEFF = 2.23–3.77` on `hard_negative_adjacent` U-Net models (`Source-FT 20` 10-seed adjacent `FPR@5` CI widens from `[5.8%, 22.2%]` chip-level Wilson to `[0.0%, 29.4%]` anchor-clustered bootstrap).

---

## 2. Symmetric Algeria (`30` Sites) & Egypt (`9` Sites) Ground-Truth & Date Audit

| Regional Sub-Stratum | Pos Sites (Clusters) | Chips | Total GT Area (ha) | GT Area Share (%) | Area Range / Median (`ha`, `10 m` px) | Confidence & Install-Date Audit ([test_curated_2022.geojson](../data/splits/test_curated_2022.geojson)) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Algeria (`DZ`) Utility Arrays** | `30` (`24`) | `37` | `1,236.34` | **96.76%** | `3.20–130.02 ha` (Med `22.09 ha`) | `21` `<2016-06`, `1` `2017-02-16`, `1` `2018-01-21`, `1` `2018-05-23`, `1` `2018-07-30` (`test_8109`, `conf=C`), `5` undated `conf=B` (`test_30168, 30172, 30176, 30275, 30443`); `1` `conf=D` (`test_64566`, `<2016-06`). Visually audited on `2022` imagery across all `24` clusters in [dz_24_cluster_2022_audit.png](figures/dz_24_cluster_2022_audit.png) (Section 4). |
| **Egypt (`EG`) Utility Arrays (`conf=A/C`)** | `4` (`4`) | `4` | `30.97` | **2.42%** | `4.35–10.99 ha` (Med `7.81 ha`) | `test_10916` (`9.91 ha`), `test_10931` (`10.99 ha`), `test_10951` (`5.72 ha`), `test_62848` (`4.35 ha`). Clean desert utility plants. |
| **Egypt (`EG`) Small Plots (`conf=B`)** | `5` (`5`) | `5` | `10.37` | **0.81%** | `0.82–3.41 ha` (Med `2.35 ha`; `82–341` px) | `test_55515` (`0.82`), `test_55519` (`1.36`), `test_55520` (`3.41`), `test_55539` (`2.43`), `test_55576` (`2.35`). Near urban/agric roofs ([fig4_qualitative_predictions.png](figures/fig4_qualitative_predictions.png), PDF `Fig. 5`, Row 3); isolated directly via `.npz` disaggregation below. |

---

## 3. Regional Disaggregation (`DZ`, `EG_utility`, `EG_small`) & Fixed-Final Cluster Comparison

*Derived directly from Drive `v2` per-site `.npz` archives in `experiments/logs/drive_audit_report.json` (`n=3` and `n=10` cohorts).*

| Model / Cohort | Protocol | `DZ` (`30`) IoU | `EG_utility` (`4`) IoU | `EG_small` (`5`) IoU | Clean `209` FPR@5 (`Bar94`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Source U-Net` (`Target-Welford`, 0s)** | 0-step | `0.6828` | `0.5365` | `0.0833` | `1.44%` (`1.06%`) |
| **`Source U-Net` (`Tgt-Welf + TENT`)** | 0-label TTA | **`0.7771`** | `0.5601` | `0.1824` | `11.00%` (`7.45%`) |
| **`Source U-Net` (`Src-Welf + TENT`)** | 0-label TTA | `0.7756` | **`0.7455`** | `0.1664` | `14.35%` (`9.57%`) |
| **`DINOv2-LoRA` (`All 113`, 3s)** | Fixed-Final | `0.6580` | `0.3054` | `0.0080` | **`1.12%`** (**`0.00%`**) |
| **`Target U-Net` (`All 113`, 3s)** | Fixed-Final | `0.6280` | `0.6815` | `0.0514` | `3.35%` (`1.06%`) |
| **`Source-FT U-Net` (`All 113`, 3s)** | Fixed-Final | `0.6901` | **`0.7920`** | **`0.2747`** | `1.91%` (`1.42%`) |
| **`DINOv2-LoRA Src->Tgt` (`All 113`, 3s)** | Fixed-Final | **`0.7183`** | `0.4635` | `0.1662` | `2.55%` (`1.42%`) |
| **`Source-FT U-Net` (`20`, 50 ep cos, 10s)** | Fixed-Final | `0.7000` | `0.6122` | `0.1772` | `1.72%` (`1.17%`) |
| **`DINOv2-LoRA` (`20`, 80 ep const, 10s)** | Fixed-Final | `0.6581` | `0.3698` | `0.0250` | `2.44%` (`0.74%`) |
| **`DINOv2-LoRA` (`20`, 50 ep const, 10s)** | Fixed-Final | `0.6110` | `0.3085` | `0.0086` | `3.78%` (`1.91%`) |
| **`Target U-Net` (`20`, 50 ep cos, 10s)** | Fixed-Final | `0.5738` | `0.3011` | `0.0448` | `21.48%` (`14.57%`) |

---

## 4. Visual `2022` Imagery Audit Across All `24 DZ` Clusters & Morocco Split Verification

- **Algerian `24`-Cluster `2022` RGB+GT Inspection ([dz_24_cluster_2022_audit.png](figures/dz_24_cluster_2022_audit.png)):** Visually inspected all `37` positive chips and `6` adjacent hard-negative chips across all `24` Algerian clusters. Core utility arrays (`test_26877–26883`, `30168`, `30172`, `30176`, `30443`, `64566`, `8109–8118`, `8121–8126`) match their pre-2018 ground-truth contours tightly on 2022 Sentinel-2 imagery with no massive unlabeled expansion akin to Egypt's `test_30042_chip0001`. Three specific edge anomalies are documented: (i) `test_8120` boundary chips (`chip0000–0002`) clip tiny edge slivers next to an adjacent compound on `test_8120_chip0003` (already isolated outside `confirmed_barren_94`), (ii) `test_30275` exhibits cleared/graded southwestern perimeter plots without clear dark solar rows, and (iii) `test_8119_chip0001` (`conf=C`) traces a `U`-shaped industrial contour.
- **Morocco `val` (`n=259`) Radiometric Audit (`drive_audit_report.json`):** Direct inspection across all `259` `val` vs. `267` `train` and `256` `test` `.npy` chips confirms `flat_20m_bands_detected = False` everywhere, establishing that the `target_welford_base = 0.0091` `MA-Val` score is **not** a preprocessing error. Rather, Morocco semi-arid reflectance (`global_channel_mean = [0.1087, 0.1529, 0.2231, 0.2647, 0.3309, 0.3051]`) is markedly darker than Gulf `train` (`[0.1800, 0.2552, 0.3466, 0.4155, 0.4858, 0.4276]`) and `EG/DZ` `test` (`[0.1704, 0.2634, 0.3822, 0.4675, 0.5851, 0.5231]`), shifting `MA` inputs `-1.5` to `-2.5` SDs under Gulf `target_welford` while explaining $\rho = -0.0714$.
