# Data Quality, Normalization & Geography Audit (`1,629`-Chip Benchmark)

## 1. Frozen Dataset Lock & Curation Ledger

- **Locked Manifest:** [data/processed/chips/manifest.json](../data/processed/chips/manifest.json)  
  `manifest_sha256 = ee8a3c5df4b7f392f2166e231e45969e1fb997659a0913868896c89c405b4935` ([dataset_lock.json](../data/processed/chips/dataset_lock.json))
- **Total Chips:** **`1,629`** across `4` country-isolated splits with `> 5 km` metric-CRS clearance (note: `total_sites = pos_sites + neg_sites - dual_role_overlap`):
  - `source`: **`847`** chips across `482` sites (`598` positive across `464` sites; `249` `hard_negative_adjacent` across `109` sites; `91` dual-role overlap) across `CL, AU, US, ZA, IN, DE, ES, FR, JP, IT`; split `80/20` by site inside `src/training/train.py` (`seed=42`) into **`687` source-train (`386` sites)** and **`160` source-val (`96` sites)**.
  - `train`: **`267`** chips across `120` unique sites (`173` positive across `113` positive sites [`JO: 121`, `AE: 31`, `SA: 8`, `KW: 5`, `QA: 4`, `BH: 3`, `OM: 1`] + `94` `hard_negative_adjacent` across `38` sites [`JO: 58`, `AE: 18`, `SA: 10`, `TN: 8`], with `31` dual-role overlap).
  - `val`: **`259`** chips across `44` Morocco (`MA`) sites (`168` positive across `42` sites + `91` `hard_negative_adjacent` across `39` sites, with `37` dual-role overlap). Note that `40/44` features (`90.9%`) carry `confidence='B'` labels led by large polygons (`val_52040`: `390.77 ha`; `val_22156`: `114.35 ha`), raising median `panel_pixel_fraction` to `0.08343` vs. `0.01802` on `test` (`4.63×`) and `0.01479` on `train` (`5.64×`).
  - `test`: **`256`** chips across `196` sites (**`46` positive chips across `39` positive sites** = `30 DZ` / `37` chips + `9 EG` / `9` chips; `5` dual-role overlap, collapsing to **`33` spatial clusters at `< 2.5 km`**; total `1,277.68 ha` GT PV = `1,236.34 ha` [`96.76%`] `DZ` + `30.97 ha` [`2.42%`] `EG_utility` + `10.37 ha` [`0.81%`] `EG_small`) + **`210` zero-panel desert controls** (`60` `hard_negative_adjacent` across `12` anchors + `150` pure negatives). Pooled `Test IoU` (`test_point_iou`) evaluates the `46` positive chips only; `test_all_pooled_iou` (`256` chips) is logged separately.
- **Test-Split Curation Rule, Control Adjudication Lock & `v1 -> v2` History ([test_curation_ledger.json](../data/splits/test_curation_ledger.json), [control_adjudication_v2.json](../data/splits/control_adjudication_v2.json) & [eg_label_audit.md](../reports/eg_label_audit.md)):**  
  This `1,629`-chip lock (`ee8a3c5d...`) replaced an earlier `777`-chip iteration (`1356ef29...`) that had `82` source-only chips and flattened `20 m` bands (where `Source U-Net` scored `0.0000` zero-shot and trailed `DINOv2-LoRA`). Pre-freeze `test` screening after exploratory contact sheets followed an explicit 4-step deterministic rule prior to locking `dataset_lock.json` (`46` features in `test_curated_2022.geojson`): (1) drop `6` redundant co-located Siwa polygons (`30045–30063`, retaining canonical `30042`); (2) drop polygons verified visually as non-PV (`test_10942` `conf=C` wetland) regardless of metadata confidence, while retaining `conf=D` `test_64566` (`<2016-06`) and verified `conf=C` `DZ` arrays; (3) drop post-cutoff incomplete polygons (`test_10922`, `install_da=2018-10-13`), retaining `<=2018-07-30` (`test_8109`) and undated `conf=B` arrays matching `2022` imagery; and (4) assign curated features with `panel_pixel_fraction >= 0.001` (`65` px/chip) to positive evaluation (`39` sites / `46` chips) and `12` sub-threshold anchors (`7 EG + 5 DZ`) to adjacent negative buffers (`60` chips). Symmetrically auditing all `30 DZ` polygon metadata confirms zero duplicates and zero post-`2018-08` dates, full `2022` visual screening of all `24 DZ` clusters (`37` pos + `6` adj chips) in [dz_24_cluster_2022_audit.png](../reports/figures/dz_24_cluster_2022_audit.png) and all `60` blinded adjacent controls in [adj60_2022_blinded_audit.png](../reports/figures/adj60_2022_blinded_audit.png) confirms tight `2022` alignment, and re-scoring `12` finalized checkpoints against the initial `54`-polygon masks ([drive_audit_report.json](../experiments/logs/drive_audit_report.json)) confirms uniform `-5.43` to `-17.80 pp` shifts driven by `test_10942` (`0.0000–0.0326` on U-Nets) and `test_10922` (`0.0255–0.1718`). While preserving `manifest.json` (`ee8a3c5d...`), `control_adjudication_v2.json` freezes clean control denominators (`n=209` excluding confirmed expanded PV `test_30042_chip0001`; `n=208` also excluding Suez compound `test_55537_chip0005`) and separates `test_55537_chip0005` plus `DZ` adjacent compound `test_8120_chip0003` from the `94` confirmed pure-barren controls.

---

## 2. Sentinel-2 Acquisition, `20 m` Resampling Parity & Welford Statistics

- **Imagery Source & `20 m` Bilinear Pre-Resampling:** Cloud-free `2022` Sentinel-2 Level-2A (`COPERNICUS/S2_SR_HARMONIZED`, scaled `[0, 1]`) across `6` HLS-aligned bands (`B2, B3, B4, B8A, B11, B12`) on a `10 m` grid (`256 × 256` pixels). Per-scene bilinear resampling of `20 m` bands (`B8A, B11, B12`) before annual median compositing preserves consistent within-chip variance across all splits (`test` median pixel stds: `B2=0.0215`, `B3=0.0274`, `B4=0.0394`, `B8A=0.0338`, `B11=0.0425`, `B12=0.0454`; `val`: `B8A=0.0395`, `B11=0.0460`, `B12=0.0437` in [dataset_lock.json](../data/processed/chips/dataset_lock.json)).
- **Dual Reporting for `10 m` Boundary Quantization:** Across all `46` positive test chips, `IoU@1px` (1-pixel boundary tolerance) sits systematically `~2.1–2.8 pp` above exact pixel `Test IoU` across adapted models (`0.5977` $\to$ `0.6228` for `DINOv2-LoRA All`; `0.7111` $\to$ `0.7363` for `10`-seed `Source-FT U-Net`).
- **Domain-Isolated Welford Channel Statistics (`[B2, B3, B4, B8A, B11, B12]`):**
  - **MENA Target ([data/splits/norm_stats.json](../data/splits/norm_stats.json), `267` `train` chips, SHA-256 `15a3218949e381f73da9e23af99d538859f13c79fde1be968e6aa21a8a96c836`):**  
    `mean = [0.1803, 0.2556, 0.3472, 0.4162, 0.4866, 0.4282]`  
    `std  = [0.0556, 0.0701, 0.0919, 0.0823, 0.1003, 0.1001]`
  - **Source Temperate ([data/splits/norm_stats_source.json](../data/splits/norm_stats_source.json), `687` `source`-train chips, SHA-256 `06c34a5ca46844d4e3bb6e070614b3b648fb03d4d2956116cbc7185b90c595f2`):**  
    `mean = [0.0600, 0.0866, 0.1023, 0.2578, 0.2453, 0.1753]`  
    `std  = [0.0348, 0.0413, 0.0606, 0.0732, 0.0823, 0.0774]`
  - Target desert reflectance spans `1.6×–3.4×` higher channel means (`Red B4 = +4.04 σ_src`, `Blue B2 = +3.46 σ_src`, `SWIR-2 B12 = +3.27 σ_src`), whereas all `259` `val`, `267` `train`, and `256` `test` v2 `.npy` chips verified via `drive_audit_report.json` confirm intact 20 m spatial variance (`flat_20m_bands_detected = False`). Across the `9` audited Egyptian positive chips (`compute_spectral_contrast_profiles()` in `src/visualization/plot_curves.py`, non-causal contrast observation), raw Blue (`B2`) panels sit `+22.6%` brighter than temperate soil vs. `-8.0%` darker than Egyptian sand, while domain-wide Welford alignment ([fig6_radiometric_shift_v2.png](../reports/figures/fig6_radiometric_shift_v2.png); `target_welford`) captures `0.5124 -> 0.6728` IoU without inverting within-chip polarity.

---

## 3. Stratified Zero-Panel Desert Controls (`n = 210` Test Chips)

Every control chip covers `6.5536 km²` (`256 × 256` at `10 m`; density factor `15.26 / 100 km²`):
- **Site-adjacent hard negatives (`hard_negative_adjacent`):** `60` chips (`54 EG`, `6 DZ`), separated distinctly from the `94` confirmed barren tiles in [control_adjudication_v2.json](../data/splits/control_adjudication_v2.json). `test_30042_chip0001` (`EG`, expanded Siwa solar array) is excluded in `primary_clean_209`; two uncertain adjacent anthropogenic tiles — Suez compound `test_55537_chip0005` (`EG`, also excluded in `strict_clean_208`) and `DZ` adjacent compound `test_8120_chip0003` (`116 px DINOv2-All`, `642 px Target-20`, `0 px Source-FT 20` in `flagged_control_audit.png`) — remain confined to `hard_negative_adjacent` (`60`) and never enter `confirmed_barren_94` (`94`) or `confirmed_pure_anthro_56` (`56`) ([flagged_control_audit.md](../reports/flagged_control_audit.md)).
- **Stratified pure negatives (`> 5 km` from any Kruitwagen polygon, `150` chips = `94` barren + `56` anthropogenic):**
  - `quartz_sand_dunes`: `32` (`16 EG`, `16 DZ`)
  - `rocky_hamada`: `32` (`16 EG`, `16 DZ`)
  - `salt_flats_sabkha`: `30` (`16 EG`, `14 DZ`)
  - `desert_agriculture`: `28` (`14 EG`, `14 DZ`)
  - `arid_settlements_roads`: `28` (`14 EG`, `14 DZ`)

---

## 4. Regional Geography & Spatial Clustering Findings

1. **Algeria vs. Egypt Divergence:** Algeria test (`30` utility desert sites, `37` chips $\to$ `24` physical clusters `< 2.5 km`) consists of utility-scale desert solar arrays (Fixed-Final: `DINOv2-LoRA All` `0.6580`, `Source-FT 20 cos` `0.7000`; `Test@MA`: `0.6167` / `0.7208`), whereas Egypt test (`9` positive sites, `9` chips, `9` independent clusters) pairs `4` utility desert farms (`4.35–10.99 ha`) with `5` small `conf=B` rooftop/agricultural arrays (`0.82–3.41 ha`) near the `10 m` Sentinel-2 resolution limit (`DINOv2-LoRA All` Fixed-Final: `0.3054` `EG_utility` / `0.0080` `EG_small`; `Source-FT All`: `0.7920` `EG_utility` / `0.2747` `EG_small`).
2. **Spatial Cluster Deduplication (`< 2.5 km`):** Merging centroids within `< 2.5 km` groups `test_26877/26878/26883`, `test_8110/8118/8120`, `test_8112/8117`, and `test_8113/8114`, mapping the `39` nominal positive test sites (`9 EG + 30 DZ`) into **`33` independent physical clusters** (`9 EG + 24 DZ`).

---

## 5. Locked Out-of-Region External Desert Partition (`n = 73` Chips)

- **Lock & Disjointness:** [data/external_test/external_lock.json](../data/external_test/external_lock.json) (`manifest_sha256 = e54094b2c5515056535e1c9af27f4af421a49bf838def1167647dc1f31b9f983`) and [disjointness_audit.json](../data/external_test/disjointness_audit.json) (`status = PASS`, `min_clearance_km_observed = 58.917`, `0` violations across `16` pre-2019 `TZ-SAM` desert complexes).
- **Composition (`73` chips: `38` pos across `15/16` complexes = `3,908.34 ha` PV + `35/36` controls):**
  - Positive regions: `ISR` (`11` chips / `3` sites), `PER` (`10` / `4`), `OMN` (`9` / `2`), `NAM` (`5` / `3`), `TUN` (`2` / `2`), `MRT` (`1` / `1`; `tzsam_45131` yielded `0` qualifying tiles).
  - Stratified controls (`35` chips): `sand_dunes` (`10`), `gravel_sabkha` (`9`), `bare_rock` (`9`), `urban_anthro` (`7`); `ext_neg_0016` (Atacama sabkha, `PER`) skipped for non-finite reflectance.
- **Visual Contact-Sheet Modality Finding ([external_test_rgb_sheet.png](../reports/figures/external_test_rgb_sheet.png)):** `tzsam_57011` (`OMN`, `8` chips, `1,269.14 ha` = `32.5%` of external pixel mass; `OMN` total `35.0%`) depicts bright-white enclosed solar-thermal glasshouses rather than dark-blue flat-plate PV arrays, whereas all `35` negative controls appear PV-free.
