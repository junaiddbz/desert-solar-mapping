# Flagged Desert Control & Pure-Negative Visual Audit

## Audit Protocol & Disclosure
- **Scope:** Inspects the **`210`** zero-panel test controls (`6.5536 km²` per `256 × 256` Sentinel-2 chip; `60` `hard_negative_adjacent` + `150` pure negatives, frozen in [control_adjudication_v2.json](../data/splits/control_adjudication_v2.json)) across: (a) headline `seed=42` checkpoints in [flagged_control_details.json](../experiments/logs/flagged_control_details.json) (`188/210` union across 5 models; top 16 in [flagged_controls_audit.png](figures/flagged_controls_audit.png)), (b) recurring controls across `10` seeds at `20` target sites in [auc_bootstrap_report.json](../experiments/logs/auc_bootstrap_report.json) and [recurring_20site_flagged_audit.png](figures/recurring_20site_flagged_audit.png), and (c) **all `150/150` `> 5 km` pure-negative desert tiles** rendered in [pure_neg_all_barren_58.png](figures/pure_neg_all_barren_58.png) (`n=94` barren titles in image; retained filename `_58`) and [pure_neg_all_anthro_32.png](figures/pure_neg_all_anthro_32.png) (`n=56` anthropogenic titles in image; retained filename `_32`).
- **Annotator Disclosure:** Visual screening was performed by a single annotator unblinded to model predictions against 2022 10 m Sentinel-2 L2A RGB composites.

---

## 1. Per-Model Flag Counts (`n = 210` Controls) and Dual-Control Sensitivity

### 1a. Primary Fixed-Final 11-Model Exclusion Tiers (Paper Table XI; [drive_audit_report.json](../experiments/logs/drive_audit_report.json))

| Model Ensemble ($N$, Fixed-Final) | All `210` | Clean `209` (Excl. `30042`) | Strict `208` (Excl. Both) | `60` Adj. Neg. | `150` Pure Neg. | `94` Pure Barren | `56` Pure Anthro |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DINOv2-LoRA` (`All`, 3s)** | `1.59%` | `1.12%` | `0.64%` | `5.56%` | **`0.00%`** | **`0.00%`** | **`0.00%`** |
| **`DINOv2-Probe` (`All`, 3s)** | **`0.63%`** | **`0.32%`** | **`0.32%`** | `1.11%` | `0.44%` | `0.35%` | `0.60%` |
| **`Source-FT U-Net` (`All`, 3s)** | `1.90%` | `1.91%` | `1.92%` | `1.11%` | `2.22%` | `1.42%` | `3.57%` |
| **`AdaBN-Init+Frozen-BN` (`All`, 3s)** | `1.11%` | `1.12%` | `1.12%` | **`0.00%`** | `1.56%` | `1.06%` | `2.38%` |
| **`DINOv2 Src->Tgt` (`All`, 3s)** | `3.02%` | `2.55%` | `2.56%` | `2.22%` | `3.33%` | `1.42%` | `6.55%` |
| **`Target U-Net` (`All`, 3s)** | `3.33%` | `3.35%` | `3.21%` | `5.00%` | `2.67%` | `1.06%` | `5.36%` |
| **`DINOv2-LoRA` (`20`, 50 ep const, 10s)** | `4.19%` | `3.78%` | `3.37%` | `9.17%` | `2.20%` | `1.91%` | `2.68%` |
| **`DINOv2-LoRA` (`20`, 80 ep const, 10s)** | `2.81%` | `2.44%` | `2.02%` | `7.00%` | `1.13%` | `0.74%` | `1.79%` |
| **`Source-FT U-Net` (`20`, 50 ep cos, 10s)** | `1.81%` | `1.72%` | `1.73%` | `1.67%` | `1.87%` | `1.17%` | `3.04%` |
| **`Target U-Net` (`20`, 50 ep cos, 10s)** | `21.52%` | `21.48%` | `21.35%` | `36.67%` | `15.47%` | `14.57%` | `16.96%` |
| **`Source U-Net` (`Target-Welford`, 0s)** | `1.90%` | `1.44%` | `1.44%` | `3.33%` | `1.33%` | `1.06%` | `1.79%` |

*(Excluding `30042` / `55537` with zero false positives for `Source-FT (All)` and `AdaBN-Init+Frozen-BN (All)` shrinks the denominator `630 -> 627 -> 624`, raising rates by `+0.01 pp`.)*

### 1a-Sec. Secondary `Test@MA`, `seed=42`, Zero-Step & TTA Control Breakdown

| Checkpoint / Cohort | Protocol | Total Flagged ($\ge 5$ px, `n=210`) | Excl. `30042_0001` (`n=209`) | Excl. `55537_0005` (`n=209`) | Excl. Both (`n=208`) | Pure Negs (`n=150`) | Pure Barren (`n=94`) | Pure Anthro (`n=56`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DINOv2-LoRA (All, s42; adapt)`** | `Test@MA (s42)` | `5/210` (**2.38%**) | `4/209` (`1.91%`) | `4/209` (`1.91%`) | `3/208` (`1.44%`) | **`1/150` (`0.67%`)** | **`0/94` (`0.00%`)** | `1/56` (`1.79%`) |
| **`DINOv2-LoRA (20, s42)`** | `Test@MA (s42)` | `9/210` (`4.29%`) | `8/209` (`3.83%`) | `8/209` (`3.83%`) | `7/208` (`3.37%`) | `4/150` (`2.67%`) | `3/94` (`3.19%`) | `1/56` (`1.79%`) |
| **`Source-FT U-Net (20, s42)`** | `Test@MA (s42)` | `27/210` (`12.86%`) | `27/209` (`12.92%`) | `26/209` (`12.44%`) | `26/208` (`12.50%`) | `20/150` (`13.33%`) | `16/94` (`17.02%`) | `4/56` (`7.14%`) |
| **`Target U-Net (All, s42)`** | `Test@MA (s42)` | `108/210` (`51.43%`) | `107/209` (`51.20%`) | `107/209` (`51.20%`) | `106/208` (`50.96%`) | `54/150` (`36.00%`) | `27/94` (`28.72%`) | `27/56` (`48.21%`) |
| **`Target U-Net (20, s42)`** | `Test@MA (s42)` | `167/210` (`79.52%`) | `166/209` (`79.43%`) | `166/209` (`79.43%`) | `165/208` (`79.33%`) | `111/150` (`74.00%`) | `67/94` (`71.28%`) | `44/56` (`78.57%`) |
| **`DINOv2-LoRA (All, 3-seed adapt)`** | `Test@MA (3s)` | `2.06%` | `1.59%` | `1.59%` | `1.12%` | `0.67%` | `0.35%` | `1.19%` |
| **`DINOv2-LoRA (All, 3-seed ctrl)`** | `Test@MA (3s)` | **`1.59%`** | **`1.12%`** | **`1.12%`** | **`0.64%`** | `0.22%` | **`0.00%`** | `0.60%` |
| **`DINOv2-LoRA (All, 3-seed ctrl)`** | `Fixed-Final (3s)` | **`1.59%`** | **`1.12%`** | `---` | `0.80%` | **`0.00%`** | **`0.00%`** | **`0.00%`** |
| **`DINOv2-LoRA (20, 50 ep const, 10s)`** | `Test@MA (10s)` | **`3.33%`** | **`2.87%`** | **`3.16%`** | **`2.69%`** | **`1.80%`** | **`1.60%`** | **`2.14%`** |
| **`DINOv2-LoRA (20, 30 ep, 10s)`** | `Test@MA (10s)` | `5.33%` (`61/210` union) | `4.88%` (ep30) | `5.17%` | `4.71%` (ep30) | `3.80%` | `3.62%` | `4.11%` |
| **`DINOv2-LoRA (20, 80 ep const, 10s)`** | `Test@MA (10s)` | `5.14%` | `4.69%` | `4.88%` | `4.42%` | `3.27%` | `3.19%` | `3.39%` |
| **`Source-FT U-Net (20, 50 ep cos, 10s)`** | `Test@MA (10s)` | `6.48%` (`79/210` union) | `6.22%` | `6.32%` | `6.06%` | `6.07%` | `5.43%` | `7.14%` |
| **`Target U-Net (20, 50 ep, 10s)`** | `Test@MA (10s)` | `39.48%` (`210/210` union) | `39.47%` | `39.38%` | `39.38%` | `33.53%` | `33.40%` | `33.75%` |
| **`Source U-Net (Source-Welford, 0s)`** | `0-step (s42)` | `2.38%` | `2.39%` | `2.39%` | `2.40%` | `2.00%` | `1.06%` | `3.57%` |
| **`Source U-Net (Target-Welford, 0s)`** | `0-step (s42)` | `1.90%` | `1.44%` | `1.91%` | `1.44%` | `1.33%` | `1.06%` | `1.79%` |
| **`Source U-Net (Tgt-Welford+AdaBN, 0-lab)`** | `0-lab TTA` | `12.38%` | `11.96%` | `12.44%` | `12.02%` | `8.67%` | `7.45%` | `10.71%` |
| **`Source U-Net (Tgt-Welford+TENT, 0-lab)`** | `0-lab TTA` | `11.43%` | `11.00%` | `11.48%` | `11.06%` | `8.67%` | `7.45%` | `10.71%` |

### 1b. Anchor-Clustered Adjacent `60` Control Sensitivity (`12` Anchors -> `162` Total Locations; `cpu_supplemental_audits.json`)

| Ensemble / Zero-Step Cohort | All `210` `162`-Cluster 95% CI | Adj-`60` `DEFF` (Rep Seed) | Adj-`60` Cluster Boot vs. Naive Wilson 95% CI |
| :--- | :---: | :---: | :---: |
| **`DINOv2-LoRA (All, 3s)`** | `[0.48%, 4.00%]` | `1.02` | `[0.64%, 10.84%]` (mean) vs. `[3.61%, 18.07%]` (`s=42` Wilson) |
| **`DINOv2-LoRA (20, 50 ep const, 10s)`** | `[0.99%, 6.00%]` | `1.26` | `[1.07%, 14.15%]` (mean) vs. `[3.61%, 18.07%]` (`s=42` Wilson) |
| **`Source-FT U-Net (20, 50 ep cos, 10s)`** | `[3.30%, 10.23%]` | `2.36` (`const`: **`3.77`**) | `[1.89%, 25.00%]` (`cos s=42`) / `[0.00%, 29.41%]` (`const`) vs. `[5.77%, 22.18%]` Wilson |
| **`Target U-Net (20, 50 ep cos, 10s)`** | `[32.59%, 46.12%]` | `2.23` | `[40.86%, 66.72%]` (mean) |
| **`Source U-Net (Target-Welford, 0s)`** | `[0.45%, 3.81%]` | `0.79` | `[0.00%, 7.35%]` vs. `[0.92%, 11.36%]` Wilson |

*(Note: Fixed-Final `210 -> 209 -> 208` and `barren_94` cluster-aware breakdowns from Drive `.npz` archives are archived in [drive_audit_report.json](../experiments/logs/drive_audit_report.json): at `113` sites fixed-final, `DINOv2-LoRA (All)` [`1.59% -> 1.12% -> 0.64%`, `Bar94 0.00%`] vs. `Target U-Net (All)` [`3.33% -> 3.35% -> 3.21%`] drops `clean_209` `FPR@5` by `-2.23 pp [-4.60, -0.31]` [`p_boot=0.0307`, `p_perm=0.0512`, `p_Holm=0.1227`], while at `20` sites `Source-FT (cos)` `1.72%` vs. `DINOv2-80` `2.44%` is `p_boot=0.431 / p_perm=0.491` and vs. `DINOv2-50` `3.78%` is `p_boot=0.020 / p_perm=0.027`.)*

---

## 2. Key Visual Findings in Flagged Desert Controls ([flagged_controls_audit.png](figures/flagged_controls_audit.png) & [recurring_20site_flagged_audit.png](figures/recurring_20site_flagged_audit.png))

1. **Expanded Siwa Solar Facility in Adjacent Buffer Tile (`test_30042_chip0001`):**  
   Visual inspection of Row 1 in `flagged_controls_audit.png` and Tile 1 in `recurring_20site_flagged_audit.png` confirms a **large rectilinear utility-scale solar array** in `test_30042_chip0001` (`EG`, `hard_negative_adjacent`). Curation removed overlapping `30045–30063` polygons, leaving the tiny canonical `30042` anchor (`0.10 ha`) below positive chip retention while assigning its surrounding buffer tiles (`test_30042_chip0000..0007`) to adjacent negatives. Consequently, `test_30042_chip0001` accounts for **`4,904 px`** under `DINOv2-LoRA (All, s42)`, **`4,554 px`** under `DINOv2-LoRA (20, s42)`, `2,663 px` (`Target-All`), `32,618 px` (`Target-20`), and triggers in **`10/10` DINOv2** (`mean 5,910.5 px`) and **`6/10` Source-FT** (`mean 1,888.8 px`) 20-site seeds.
2. **Suez & Algerian Adjacent Compounds (`test_55537_chip0005` & `test_8120_chip0003`):**  
   - **`test_55537_chip0005` (`EG`, `hard_negative_adjacent`):** Flagged coherently by **`5/5`** audited core checkpoints (`DINOv2-All`: `638 px`, `DINOv2-20`: `467 px`, `Target-All`: `250 px`, `Target-20`: `332 px`, `Source-FT-20`: `118 px`; plus `4/10` DINOv2 and `4/10` Source-FT 20-site seeds) over a rectilinear Suez compound. Excluding both `test_55537_chip0005` and `test_30042_chip0001` (`n = 208`) reduces `DINOv2-LoRA (All, s42)` FPR@5 from `2.38%` to **`1.44%`** (`1.59%` $\to$ **`0.64%`** across `3`-seed `dinov2_controls_ep30`) and leaves all cross-model rankings unchanged.
   - **`test_8120_chip0003` (`DZ`, `hard_negative_adjacent`):** Visual inspection of Row 4 in `flagged_controls_audit.png` shows a rectilinear compound/array adjacent to mapped `test_8120`, triggering **`116 px`** (`DINOv2-LoRA All, s42`), `42 px` (`DINOv2-20`), `22 px` (`Target-All`), and `642 px` (`Target-20`; `0 px` `Source-FT 20`). As locked in [control_adjudication_v2.json](../data/splits/control_adjudication_v2.json), both `test_55537_chip0005` and `test_8120_chip0003` are treated as uncertain adjacent anthropogenic controls confined strictly to `adjacent_hard_negatives_60` and are never mixed into the `94` confirmed pure barren controls (`confirmed_barren_94`). *(Whereas early training-log `final_epoch_metrics` omitted per-chip lists, `drive_audit_report.json` and `fp32_fixed_final_metrics.json` compute Fixed-Final `n=209`/`n=208`/`barren_94` directly: `DINOv2-LoRA All` drops `1.59% -> 1.12% -> 0.64%` with `0.00%` on pure barren and pure anthropic tiles, matching the `MA-Val` ranking above.)*
3. **Terrain & Background Hallucination Divergence (`DINOv2` vs. U-Nets):**  
   - Under `DINOv2-LoRA (All, s42)`, **zero (`0/94`) pure barren tiles** are flagged, and the only pure-negative flag (`1/150`) is **`neg_DZ_desert_agriculture_117_chip0000`** (`297 px` on a dark Algerian burn/plume streak, where `Target U-Net All` hallucinates **`13,328 px`** and `Source-FT 20` predicts `382 px`).
   - By contrast, `Source-FT (20, s42)` floods Algerian rocky outcrops such as **`neg_DZ_rocky_hamada_060`** (`23,539 px`), **`neg_DZ_rocky_hamada_056`** (`7,418 px`), and **`neg_DZ_rocky_hamada_062`** (`7,891 px`), while both `DINOv2-LoRA` `seed=42` models emit `0 px`.
   - `Target U-Net (20, s42)` floods pure sand dunes (`17,677 px` on `DZ_dune_016`) and sabkhas (`7,717 px` on `DZ_sab_080`; `9,419 px` on `DZ_sab_091`).

---

## 3. Complete `150/150` `> 5 km` Pure-Negative Visual Screening ([pure_neg_all_barren_58.png](figures/pure_neg_all_barren_58.png) & [pure_neg_all_anthro_32.png](figures/pure_neg_all_anthro_32.png))

- **Pure Barren Strata (`94/94` tiles: `32` Dunes, `32` Hamada, `30` Sabkha):** Zero utility PV arrays appear across clean barren strata. Rare `20`-site multi-seed pure-barren triggers concentrate on desert-margin anomalies with adjacent plots/structures (`EG_dune_010`: `D:5 / S:6 / T:8`; `EG_sab_074`: `D:0 / S:6 / T:10`; `EG_sab_078`: `D:4 / S:0 / T:7`) or high-contrast hazy terrain (`DZ_sab_092`: `D:6 / S:0 / T:6`).
- **Pure Anthropogenic Strata (`56/56` tiles: `28` Agriculture, `28` Settlements/Roads):** Zero utility solar plants appear; visual triggers trace strictly to center-pivot fields (`EG_agr_102`: `D:0 / S:5 / T:9`), dark oasis/burn streaks (`DZ_agr_117`: `D:2 / S:6 / T:9`), oasis plots (`DZ_agr_110`, `DZ_agr_112`), and arid settlements (`DZ_set_143`, `EG_set_127`).
