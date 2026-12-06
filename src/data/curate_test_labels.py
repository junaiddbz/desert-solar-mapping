"""Test-set label curation, cluster deduplication, contact-sheet rendering, and dual-annotator reconciliation.

Supports Option 1A remediation of 2018-cutoff labels (Siwa 7-fold overlap, Benban post-2018 expansion,
non-PV Suez wetlands, and visual review of all 52 adjacent hard negatives against 2022 imagery).

Usage:
  python src/data/curate_test_labels.py --prepare-annotation-pack
  python src/data/curate_test_labels.py --reconcile --annotator-a a.geojson --annotator-b b.geojson
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np


SIWA_DUPLICATE_IDS = ("30042", "30045", "30046", "30048", "30049", "30051", "30063")
SIWA_CANONICAL_ID = "30042"
DEFAULT_EXCLUDE_IDS = {"10942"}  # Suez conf=C wetlands polygon with 0 visible PV
EXPANSION_REVIEW_IDS = {"10922", "55537", *SIWA_DUPLICATE_IDS}


def _feature_centroid_latlon(feature: dict) -> Tuple[Optional[float], Optional[float]]:
    pts: List[List[float]] = []

    def _walk(coords):
        if isinstance(coords, (list, tuple)) and coords and isinstance(coords[0], (int, float)):
            pts.append([float(coords[0]), float(coords[1])])
        elif isinstance(coords, (list, tuple)):
            for sub in coords:
                _walk(sub)

    geom = feature.get("geometry") or {}
    if "coordinates" in geom:
        _walk(geom["coordinates"])
    if not pts:
        return None, None
    lon = sum(p[0] for p in pts) / len(pts)
    lat = sum(p[1] for p in pts) / len(pts)
    return lat, lon


def _robust_rgb(chip_chw: np.ndarray) -> np.ndarray:
    """Extract normalized [B4, B3, B2] RGB image in [0, 1] with 2-98% stretch."""
    rgb = np.stack([chip_chw[2], chip_chw[1], chip_chw[0]], axis=-1).astype(np.float32)
    out = np.zeros_like(rgb)
    for c in range(3):
        ch = rgb[..., c]
        valid = ch[np.isfinite(ch) & (ch > 1e-6)]
        if valid.size < 10:
            continue
        p2, p98 = np.percentile(valid, (2, 98))
        if p98 > p2:
            out[..., c] = np.clip((ch - p2) / (p98 - p2), 0.0, 1.0)
    return out


def _render_chip_grid(
    entries: List[dict],
    title: str,
    out_path: Path,
    cols: int = 8,
) -> Optional[Path]:
    """Render high-contrast RGB contact sheet with optional GT contour overlay."""
    if not entries:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(entries)
    rows = max(1, math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.35), dpi=160)
    axes_arr = np.atleast_2d(axes)

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes_arr[r, c]
        ax.axis("off")
        if idx >= n:
            continue
        ent = entries[idx]
        img = np.load(str(ent["img_path"]).replace("\\", "/"))
        mask = np.load(str(ent["mask_path"]).replace("\\", "/")).squeeze()
        ax.imshow(_robust_rgb(img))
        if np.any(mask > 0.5):
            ax.contour(mask > 0.5, levels=[0.5], colors=["#00ff66"], linewidths=0.9)
        cid = str(ent.get("chip_id", ""))
        short_id = cid.replace("test_", "").replace("_chip", ":")
        reg = ent.get("region", "?")
        status = ent.get("_note", "")
        label = f"{short_id} ({reg})" if not status else f"{short_id} [{status}]"
        ax.set_title(label, fontsize=6.5, pad=2)

    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.992)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.94, wspace=0.08, hspace=0.22)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def prepare_annotation_pack(
    test_geojson_path: Path = Path("data/splits/test.geojson"),
    manifest_path: Path = Path("data/processed/chips/manifest.json"),
    draft_geojson_out: Path = Path("data/splits/test_curated_2022_draft.geojson"),
    ledger_out: Path = Path("data/splits/test_curation_ledger.json"),
    sheets_dir: Path = Path("reports/test_curation_sheets"),
) -> dict:
    """Prepare deduplicated 2022 curation draft GeoJSON, audit ledger, and visual contact sheets."""
    geo = json.loads(test_geojson_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    test_entries = [c for c in manifest if c.get("split") == "test"]
    adj_neg = sorted(
        [
            dict(c)
            for c in test_entries
            if not bool(c.get("is_positive", True)) and not str(c.get("site_id", "")).startswith("neg_")
        ],
        key=lambda x: str(x["chip_id"]),
    )
    eg_pos = sorted(
        [dict(c) for c in test_entries if bool(c.get("is_positive", True)) and c.get("region") == "EG"],
        key=lambda x: str(x["chip_id"]),
    )

    drop_siwa = set(SIWA_DUPLICATE_IDS) - {SIWA_CANONICAL_ID}
    draft_features = []
    site_records = []

    for feat in geo.get("features", []):
        props = dict(feat.get("properties") or {})
        uid = str(props.get("unique_id") or props.get("site_id") or "")
        lat, lon = _feature_centroid_latlon(feat)
        country = str(props.get("country") or props.get("iso-3166-1") or "unknown")
        if uid in drop_siwa:
            action = "dedup_drop_siwa_repeat"
        elif uid in DEFAULT_EXCLUDE_IDS:
            action = "exclude_non_pv_wetlands"
        elif uid in EXPANSION_REVIEW_IDS:
            action = "reannotate_2022_expansion"
        else:
            action = "verify_2022_geometry"

        site_records.append({
            "unique_id": uid,
            "country": country,
            "install_da": props.get("install_da"),
            "confidence": props.get("confidence"),
            "centroid_lat": round(lat, 5) if lat is not None else None,
            "centroid_lon": round(lon, 5) if lon is not None else None,
            "curation_action": action,
            "annotator_a_status": "pending",
            "annotator_b_status": "pending",
        })
        if action not in ("dedup_drop_siwa_repeat", "exclude_non_pv_wetlands"):
            props["curation_action"] = action
            draft_features.append({"type": "Feature", "properties": props, "geometry": feat["geometry"]})

    for ent in adj_neg:
        if "55537" in str(ent.get("chip_id", "")):
            ent["_note"] = "flagged_suez"
    for ent in eg_pos:
        sid = str(ent.get("site_id", "")).replace("test_", "")
        if sid in drop_siwa:
            ent["_note"] = "siwa_dup"
        elif sid == SIWA_CANONICAL_ID:
            ent["_note"] = "siwa_canon"
        elif sid in DEFAULT_EXCLUDE_IDS:
            ent["_note"] = "wetlands_drop"
        elif sid == "10922":
            ent["_note"] = "benban_exp"

    draft_payload = {"type": "FeatureCollection", "features": draft_features}
    draft_geojson_out.parent.mkdir(parents=True, exist_ok=True)
    draft_geojson_out.write_text(json.dumps(draft_payload, indent=2), encoding="utf-8")

    adj_sheet = _render_chip_grid(
        adj_neg,
        f"All {len(adj_neg)} Adjacent Hard-Negative Test Chips (2022 Sentinel-2 RGB; Green = Legacy GT)",
        sheets_dir / "test_adj_hard_negatives_52.png",
        cols=8,
    )
    eg_sheet = _render_chip_grid(
        eg_pos,
        f"All {len(eg_pos)} Egyptian Positive Test Chips (Green = Legacy 2018 GT Contour)",
        sheets_dir / "test_eg_positive_18.png",
        cols=6,
    )

    adj_ledger = [
        {
            "chip_id": c["chip_id"],
            "site_id": c["site_id"],
            "region": c.get("region", "unknown"),
            "annotator_a_has_pv": None,
            "annotator_b_has_pv": None,
            "consensus_action": "exclude_from_negatives_if_pv_present" if "55537_chip0005" in str(c["chip_id"]) else "pending",
        }
        for c in adj_neg
    ]

    ledger_payload = {
        "source_geojson": str(test_geojson_path).replace("\\", "/"),
        "draft_curated_geojson": str(draft_geojson_out).replace("\\", "/"),
        "n_legacy_features": len(geo.get("features", [])),
        "n_draft_kept_features": len(draft_features),
        "dropped_siwa_duplicates": sorted(drop_siwa),
        "excluded_non_pv_ids": sorted(DEFAULT_EXCLUDE_IDS),
        "n_adjacent_hard_negatives": len(adj_ledger),
        "contact_sheets": {
            "adjacent_hard_negatives": str(adj_sheet).replace("\\", "/") if adj_sheet else None,
            "egypt_positive": str(eg_sheet).replace("\\", "/") if eg_sheet else None,
        },
        "site_records": site_records,
        "adjacent_hard_negative_reviews": adj_ledger,
    }
    ledger_out.write_text(json.dumps(ledger_payload, indent=2), encoding="utf-8")
    print(f"Prepared curation draft GeoJSON ({len(draft_features)} features) -> {draft_geojson_out}")
    print(f"Prepared curation audit ledger -> {ledger_out}")
    if adj_sheet:
        print(f"Rendered adjacent hard-negative sheet -> {adj_sheet}")
    if eg_sheet:
        print(f"Rendered Egypt positive sheet -> {eg_sheet}")
    return ledger_payload


def _bbox_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    a1 = max(0.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(0.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    union = a1 + a2 - inter
    return float(inter / union) if union > 0 else 0.0


def _feature_bounds(feat: dict) -> Optional[Tuple[float, float, float, float]]:
    pts: List[List[float]] = []

    def _walk(coords):
        if isinstance(coords, (list, tuple)) and coords and isinstance(coords[0], (int, float)):
            pts.append([float(coords[0]), float(coords[1])])
        elif isinstance(coords, (list, tuple)):
            for sub in coords:
                _walk(sub)

    geom = feat.get("geometry") or {}
    if "coordinates" in geom:
        _walk(geom["coordinates"])
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def reconcile_annotations(
    annotator_a_path: Path,
    annotator_b_path: Path,
    output_geojson: Path = Path("data/splits/test_curated_2022.geojson"),
    audit_json: Path = Path("reports/test_curation_audit.json"),
    iou_threshold: float = 0.75,
) -> dict:
    """Compute inter-annotator polygon IoU and produce consensus curated test GeoJSON."""
    ga = json.loads(annotator_a_path.read_text(encoding="utf-8"))
    gb = json.loads(annotator_b_path.read_text(encoding="utf-8"))

    by_id_a: Dict[str, List[dict]] = {}
    by_id_b: Dict[str, List[dict]] = {}
    for feat in ga.get("features", []):
        uid = str((feat.get("properties") or {}).get("unique_id") or (feat.get("properties") or {}).get("site_id") or "")
        by_id_a.setdefault(uid, []).append(feat)
    for feat in gb.get("features", []):
        uid = str((feat.get("properties") or {}).get("unique_id") or (feat.get("properties") or {}).get("site_id") or "")
        by_id_b.setdefault(uid, []).append(feat)

    has_shapely = False
    try:
        from shapely.geometry import shape
        from shapely.ops import unary_union

        has_shapely = True
    except ImportError:
        pass

    all_ids = sorted(set(by_id_a.keys()) | set(by_id_b.keys()))
    per_site_agreement: List[dict] = []
    consensus_features: List[dict] = []
    low_agreement_ids: List[str] = []

    for uid in all_ids:
        fa = by_id_a.get(uid, [])
        fb = by_id_b.get(uid, [])
        if has_shapely and fa and fb:
            ga_geom = unary_union([shape(f["geometry"]) for f in fa])
            gb_geom = unary_union([shape(f["geometry"]) for f in fb])
            inter = ga_geom.intersection(gb_geom).area
            union = ga_geom.union(gb_geom).area
            iou = float(inter / union) if union > 0 else 0.0
        elif fa and fb:
            ba = _feature_bounds(fa[0])
            bb = _feature_bounds(fb[0])
            iou = _bbox_iou(ba, bb) if (ba and bb) else 0.0
        else:
            iou = 0.0

        flagged = iou < iou_threshold
        if flagged:
            low_agreement_ids.append(uid)
        per_site_agreement.append({"unique_id": uid, "inter_annotator_iou": round(iou, 4), "needs_tiebreak": flagged})
        chosen = fa if fa else fb
        for feat in chosen:
            new_feat = json.loads(json.dumps(feat))
            new_feat.setdefault("properties", {})["inter_annotator_iou"] = round(iou, 4)
            consensus_features.append(new_feat)

    output_geojson.parent.mkdir(parents=True, exist_ok=True)
    output_geojson.write_text(
        json.dumps({"type": "FeatureCollection", "features": consensus_features}, indent=2),
        encoding="utf-8",
    )

    ious = [r["inter_annotator_iou"] for r in per_site_agreement]
    audit = {
        "annotator_a": str(annotator_a_path).replace("\\", "/"),
        "annotator_b": str(annotator_b_path).replace("\\", "/"),
        "geometry_backend": "shapely_polygon_iou" if has_shapely else "bbox_fallback_iou",
        "n_unique_sites": len(all_ids),
        "n_consensus_features": len(consensus_features),
        "mean_inter_annotator_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "median_inter_annotator_iou": round(float(np.median(ious)), 4) if ious else 0.0,
        "iou_threshold": float(iou_threshold),
        "low_agreement_site_ids": low_agreement_ids,
        "per_site": per_site_agreement,
        "output_geojson": str(output_geojson).replace("\\", "/"),
    }
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Reconciled {len(all_ids)} sites | Mean IoU={audit['mean_inter_annotator_iou']:.4f} | Output -> {output_geojson}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate held-out 2022 test polygons & contact sheets")
    parser.add_argument("--prepare-annotation-pack", action="store_true",
                        help="Generate draft deduplicated GeoJSON, audit ledger, and RGB contact sheets")
    parser.add_argument("--reconcile", action="store_true",
                        help="Reconcile dual-annotator GeoJSONs and report inter-annotator IoU")
    parser.add_argument("--test-geojson", type=str, default="data/splits/test.geojson")
    parser.add_argument("--manifest", type=str, default="data/processed/chips/manifest.json")
    parser.add_argument("--annotator-a", type=str, default="data/splits/test_curated_2022_draft.geojson")
    parser.add_argument("--annotator-b", type=str, default="data/splits/test_curated_2022_draft.geojson")
    parser.add_argument("--output-geojson", type=str, default="data/splits/test_curated_2022.geojson")
    parser.add_argument("--audit-json", type=str, default="reports/test_curation_audit.json")
    args = parser.parse_args()

    if args.prepare_annotation_pack:
        prepare_annotation_pack(
            test_geojson_path=Path(args.test_geojson),
            manifest_path=Path(args.manifest),
        )
        return
    if args.reconcile:
        reconcile_annotations(
            annotator_a_path=Path(args.annotator_a),
            annotator_b_path=Path(args.annotator_b),
            output_geojson=Path(args.output_geojson),
            audit_json=Path(args.audit_json),
        )
        return
    parser.print_help()


if __name__ == "__main__":
    main()
