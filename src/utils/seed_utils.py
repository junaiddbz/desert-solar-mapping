"""
src/utils/seed_utils.py
=======================
Reproducibility utilities: global seed setting and label-sweep subset
generation for the desert solar farm mapping project.

Public API
----------
set_seed(seed)
build_nested_subsets(all_site_ids, counts, seed) -> dict
get_label_sweep_subsets(all_train_site_ids, sweep_counts, seeds) -> dict
"""

from __future__ import annotations

import os
import random
from typing import Dict, List, Union

import numpy as np

# ---------------------------------------------------------------------------
# Seed setting
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Set random seeds and deterministic backend flags for full reproducibility.

    Sets seeds for:
    - Python built-in ``random`` and ``PYTHONHASHSEED``
    - ``numpy.random``
    - PyTorch CPU and all CUDA devices (imported lazily; silently skipped if
      torch is not installed)
    - ``CUBLAS_WORKSPACE_CONFIG=:4096:8``
    - ``torch.backends.cudnn.deterministic = True``
    - ``torch.backends.cudnn.benchmark = False``
    - ``torch.use_deterministic_algorithms(True, warn_only=True)``

    Parameters
    ----------
    seed:
        Integer seed value.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
    except ImportError:
        pass  # torch not installed; skip silently


def seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker initialization function."""
    import torch  # type: ignore

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_dataloader_generator(seed: int):
    """Create a seeded torch.Generator for deterministic DataLoader shuffling."""
    import torch  # type: ignore

    g = torch.Generator()
    g.manual_seed(seed)
    return g


# ---------------------------------------------------------------------------
# Nested subsets
# ---------------------------------------------------------------------------


def build_nested_subsets(
    all_site_ids: List[str],
    counts: List[int],
    seed: int,
) -> Dict[int, List[str]]:
    """Build reproducible nested subsets of site IDs.

    For every ``count`` in ``counts`` the returned subset is a *strict
    superset* of all subsets for smaller counts — i.e. the sets are nested.

    Implementation: canonically sort ``all_site_ids``, shuffle once with
    ``seed`` via ``numpy.random.default_rng(seed).permutation``, then slice the
    first ``count`` elements.  Sorting both input and output slices guarantees
    strict nesting and determinism regardless of input list order.

    Parameters
    ----------
    all_site_ids:
        Full list of site IDs to draw from.
    counts:
        Desired subset sizes, e.g. ``[5, 10, 20, 50]``.  Every count must be
        0 <= count <= ``len(all_site_ids)``.
    seed:
        Integer seed for ``numpy.random.default_rng``.

    Returns
    -------
    dict
        ``{count: sorted_list_of_site_ids}`` with one entry per value in
        ``counts``.

    Raises
    ------
    ValueError
        If any requested count is negative or exceeds the number of available site IDs.
    """
    canonical_ids = sorted(all_site_ids)
    n = len(canonical_ids)

    rng = np.random.default_rng(seed)
    ids_array = np.array(canonical_ids)
    shuffled = ids_array[rng.permutation(n)]

    result: Dict[int, List[str]] = {}
    for c in sorted(counts):
        if c < 0 or c > n:
            raise ValueError(
                f"Requested subset size {c} is out of range [0, {n}] available sites."
            )
        result[c] = sorted(shuffled[:c].tolist())

    return result


# ---------------------------------------------------------------------------
# Label-sweep subsets
# ---------------------------------------------------------------------------


def get_label_sweep_subsets(
    all_train_site_ids: List[str],
    sweep_counts: List[Union[int, str]],
    seeds: List[int],
) -> Dict[int, Dict[Union[int, str], List[str]]]:
    """Generate nested site-ID subsets for every (seed, count) combination.

    Used to study how labelling budget (number of training sites) affects
    model performance.  For each ``seed`` in ``seeds`` a fresh shuffle is
    drawn and subsets of the requested sizes are built.

    Special count value ``"all"`` maps directly to ``all_train_site_ids``
    (the complete training set) and is validated to be strictly larger than
    every numeric count in ``sweep_counts``.

    Parameters
    ----------
    all_train_site_ids:
        Full list of training site IDs.
    sweep_counts:
        List of subset sizes, e.g. ``[5, 10, 20, "all"]``.  The string
        ``"all"`` is treated specially.
    seeds:
        List of integer seeds, one per independent run.

    Returns
    -------
    dict
        ``subsets[seed][count] = sorted_list_of_site_ids``

    Raises
    ------
    ValueError
        If the total number of training sites is not strictly greater than
        every numeric sweep count (when ``"all"`` is requested).
    """
    numeric_counts = [c for c in sweep_counts if c != "all"]
    has_all = "all" in sweep_counts
    n_all = len(all_train_site_ids)

    if has_all and numeric_counts:
        max_numeric = max(numeric_counts)
        if n_all <= max_numeric:
            raise ValueError(
                f"'all' count ({n_all}) must be strictly greater than the "
                f"maximum numeric sweep count ({max_numeric})."
            )

    result: Dict[int, Dict[Union[int, str], List[str]]] = {}

    for seed in seeds:
        result[seed] = {}

        # Build nested numeric subsets for this seed
        if numeric_counts:
            nested = build_nested_subsets(all_train_site_ids, numeric_counts, seed)
            for count, ids in nested.items():
                result[seed][count] = ids

        # "all" always maps to the full training set (sorted for determinism)
        if has_all:
            result[seed]["all"] = sorted(all_train_site_ids)

    return result


def filter_manifest_by_sites(manifest: list, allowed_site_ids: set) -> list:
    """Filter manifest entries matching full ``site_id`` or root numeric/suffix ID in ``allowed_site_ids``."""
    filtered = []
    for entry in manifest:
        sid = entry["site_id"]
        clean_sid = sid.split("_")[-1] if "_" in sid else sid
        if clean_sid in allowed_site_ids or sid in allowed_site_ids:
            filtered.append(entry)
    return filtered


def select_balanced_negative_chips(
    train_manifest: list,
    allowed_site_ids: set,
    n_neg_target: int = 0,
    seed: int = 42,
) -> list:
    """Return site-filtered train entries augmented up to ``n_neg_target`` desert negative chips."""
    filtered = filter_manifest_by_sites(train_manifest, allowed_site_ids)
    if n_neg_target <= 0:
        return filtered
    existing_neg = sum(1 for c in filtered if not bool(c.get("is_positive", True)))
    need = max(0, int(n_neg_target) - existing_neg)
    if need == 0:
        return filtered
    kept_ids = {c["chip_id"] for c in filtered}
    neg_pool = sorted(
        [
            c for c in train_manifest
            if (not bool(c.get("is_positive", True))) and (c["chip_id"] not in kept_ids)
        ],
        key=lambda c: c["chip_id"],
    )
    if not neg_pool:
        return filtered
    rng = np.random.default_rng(seed + 10007)
    chosen_idx = rng.choice(len(neg_pool), size=min(need, len(neg_pool)), replace=False)
    extras = [neg_pool[int(i)] for i in sorted(chosen_idx)]
    return filtered + extras
