"""
Unrelated sample selection module.

Provides utilities to remove close relatives and optionally downsize each
population while preferring samples that are as unrelated as possible.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.patches as mpatches

from .matrix import RelationshipMatrix
from .network import filter_samples
from .hybrid import KING_THRESHOLDS
from .colors import generate_population_colors

logger = logging.getLogger(__name__)


def filter_unrelated_samples(
    rm: RelationshipMatrix,
    max_related_degree: str = "2nd_degree",
    strategy: str = "greedy",
) -> Tuple[List[str], List[str], float]:
    """
    Remove close relatives based on KING degree threshold.

    Parameters
    ----------
    rm : RelationshipMatrix
        Input relationship matrix.
    max_related_degree : str, default "2nd_degree"
        Relationship degree cutoff to remove.
        Supported: "3rd_degree", "2nd_degree", "1st_degree", "MZ_twin".
        Example: "2nd_degree" removes pairs with kinship >= 0.0884.
    strategy : str, default "greedy"
        Strategy passed to network.filter_samples.

    Returns
    -------
    Tuple[List[str], List[str], float]
        - kept sample IDs
        - removed sample IDs
        - kinship threshold used
    """
    if max_related_degree not in KING_THRESHOLDS:
        raise ValueError(
            f"Unknown degree: {max_related_degree}. "
            f"Choose from: {list(KING_THRESHOLDS.keys())}"
        )

    threshold = KING_THRESHOLDS[max_related_degree][0]

    # filter_samples uses ">" threshold; shift down by 1 ULP to emulate ">="
    inclusive_threshold = float(np.nextafter(threshold, -np.inf))
    kept, removed = filter_samples(rm, threshold=inclusive_threshold, strategy=strategy)

    logger.info(
        f"Unrelated filtering by {max_related_degree} (kinship >= {threshold:.4f}): "
        f"kept {len(kept)}, removed {len(removed)}"
    )
    return kept, removed, threshold


def select_least_related_subset(
    rm: RelationshipMatrix,
    candidates: List[str],
    target_size: int,
) -> List[str]:
    """
    Select a subset that is maximally unrelated within candidates.

    Uses a greedy max-min style selection:
    1) start with the sample having the lowest mean kinship to others
    2) iteratively add the sample with smallest max kinship to selected set
    """
    if target_size <= 0:
        return []
    if target_size >= len(candidates):
        return list(candidates)
    if len(candidates) == 1:
        return list(candidates)

    matrix = rm.matrix
    sample_to_idx = {s: i for i, s in enumerate(rm.sample_ids)}
    cand_idx = [sample_to_idx[s] for s in candidates]
    sub = matrix[np.ix_(cand_idx, cand_idx)]

    n = len(candidates)
    row_sums = np.sum(sub, axis=1) - np.diag(sub)
    mean_kinship = row_sums / max(n - 1, 1)

    # First seed: globally least-related in this population
    first = min(range(n), key=lambda i: (float(mean_kinship[i]), candidates[i]))
    selected = [first]
    remaining = set(range(n)) - {first}

    while len(selected) < target_size and remaining:
        def score(i: int):
            rel = sub[i, selected]
            max_rel = float(np.max(rel))
            mean_rel = float(np.mean(rel))
            return (max_rel, mean_rel, candidates[i])

        pick = min(remaining, key=score)
        selected.append(pick)
        remaining.remove(pick)

    return [candidates[i] for i in selected]


def downsize_by_population(
    rm: RelationshipMatrix,
    samples: List[str],
    target_by_pop: Dict[str, int],
) -> Tuple[List[str], List[str]]:
    """
    Downsize populations with unrelatedness-aware greedy selection.

    Parameters
    ----------
    rm : RelationshipMatrix
        Input matrix.
    samples : List[str]
        Candidate samples to downsize from.
    target_by_pop : Dict[str, int]
        Desired sample count for each population.

    Returns
    -------
    Tuple[List[str], List[str]]
        - kept samples after downsize
        - samples removed by downsize
    """
    if not target_by_pop:
        return list(samples), []
    if not rm.has_population:
        raise ValueError("Population file is required for downsize.")

    pop_to_samples: Dict[str, List[str]] = {}
    for sample in samples:
        pop = rm.get_population(sample) or "Unknown"
        pop_to_samples.setdefault(pop, []).append(sample)

    kept_set = set(samples)
    removed = []

    for pop, target in target_by_pop.items():
        if target < 0:
            raise ValueError(f"Downsize target must be >=0 for population {pop}")

        pop_samples = pop_to_samples.get(pop, [])
        n = len(pop_samples)
        if n == 0:
            logger.warning(f"Population '{pop}' not found in candidate set; skipping downsize target {target}")
            continue
        if target >= n:
            logger.info(f"Population '{pop}': target {target} >= current {n}, keep all")
            continue

        selected = set(select_least_related_subset(rm, pop_samples, target))
        for s in pop_samples:
            if s not in selected and s in kept_set:
                kept_set.remove(s)
                removed.append(s)

        logger.info(f"Population '{pop}': downsized {n} -> {target}")

    kept = [s for s in samples if s in kept_set]
    return kept, removed


def random_downsize_by_population(
    rm: RelationshipMatrix,
    samples: List[str],
    target_by_pop: Dict[str, int],
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Randomly downsize populations based on target counts.

    Populations not listed in target_by_pop are kept unchanged.
    """
    if not target_by_pop:
        return list(samples), []
    if not rm.has_population:
        raise ValueError("Population file is required for downsize.")

    rng = np.random.default_rng(seed)
    pop_to_samples: Dict[str, List[str]] = {}
    for sample in samples:
        pop = rm.get_population(sample) or "Unknown"
        pop_to_samples.setdefault(pop, []).append(sample)

    kept_set = set(samples)
    removed = []

    for pop, target in target_by_pop.items():
        if target < 0:
            raise ValueError(f"Downsize target must be >=0 for population {pop}")

        pop_samples = pop_to_samples.get(pop, [])
        n = len(pop_samples)
        if n == 0:
            continue
        if target >= n:
            continue

        pick_idx = rng.choice(n, size=target, replace=False)
        selected = {pop_samples[i] for i in pick_idx}
        for s in pop_samples:
            if s not in selected and s in kept_set:
                kept_set.remove(s)
                removed.append(s)

    kept = [s for s in samples if s in kept_set]
    return kept, removed


def plot_sample_max_kinship_boxplot(
    rm: RelationshipMatrix,
    threshold: float,
    output: Union[str, Path],
    pop_colors: Optional[Dict[str, str]] = None,
    figsize: Tuple[float, float] = (8, 12),
    dpi: int = 300,
    jitter: float = 0.20,
) -> plt.Figure:
    """
    Plot per-sample maximum kinship as boxplot + jittered points.

    Each point is one sample, y is that sample's maximum kinship to any
    other sample (diagonal excluded). Points above threshold are rendered
    with higher transparency.
    """
    output = Path(output)

    matrix = rm.matrix.copy()
    np.fill_diagonal(matrix, -np.inf)
    max_kin = np.max(matrix, axis=1)
    sample_ids = rm.sample_ids

    if rm.has_population:
        populations = rm.populations or []
        if not populations:
            populations = sorted({rm.get_population(s) or "Unknown" for s in sample_ids})
        group_names = populations
        auto_colors = generate_population_colors(group_names, custom_colors=pop_colors)
    else:
        group_names = ["All"]
        auto_colors = {"All": "#4C78A8"}

    grouped_values: List[np.ndarray] = []
    for group in group_names:
        if rm.has_population:
            vals = [max_kin[i] for i, s in enumerate(sample_ids) if (rm.get_population(s) or "Unknown") == group]
        else:
            vals = [max_kin[i] for i in range(len(sample_ids))]
        grouped_values.append(np.array(vals, dtype=float))

    fig, ax = plt.subplots(figsize=figsize)

    bp = ax.boxplot(
        grouped_values,
        positions=np.arange(1, len(group_names) + 1),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.3),
        whiskerprops=dict(color="#888888", linewidth=1.0),
        capprops=dict(color="#888888", linewidth=1.0),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#f2f2f2")
        patch.set_edgecolor("#bbbbbb")
        patch.set_linewidth(1.0)

    rng = np.random.default_rng(42)
    for idx, group in enumerate(group_names, start=1):
        vals = grouped_values[idx - 1]
        if vals.size == 0:
            continue
        xs = idx + rng.uniform(-jitter, jitter, size=vals.size)
        color = auto_colors.get(group, "#777777")
        above = vals >= threshold
        below = ~above

        if np.any(below):
            ax.scatter(
                xs[below],
                vals[below],
                s=20,
                c=color,
                alpha=0.85,
                edgecolors="none",
                zorder=3,
            )
        if np.any(above):
            ax.scatter(
                xs[above],
                vals[above],
                s=20,
                c=color,
                alpha=0.25,
                edgecolors="none",
                zorder=3,
            )

    ax.axhline(threshold, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.9)
    ax.text(
        0.01,
        threshold,
        f" threshold={threshold:.4f}",
        transform=ax.get_yaxis_transform(),
        color="#d62728",
        fontsize=9,
        va="bottom",
    )

    ax.set_xticks(np.arange(1, len(group_names) + 1))
    ax.set_xticklabels(group_names, rotation=35, ha="right")
    ax.set_ylabel("Per-sample maximum kinship")
    ax.set_title("Sample Max Kinship Distribution")
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    plt.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"Saved max-kinship boxplot to: {output}")
    return fig


def plot_kinship_vs_ibs0_before_after(
    rm: RelationshipMatrix,
    pairwise_file: Union[str, Path],
    kept_samples: List[str],
    random_kept_samples: Optional[List[str]],
    threshold: float,
    output: Union[str, Path],
    pop_colors: Optional[Dict[str, str]] = None,
    id1_col: str = "ID1",
    id2_col: str = "ID2",
    ibs0_col: str = "IBS0",
    kinship_col: str = "Kinship",
    delimiter: Optional[str] = None,
    figsize: Tuple[float, float] = (20, 8),
    dpi: int = 600,
) -> plt.Figure:
    """
    Plot classic KING scatter: IBS0 (x) vs Kinship (y), before and after
    threshold filtering.

    Background relationship zones are shaded by KING thresholds:
    - 1st-degree: [0.177, 0.354] (darkest)
    - 2nd-degree: [0.0884, 0.177)
    - 3rd-degree: [0.0442, 0.0884)
    - Unrelated:  <0.0442 (lightest)
    """
    pairwise_file = Path(pairwise_file)
    output = Path(output)

    read_kwargs = {}
    if delimiter:
        read_kwargs["sep"] = delimiter
    else:
        read_kwargs["sep"] = r"\s+"
    df = pd.read_csv(pairwise_file, engine="python", **read_kwargs)

    required = [id1_col, id2_col, ibs0_col, kinship_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in pairwise file: {missing}")

    # Normalize IDs and keep one row per unordered pair.
    work = df[[id1_col, id2_col, ibs0_col, kinship_col]].copy()
    work[id1_col] = work[id1_col].astype(str)
    work[id2_col] = work[id2_col].astype(str)
    work["__a"] = np.minimum(work[id1_col], work[id2_col])
    work["__b"] = np.maximum(work[id1_col], work[id2_col])
    work = work[work["__a"] != work["__b"]]
    work = work.drop_duplicates(subset=["__a", "__b"], keep="first")
    work[ibs0_col] = pd.to_numeric(work[ibs0_col], errors="coerce")
    work[kinship_col] = pd.to_numeric(work[kinship_col], errors="coerce")
    work = work.dropna(subset=[ibs0_col, kinship_col]).copy()

    # Coverage check: how many unique unordered pairs are available for plotting.
    rm_ids = set(rm.sample_ids)
    work = work[(work["__a"].isin(rm_ids)) & (work["__b"].isin(rm_ids))].copy()
    n_samples = len(rm_ids)
    expected_pairs = (n_samples * (n_samples - 1)) // 2
    observed_pairs = len(work)
    logger.info(
        f"Kinship/IBS0 plotting pairs: observed {observed_pairs} / expected {expected_pairs}"
    )
    if observed_pairs < expected_pairs:
        logger.warning(
            "Pairwise file does not contain all sample pairs. "
            "Scatter will include all available pairs in the pairwise file, not missing pairs."
        )

    # Keep all valid pairs from the pairwise table for plotting.
    plot_pairs = work.copy()
    kept_set = set(kept_samples)
    plot_pairs["_kept_pair"] = (
        plot_pairs["__a"].isin(kept_set) & plot_pairs["__b"].isin(kept_set)
    )

    def _pair_color(row) -> str:
        if not rm.has_population:
            return "#4C78A8"
        p1 = rm.get_population(row["__a"]) or "Unknown"
        p2 = rm.get_population(row["__b"]) or "Unknown"
        palette = generate_population_colors(rm.populations or [], custom_colors=pop_colors)
        if p1 == p2:
            return palette.get(p1, "#808080")
        return "#b3b3b3"

    plot_pairs["_color"] = plot_pairs.apply(_pair_color, axis=1)

    before_pairs = plot_pairs
    after_pairs = plot_pairs[plot_pairs["_kept_pair"]].copy()
    random_set = set(random_kept_samples) if random_kept_samples is not None else set(kept_samples)
    plot_pairs["_random_pair"] = (
        plot_pairs["__a"].isin(random_set) & plot_pairs["__b"].isin(random_set)
    )
    random_pairs = plot_pairs[plot_pairs["_random_pair"]].copy()

    # Background zones: dark -> light for close to unrelated.
    zone_colors = {
        "MZ twins / duplicates (>0.354)": "#4f4f4f",
        "1st-degree [0.177, 0.354]": "#6f6f6f",
        "2nd-degree [0.0884, 0.177)": "#9a9a9a",
        "3rd-degree [0.0442, 0.0884)": "#bcbcbc",
        "Unrelated <0.0442": "#ffffff",
    }
    zone_alpha = 0.55

    # Shared axes from full data for direct before/after comparison.
    y_min = -0.05
    y_max = 0.55
    if len(plot_pairs) > 0:
        data_min = float(np.nanmin(plot_pairs[kinship_col]))
        data_max = float(np.nanmax(plot_pairs[kinship_col]))
        y_min = min(y_min, data_min * 1.02)
        y_max = max(y_max, data_max * 1.02)

    if len(plot_pairs) > 0:
        x_max = float(np.nanmax(plot_pairs[ibs0_col])) * 1.02
        x_min = float(np.nanmin(plot_pairs[ibs0_col]))
        x_pad = max((x_max - x_min) * 0.03, 0.0004)
        x_left = x_min - x_pad
        x_right = max(0.02, x_max)
    else:
        x_left, x_right = -0.01, 1.0

    fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True)
    panels = [
        (axes[0], before_pairs, "Before"),
        (axes[1], after_pairs, "After"),
        (axes[2], random_pairs, "Random Sample"),
    ]

    for ax, panel_df, panel_title in panels:
        ax.axhspan(0.354, y_max, facecolor=zone_colors["MZ twins / duplicates (>0.354)"], alpha=zone_alpha, zorder=0)
        ax.axhspan(0.177, 0.354, facecolor=zone_colors["1st-degree [0.177, 0.354]"], alpha=zone_alpha, zorder=0)
        ax.axhspan(0.0884, 0.177, facecolor=zone_colors["2nd-degree [0.0884, 0.177)"], alpha=zone_alpha, zorder=0)
        ax.axhspan(0.0442, 0.0884, facecolor=zone_colors["3rd-degree [0.0442, 0.0884)"], alpha=zone_alpha, zorder=0)
        # Unrelated region (<0.0442, including negative values) remains white.

        if len(panel_df) > 0:
            ax.scatter(
                panel_df[ibs0_col].to_numpy(),
                panel_df[kinship_col].to_numpy(),
                c=panel_df["_color"].to_list(),
                s=12,
                alpha=0.55,
                edgecolors="none",
                zorder=2,
            )

        ax.set_xlim(x_left, x_right)
        ax.set_ylim(y_min, y_max)
        ax.set_title(panel_title)
        # Keep plotting area at 3:2.
        ax.set_box_aspect(2 / 3)
        ax.grid(False)

    axes[0].set_xlabel("IBS0")
    axes[1].set_xlabel("IBS0")
    axes[2].set_xlabel("IBS0")
    axes[0].set_ylabel("Kinship Coefficient")
    legend_handles = [
        mpatches.Patch(
            facecolor=zone_colors["MZ twins / duplicates (>0.354)"],
            edgecolor="none",
            alpha=zone_alpha,
            label="MZ twins / duplicates (>0.354)",
        ),
        mpatches.Patch(
            facecolor=zone_colors["1st-degree [0.177, 0.354]"],
            edgecolor="none",
            alpha=zone_alpha,
            label="1st-degree [0.177, 0.354]",
        ),
        mpatches.Patch(
            facecolor=zone_colors["2nd-degree [0.0884, 0.177)"],
            edgecolor="none",
            alpha=zone_alpha,
            label="2nd-degree [0.0884, 0.177)",
        ),
        mpatches.Patch(
            facecolor=zone_colors["3rd-degree [0.0442, 0.0884)"],
            edgecolor="none",
            alpha=zone_alpha,
            label="3rd-degree [0.0442, 0.0884)",
        ),
        mpatches.Patch(
            facecolor=zone_colors["Unrelated <0.0442"],
            edgecolor="#bbbbbb",
            alpha=zone_alpha,
            label="Unrelated <0.0442 (incl. negative)",
        ),
    ]
    axes[2].legend(
        handles=legend_handles,
        title="Kinship Zones (dark -> light)",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
        fontsize=3.5,
        title_fontsize=4,
    )
    plt.tight_layout(rect=(0, 0, 0.88, 1))
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"Saved Kinship vs IBS0 scatter (before/after threshold filter) to: {output}")
    return fig
