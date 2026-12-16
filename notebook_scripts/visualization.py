from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as GridSpec
from matplotlib.ticker import MaxNLocator
import matplotlib as mpl
import os
from typing import Dict, List
from numpy.typing import ArrayLike
import re
import h5py
import pandas as pd


def plot_PCA_scree(X_train_scaled):
    # Fit PCA
    pca = PCA()
    pca.fit(X_train_scaled)
    # Explained variance ratio
    explained_variance = pca.explained_variance_ratio_[:50]

    # Scree plot
    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, len(explained_variance) + 1),
        explained_variance,
        marker='o'
    )
    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance Ratio")
    plt.title("Scree Plot")
    plt.xticks(range(1, len(explained_variance) + 1), rotation=90)
    plt.grid(True)
    plt.show()


def plot_PC_scatter_grid(X_train_pc, Y_train):
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))

    pcs = ["PC1", "PC2", "PC3"]
    color_map = {
        '0': "orange",
        '1': "blue",
    }

    colors = [color_map[str(y)] for y in Y_train]

    for i in range(3):
        for j in range(3):
            axes[i, j].scatter(
                X_train_pc[:, i],
                X_train_pc[:, j],
                alpha=0.6,
                c=colors,
            )
            axes[i, j].set_xlabel(pcs[j])
            axes[i, j].set_ylabel(pcs[i])
            axes[i, j].grid(True)

    plt.tight_layout()
    plt.show()


def plot_vertical_histogram(
        ax: plt.Axes,
        sample: ArrayLike,
        nbins: int = 10,
        color: str = None,
        alpha: float = 1.
) -> None:
    sample = np.asarray(sample, dtype=float).ravel()
    sample = sample[np.isfinite(sample)]

    if len(sample) == 0:
        return

    vert_hist = np.histogram(sample, bins=nbins, density=True)

    bin_width = vert_hist[1][1] - vert_hist[1][0]

    ax.barh(
        vert_hist[1][:-1],
        vert_hist[0],
        height=bin_width,
        color=color,
        alpha=alpha
    )


def colored_stem_plot(
        ax: plt.Axes,
        x: ArrayLike,
        y: ArrayLike,
        colors: ArrayLike = None,
        previous: List[List[ArrayLike]] = None
) -> None:
    if colors is None:
        colors = np.full(len(x), "Blue")

    for idx in range(len(x)):
        if previous is not None:
            for prev_data in previous:
                matching = np.flatnonzero(
                    np.array([
                        str(s).split("_")[0]
                        for s in prev_data[0]
                    ]) == str(x[idx]).split("_")[0]
                )

                if len(matching) > 0:
                    prev_idx = matching[0]

                    ax.plot(
                        [prev_data[0][prev_idx], prev_data[0][prev_idx]],
                        [0, prev_data[1][prev_idx]],
                        color=colors[idx],
                        marker="x"
                    )

        ax.plot(
            [x[idx], x[idx]],
            [0, y[idx]],
            color=colors[idx],
            marker="o"
        )


def plot_metrics_per_individual(
        metrics_dict: Dict,
        previous: List[Dict] = None,
        output_fig: str = './bout_info',
        plot_name: str = 'metrics_per_individual.pdf',
        xlabelticks_rot: float = 90,
        sort_by_success_freq: bool = True,
        nbins: int = 10
) -> None:
    n_individuals = len(metrics_dict['individuals'])

    if n_individuals == 0:
        print("No individuals found to plot.")
        return

    success_frequency = np.asarray(
        metrics_dict['individual_success_frequency'],
        dtype=float
    )

    if sort_by_success_freq:
        sort_ids = np.argsort(success_frequency)
    else:
        sort_ids = np.arange(n_individuals)[::-1]

    plot_ids = sort_ids[::-1]

    fig = plt.figure(figsize=(30, 20), dpi=100)

    # The third column contains the cumulative plots
    gs = GridSpec.GridSpec(
        3, 3,
        width_ratios=[8, 2, 10],
        height_ratios=[1, 1, 1]
    )

    cmap = mpl.colormaps['Blues']
    colors = cmap(
        np.linspace(0, 1, n_individuals)
    )[::-1]

    # ---------------------------------------------------------
    # 1. Number of reproduced fountains per individual
    # ---------------------------------------------------------
    fountains_per_ind = fig.add_subplot(gs[0, 0])

    colored_stem_plot(
        fountains_per_ind,
        np.asarray(metrics_dict['individuals'])[plot_ids],
        np.asarray(metrics_dict['individual_fountain_count'])[plot_ids],
        colors=colors
    )

    fountains_per_ind.set_title("Reproduced fountains per individual")
    fountains_per_ind.set_ylabel("# Reproduced fountains")
    fountains_per_ind.set_xticks([])
    fountains_per_ind.set_ylim(ymin=0)

    fountains_per_ind_distribution = fig.add_subplot(
        gs[0, 1],
        sharey=fountains_per_ind
    )

    plot_vertical_histogram(
        ax=fountains_per_ind_distribution,
        sample=metrics_dict['individual_fountain_count'],
        nbins=nbins
    )

    # ---------------------------------------------------------
    # 2. Number of bouts per individual
    # ---------------------------------------------------------
    bouts_per_ind = fig.add_subplot(gs[1, 0])

    colored_stem_plot(
        bouts_per_ind,
        np.asarray(metrics_dict['individuals'])[plot_ids],
        np.asarray(metrics_dict['individual_nbouts'])[plot_ids],
        colors=colors
    )

    bouts_per_ind.set_title("Bouts per individual")
    bouts_per_ind.set_ylabel("# bouts")
    bouts_per_ind.set_xticks([])
    bouts_per_ind.set_ylim(ymin=0)

    bouts_per_ind_distribution = fig.add_subplot(
        gs[1, 1],
        sharey=bouts_per_ind
    )

    plot_vertical_histogram(
        ax=bouts_per_ind_distribution,
        sample=metrics_dict['individual_nbouts'],
        nbins=nbins
    )

    # ---------------------------------------------------------
    # 3. Fountain success frequency per individual
    # ---------------------------------------------------------
    success_freq_per_ind = fig.add_subplot(gs[2, 0])

    colored_stem_plot(
        success_freq_per_ind,
        np.asarray(metrics_dict['individuals'])[plot_ids],
        success_frequency[plot_ids],
        colors=colors
    )

    success_freq_per_ind.set_title(
        "Fountain success frequency per individual"
    )
    success_freq_per_ind.set_ylabel("Success frequency")
    success_freq_per_ind.set_xticks(
        np.arange(n_individuals)
    )
    success_freq_per_ind.set_xticklabels(
        np.asarray(metrics_dict['individuals'])[plot_ids],
        rotation=xlabelticks_rot,
        ha="right"
    )
    success_freq_per_ind.set_ylim(ymin=0)
    success_freq_per_ind.axhline(0.5, linestyle="--")

    success_freq_per_ind_distribution = fig.add_subplot(
        gs[2, 1],
        sharey=success_freq_per_ind
    )

    plot_vertical_histogram(
        ax=success_freq_per_ind_distribution,
        sample=success_frequency,
        nbins=nbins
    )

    # ---------------------------------------------------------
    # 4. Cumulative number of fountains by bout order
    # ---------------------------------------------------------
    cum_fountains_bout = fig.add_subplot(gs[:2, 2])

    max_bouts = max(
        (
            len(metrics_dict['fountain_round'][i])
            for i in range(n_individuals)
        ),
        default=0
    )

    final_counts = {}

    for color_idx, ind_idx in enumerate(plot_ids):

        fountain_values = np.asarray(
            metrics_dict['fountain_round'][ind_idx],
            dtype=int
        )

        if len(fountain_values) == 0:
            continue

        cumulative = np.cumsum(fountain_values)
        bout_order = np.arange(1, len(cumulative) + 1)

        individual_name = metrics_dict['individuals'][ind_idx]

        cum_fountains_bout.plot(
            bout_order,
            cumulative,
            color=colors[color_idx],
            label=individual_name
        )

        final_count = int(cumulative[-1])
        final_counts.setdefault(final_count, []).append(
            (individual_name, colors[color_idx])
        )

    cum_fountains_bout.set_xlim(left=0, right=max_bouts * 1.15 if max_bouts else 1)
    cum_fountains_bout.set_ylim(bottom=0)
    cum_fountains_bout.set_title(
        "Cumulative number of K-means-labelled fountains by bout order"
    )
    cum_fountains_bout.set_xlabel("Evasion order within round")
    cum_fountains_bout.set_ylabel("Cumulative # of fountains")
    cum_fountains_bout.xaxis.set_major_locator(
        MaxNLocator(integer=True)
    )

    # ---------------------------------------------------------
    # 5. Cumulative number of fountains over time
    # ---------------------------------------------------------
    cum_fountains_time = fig.add_subplot(gs[2, 2])

    max_timestamp = 0

    for color_idx, ind_idx in enumerate(plot_ids):

        fountain_values = np.asarray(
            metrics_dict['fountain_round_time'][ind_idx],
            dtype=int
        )

        timestamps = np.asarray(
            metrics_dict['fountain_timestamps_round'][ind_idx],
            dtype=float
        )

        # Ensure timestamps and labels have matching lengths
        n = min(len(fountain_values), len(timestamps))

        if n == 0:
            continue

        fountain_values = fountain_values[:n]
        timestamps = timestamps[:n]

        # Sort events chronologically
        order = np.argsort(timestamps)

        timestamps = timestamps[order]
        fountain_values = fountain_values[order]

        cumulative = np.cumsum(fountain_values)

        max_timestamp = max(max_timestamp, np.max(timestamps))

        cum_fountains_time.plot(
            timestamps,
            cumulative,
            color=colors[color_idx],
            label=metrics_dict['individuals'][ind_idx]
        )

    cum_fountains_time.set_ylim(bottom=0)
    cum_fountains_time.set_title(
        "Cumulative number of K-means-labelled fountains over time"
    )
    cum_fountains_time.set_xlabel("Time (s)")
    cum_fountains_time.set_ylabel("Cumulative # of fountains")

    # Save and display
    fig.tight_layout()

    os.makedirs(output_fig, exist_ok=True)

    fig.savefig(
        os.path.join(output_fig, plot_name),
        bbox_inches='tight'
    )

    plt.show()


def plot_predator_metrics_grouped(
    X_train_orig,
    group_masks,
    group_names,
    straightness_train=None,
    window_before=30,
    fps=None,
    mean_colors=None,
    mean_linestyles=None,
    category_mean_groups=None,
):
    """
    Plot predator metrics grouped by arbitrary labels.

    Layout:
        Rows 1-n:
            Individual group plots, including trajectories and means.

        Additional category rows:
            Two mean curves:
                Non-fountain = solid
                Fountain = dashed

            Column 5:
                Two median speed-variance dots.

            Column 6:
                Two median straightness dots.

    No final all-groups comparison row.
    """

    import numpy as np
    import matplotlib.pyplot as plt

    speed = np.asarray(X_train_orig[:, 2, :], dtype=float)

    # Calculate predator acceleration
    dt = 1 / fps if fps is not None else 1

    acceleration = np.gradient(
        speed,
        dt,
        axis=1
    )

    # Variance of individual speed time series
    speed_variance = np.nanvar(
        speed,
        axis=1,
        ddof=1
    )

    t = np.arange(
        X_train_orig.shape[-1]
    ) - window_before

    signals = [
        "Predator attack angle",
        "Predator distance to CoM",
        "Predator speed",
        "Predator acceleration",
    ]

    n_groups = len(group_names)

    if category_mean_groups is None:
        category_mean_groups = []

    n_category_rows = len(category_mean_groups)

    n_rows = n_groups + n_category_rows

    fig, axes = plt.subplots(
        n_rows,
        6,
        figsize=(27, 4 * n_rows),
        sharex="col",
        squeeze=False,
    )

    # ------------------------------------------------
    # COLORS
    # ------------------------------------------------

    palette = [
        "#0072B2",
        "#E69F00",
        "#009E73",
        "#CC79A7",
        "#D55E00",
        "#56B4E9",
        "#F0E442",
        "#000000",
        "#7B3294",
        "#A6761D",
    ]

    colors = [
        palette[i % len(palette)]
        for i in range(n_groups)
    ]

    # ------------------------------------------------
    # ROWS 1-6: ORIGINAL INDIVIDUAL GROUP PLOTS
    # ------------------------------------------------

    for row, (group_name, mask) in enumerate(
        zip(group_names, group_masks)
    ):

        mask = np.asarray(mask, dtype=bool)

        for col in range(4):

            ax = axes[row, col]

            if col < 3:
                data = np.asarray(
                    X_train_orig[:, col, :],
                    dtype=float
                )
            else:
                data = acceleration

            if np.any(mask):

                # Individual trajectories
                ax.plot(
                    t,
                    data[mask].T,
                    color="C0",
                    alpha=0.15,
                    linewidth=1,
                )

                mean_signal = np.nanmean(
                    data[mask],
                    axis=0
                )

                mean_color = (
                    mean_colors[row]
                    if mean_colors is not None
                    else "black"
                )

                mean_linestyle = (
                    mean_linestyles[row]
                    if mean_linestyles is not None
                    else "-"
                )

                ax.plot(
                    t,
                    mean_signal,
                    color=mean_color,
                    linestyle=mean_linestyle,
                    linewidth=2,
                    label="Mean",
                )

            ax.axvline(
                0,
                color="grey",
                linestyle="--",
                alpha=0.7,
            )

            ax.set_title(signals[col])

            if col == 0:
                ax.set_ylabel(
                    f"{group_name}\n"
                    f"Metric value\n"
                    f"(n={mask.sum()})"
                )

            ax.set_xlabel(
                "Frames relative to evasion midpoint"
            )

            if row == 0:
                ax.legend()

        # --------------------------------------------
        # Column 5: Speed variance
        # --------------------------------------------

        ax = axes[row, 4]

        if np.any(mask):

            values = np.asarray(
                speed_variance[mask],
                dtype=float
            )

            values = values[np.isfinite(values)]

            if len(values):
                ax.boxplot(values)

        ax.set_title(
            "Variance of individual predator speeds"
        )
        ax.set_ylabel("Speed variance")
        ax.set_xticks([1])
        ax.set_xticklabels([group_name])

        # --------------------------------------------
        # Column 6: Straightness
        # --------------------------------------------

        ax = axes[row, 5]

        if straightness_train is not None:

            values = np.asarray(
                straightness_train,
                dtype=float
            )[mask]

            values = values[np.isfinite(values)]

            if len(values):
                ax.boxplot(values)

        ax.set_title("Straightness")
        ax.set_ylabel("Straightness")
        ax.set_xticks([1])
        ax.set_xticklabels([group_name])

    # =================================================
    # ROWS 7-9: CATEGORY-SPECIFIC MEAN COMPARISONS
    # =================================================

    for category_idx, category in enumerate(
        category_mean_groups
    ):

        row = n_groups + category_idx

        category_name = category["name"]
        category_color = category["color"]

        manual_groups = [
            (
                "Non-fountain",
                category["non_fountain_mask"],
                "-",
                "o",
            ),
            (
                "Fountain",
                category["fountain_mask"],
                "--",
                "s",
            ),
        ]

        # --------------------------------------------
        # Columns 1-4: Two mean curves
        # --------------------------------------------

        for col in range(4):

            ax = axes[row, col]

            if col < 3:
                data = np.asarray(
                    X_train_orig[:, col, :],
                    dtype=float
                )
            else:
                data = acceleration

            for manual_name, mask, linestyle, marker in manual_groups:

                mask = np.asarray(mask, dtype=bool)

                if np.any(mask):

                    mean_signal = np.nanmean(
                        data[mask],
                        axis=0
                    )

                    ax.plot(
                        t,
                        mean_signal,
                        color=category_color,
                        linestyle=linestyle,
                        linewidth=2.5,
                        label=manual_name,
                    )

            ax.axvline(
                0,
                color="grey",
                linestyle="--",
                alpha=0.7,
            )

            ax.set_title(
                f"{signals[col]} - {category_name} means"
            )

            ax.set_xlabel(
                "Frames relative to evasion midpoint"
            )

            if col == 0:
                ax.set_ylabel(
                    f"{category_name}\nMean metric value"
                )

            if col == 0:
                ax.legend()

        # --------------------------------------------
        # Column 5: Two median speed variance dots
        # --------------------------------------------

        ax = axes[row, 4]

        for x_pos, (
            manual_name,
            mask,
            linestyle,
            marker,
        ) in enumerate(manual_groups, start=1):

            mask = np.asarray(mask, dtype=bool)

            values = np.asarray(
                speed_variance[mask],
                dtype=float
            )

            values = values[np.isfinite(values)]

            if len(values):

                median_value = np.median(values)

                ax.scatter(
                    x_pos,
                    median_value,
                    color=category_color,
                    marker=marker,
                    s=110,
                    edgecolors="black",
                    linewidths=0.7,
                    label=manual_name,
                    zorder=3,
                )

        ax.set_title(
            f"{category_name} - Median speed variance"
        )
        ax.set_ylabel("Speed variance")
        ax.set_xticks([1, 2])
        ax.set_xticklabels([
            "Non-fountain",
            "Fountain",
        ])
        ax.grid(axis="y", alpha=0.3)

        if category_idx == 0:
            ax.legend()

        # --------------------------------------------
        # Column 6: Two median straightness dots
        # --------------------------------------------

        ax = axes[row, 5]

        if straightness_train is not None:

            straightness = np.asarray(
                straightness_train,
                dtype=float
            )

            for x_pos, (
                manual_name,
                mask,
                linestyle,
                marker,
            ) in enumerate(manual_groups, start=1):

                mask = np.asarray(mask, dtype=bool)

                values = straightness[mask]
                values = values[np.isfinite(values)]

                if len(values):

                    median_value = np.median(values)

                    ax.scatter(
                        x_pos,
                        median_value,
                        color=category_color,
                        marker=marker,
                        s=110,
                        edgecolors="black",
                        linewidths=0.7,
                        label=manual_name,
                        zorder=3,
                    )

        ax.set_title(
            f"{category_name} - Median straightness"
        )
        ax.set_ylabel("Straightness")
        ax.set_xticks([1, 2])
        ax.set_xticklabels([
            "Non-fountain",
            "Fountain",
        ])
        ax.grid(axis="y", alpha=0.3)

        if category_idx == 0:
            ax.legend()

    plt.tight_layout()
    plt.show()


# ============================================================
# 1. Wrapper
# ============================================================

# Automatic fountain definition from extract_metrics():
AUTOMATIC_QUALITY_THRESHOLD = 0.6


def plot_method_comparisons_wrapper(
    kmeans_labels_decided,
    ids_train,
    output_dir="../bout_info/scatter_comparisons",
    output_hdf5_file="../database/bout_info_with_glued_bouts-aut_fnt1.h5"
):
    with h5py.File(output_hdf5_file, "r") as f:
        experiments_with_sh = {
            str(exp)
            for exp in f.keys()
            if "SH" in f[exp]
        }

    def retain_sh_experiments(rates):
        return rates[
            rates["experiment_id"].isin(experiments_with_sh)
        ].copy()

    kmeans_bouts = make_kmeans_bout_table(
        kmeans_labels_decided,
        ids_train
    )

    hdf5_bouts = make_hdf5_bout_table(output_hdf5_file)
    automatic_sh_separate, automatic_sh_combined = make_sh_rates(
        hdf5_bouts, "automatic_success"
    )

    kmeans_rates = success_rates_per_round(
        kmeans_bouts, "kmeans_success"
    )

    automatic_rates = success_rates_per_round(
        hdf5_bouts, "automatic_success"
    )

    manual_rates = success_rates_per_round(
        hdf5_bouts, "manual_success"
    )

    kmeans_rates = retain_sh_experiments(kmeans_rates)
    automatic_rates = retain_sh_experiments(automatic_rates)
    manual_rates = retain_sh_experiments(manual_rates)

    kmeans_sh_separate, kmeans_sh_combined = make_sh_rates(
        kmeans_bouts, "kmeans_success"
    )

    manual_sh_separate, manual_sh_combined = make_sh_rates(
        hdf5_bouts, "manual_success"
    )

    scatter_results = {}

    scatter_results["kmeans"] = plot_method_comparisons(
        "Kmeans",
        kmeans_rates,
        kmeans_sh_separate,
        kmeans_sh_combined,
        output_dir
    )

    scatter_results["automatic"] = plot_method_comparisons(
        "Automatic",
        automatic_rates,
        automatic_sh_separate,
        automatic_sh_combined,
        output_dir
    )

    scatter_results["manual"] = plot_method_comparisons(
        "Manual",
        manual_rates,
        manual_sh_separate,
        manual_sh_combined,
        output_dir
    )

    return scatter_results


# ============================================================
# 2. Parse K-means IDs and calculate success per bout
# ============================================================

def parse_kmeans_id(identifier):
    """
    Example:
    '2431419351; P1R1; 0_1R1; 0'

    Returns:
        experiment_id, round_id, bout_id, evasion_index
    """
    parts = [p.strip() for p in str(identifier).split(";")]

    if len(parts) < 4:
        return None

    return (
        parts[0],
        parts[1],
        parts[2],
        parts[3],
    )


def make_kmeans_bout_table(kmeans_labels_decided, ids_train):
    """
    Aggregate evasion-level decided K-means labels to bout level.

    Assumption:
        label == 1 means fountain.
        A bout is successful if at least one evasion is labelled 1.
    """
    if len(kmeans_labels_decided) != len(ids_train):
        raise ValueError(
            "kmeans_labels_decided and ids_train must have equal lengths."
        )

    rows = []

    for identifier, label in zip(ids_train, kmeans_labels_decided):
        parsed = parse_kmeans_id(identifier)

        if parsed is None:
            continue

        experiment_id, round_id, bout_id, evasion_index = parsed

        rows.append({
            "experiment_id": experiment_id,
            "round_id": round_id,
            "bout_id": bout_id,
            "evasion_index": evasion_index,
            "kmeans_label": int(label),
        })

    evasion_df = pd.DataFrame(rows)

    if evasion_df.empty:
        raise ValueError("No valid K-means IDs were parsed.")

    # One row per bout. Multiple fountain-labelled evasions within
    # a bout still count as one successful bout.
    bout_df = (
        evasion_df.groupby(
            ["experiment_id", "round_id", "bout_id"],
            as_index=False
        )
        .agg(
            kmeans_success=("kmeans_label", "max"),
            n_evasions=("kmeans_label", "size"),
        )
    )

    return bout_df


# ============================================================
# 3. Calculate automatic and manual success per bout from HDF5
# ============================================================

def make_hdf5_bout_table(
    hdf5_path="../database/bout_info_with_glued_bouts-aut_fnt1.h5",
    manually_excluded_as_non_fountains=False,
):
    """
    One row per HDF5 bout.

    Automatic:
        At least one evasion satisfies the same criteria used in
        extract_metrics(): fnt_according_to_trends and quality >= 0.6.

    Manual:
        At least one evasion has manual_fountain_detected == 1.

    Excluded bouts are omitted by default, matching extract_metrics().
    When manually_excluded_as_non_fountains=True, they remain in the
    denominator but are assigned zero success for both methods.
    """
    rows = []

    with h5py.File(hdf5_path, "r") as f:
        for exp in f.keys():
            for round_id in f[exp].keys():

                # Only rounds relevant to this comparison.
                if round_id not in ("P1", "P2", "SH"):
                    continue

                for bout_id in f[exp][round_id].keys():
                    bout = f[exp][round_id][bout_id]

                    if (
                        "bout_characteristics" not in bout
                        or "evasion_qualities" not in bout
                        or "prey_characteristics" not in bout
                    ):
                        continue

                    characteristics = bout["bout_characteristics"]
                    qualities = bout["evasion_qualities"]
                    prey = bout["prey_characteristics"]

                    if "evasion_detected" not in characteristics:
                        continue

                    if characteristics["evasion_detected"][()] <= 0:
                        continue

                    excluded = (
                        int(characteristics["excluded"][()])
                        if "excluded" in characteristics else 0
                    )

                    if excluded and not manually_excluded_as_non_fountains:
                        continue

                    automatic_labels = np.asarray(
                        qualities["fnt_according_to_trends"][()]
                    ).astype(bool)

                    automatic_quality = np.asarray(
                        qualities["fnt_combined_quality"][()],
                        dtype=float,
                    )

                    manual_labels = np.asarray(
                        prey["manual_fountain_detected"][()]
                    ) == 1

                    if excluded:
                        automatic_success = 0
                        manual_success = 0
                    else:
                        # Preserve your original automatic criterion.
                        n = min(
                            len(automatic_labels),
                            len(automatic_quality),
                        )

                        automatic_success = int(
                            np.any(
                                automatic_labels[:n]
                                & (
                                    automatic_quality[:n]
                                    >= AUTOMATIC_QUALITY_THRESHOLD
                                )
                            )
                        )

                        manual_success = int(np.any(manual_labels))

                    rows.append({
                        "experiment_id": str(exp),
                        "round_id": str(round_id),
                        "bout_id": str(bout_id),
                        "automatic_success": automatic_success,
                        "manual_success": manual_success,
                    })

    return pd.DataFrame(rows)


# ============================================================
# 4. Calculate success rates per experiment and round
# ============================================================

def success_rates_per_round(bout_table, success_column):
    """
    Denominator = number of bouts included in the bout table.
    Numerator = number of successful bouts.
    """
    return (
        bout_table.groupby(
            ["experiment_id", "round_id"]
        )[success_column]
        .agg(successes="sum", n_bouts="size")
        .assign(
            success_rate=lambda d: d["successes"] / d["n_bouts"]
        )
        .reset_index()
    )


# ============================================================
# 6. Convert SH bouts into participant-specific rates
# ============================================================

def participant_from_bout(bout_id):
    """
    Recognise participant suffixes such as _1_SH and _2_SH.
    """
    match = re.search(r"_(1|2)_SH$", str(bout_id))

    return int(match.group(1)) if match else None


def make_sh_rates(bout_table, success_column):
    """
    Returns two SH views:
      1. Separate rates for participant 1 and participant 2.
      2. Combined rate over all SH bouts.

    This treats each SH bout as one observation. It does not assign
    an individual evasion to its initiator.
    """
    sh = bout_table[bout_table["round_id"] == "SH"].copy()

    sh["participant"] = sh["bout_id"].map(participant_from_bout)

    separate = (
        sh[sh["participant"].isin([1, 2])]
        .groupby(["experiment_id", "participant"])[success_column]
        .agg(successes="sum", n_bouts="size")
        .assign(
            success_rate=lambda d: d["successes"] / d["n_bouts"]
        )
        .reset_index()
    )

    combined = (
        sh.groupby("experiment_id")[success_column]
        .agg(successes="sum", n_bouts="size")
        .assign(
            success_rate=lambda d: d["successes"] / d["n_bouts"]
        )
        .reset_index()
    )

    return separate, combined


# ============================================================
# 7. Plot paired scatter plots
# ============================================================

def plot_rate_scatter(
    rates,
    x_round,
    y_round,
    title,
    ax,
    x_label=None,
    y_label=None,
):
    """
    One point per experiment ID, matching the same experiment across
    the two rounds. Only experiments with both rates are plotted.
    """
    x_data = (
        rates[rates["round_id"] == x_round]
        [["experiment_id", "success_rate"]]
        .rename(columns={"success_rate": "x"})
    )

    y_data = (
        rates[rates["round_id"] == y_round]
        [["experiment_id", "success_rate"]]
        .rename(columns={"success_rate": "y"})
    )

    paired = x_data.merge(
        y_data,
        on="experiment_id",
        how="inner",
        validate="one_to_one",
    )

    ax.scatter(
        paired["x"],
        paired["y"],
        s=65,
        alpha=0.8,
        edgecolors="black",
        linewidths=0.5,
    )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="grey",
        linewidth=1,
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(x_label or f"{x_round} success rate")
    ax.set_ylabel(y_label or f"{y_round} success rate")
    ax.set_title(f"{title}\n(n={len(paired)} experiments)")
    ax.grid(alpha=0.2)

    return paired


# ------------------------------------------------
# Helper: calculate signed R-squared relative
# to the identity line (y = x)
# ------------------------------------------------

def calculate_signed_r2(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 2:
        return np.nan

    differences = y - x

    denominator = np.sum(y**2)

    if denominator == 0:
        return np.nan

    r2 = 1 - np.sum(differences**2) / denominator

    # Positive: predominantly above y = x
    # Negative: predominantly below y = x
    mean_difference = np.mean(differences)

    if np.isclose(mean_difference, 0):
        return 0.0

    return np.sign(mean_difference) * r2

# ------------------------------------------------
# Helper: annotate signed R-squared
# ------------------------------------------------


def annotate_signed_r2(ax, x, y, position: str = 'top'):

    signed_r2 = calculate_signed_r2(x, y)

    if np.isnan(signed_r2):
        annotation = (
            f"Signed $R^2$ = N/A\n"
            f"n = {len(x)}"
        )
    else:
        annotation = (
            f"Signed $R^2$ = {signed_r2:+.3f}\n"
            f"n = {len(x)}"
        )

    ax.text(
        1.0 if position == 'top' else 0.98, 1.22 if position == 'top' else -0.18,
        annotation,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor="grey",
            alpha=0.9,
        ),
        zorder=10,
    )


def plot_method_comparisons(
    method_name,
    rates,
    sh_separate,
    sh_combined,
    output_dir="../bout_info/scatter_comparisons",
):
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 8),
    )

    fig.subplots_adjust(
        top=0.75,
        bottom=0.10,
        wspace=0.3,
    )

    fig.suptitle(
        f"{method_name} success-rate comparisons",
        fontsize=14,
        y=0.97,
    )

    colors = {
        1: "tab:blue",
        2: "tab:orange",
    }

    # ------------------------------------------------
    # Prepare individual-round rates
    # ------------------------------------------------

    p1 = (
        rates[rates["round_id"] == "P1"]
        [["experiment_id", "success_rate"]]
        .rename(columns={"success_rate": "individual_rate"})
    )

    p2 = (
        rates[rates["round_id"] == "P2"]
        [["experiment_id", "success_rate"]]
        .rename(columns={"success_rate": "individual_rate"})
    )

    individual_data = {1: p1, 2: p2}


    # ------------------------------------------------
    # Panel 1: Individual vs corresponding SH participant
    # ------------------------------------------------

    paired_results = {}

    for participant in [1, 2]:

        shared = (
            sh_separate[
                sh_separate["participant"] == participant
            ]
            [["experiment_id", "success_rate"]]
            .rename(columns={"success_rate": "shared_rate"})
        )

        paired = individual_data[participant].merge(
            shared,
            on="experiment_id",
            how="inner",
        )

        paired_results[
            f"corresponding_SH_P{participant}"
        ] = paired.copy()

        axes[0].scatter(
            paired["individual_rate"],
            paired["shared_rate"],
            color=colors[participant],
            label=f"Participant {participant} (n={len(paired)})",
            s=55,
            alpha=0.8,
            edgecolors="black",
            linewidths=0.5,
        )

        for _, row in paired.iterrows():

            axes[0].annotate(
                str(row["experiment_id"]),
                (row["individual_rate"], row["shared_rate"]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=5.5,
            )

    # Calculate signed R² across both participants
    all_paired = pd.concat([
        paired_results["corresponding_SH_P1"],
        paired_results["corresponding_SH_P2"],
    ], ignore_index=True)

    annotate_signed_r2(
        axes[0],
        all_paired["individual_rate"].to_numpy(),
        all_paired["shared_rate"].to_numpy(),
    )

    axes[0].set_title(
        "Individual vs corresponding SH participant",
        pad=12,
    )

    axes[0].set_xlabel(
        "Individual-round success rate"
    )

    axes[0].set_ylabel(
        "Corresponding SH participant success rate"
    )

    axes[0].legend(
        loc="upper left",
        bbox_to_anchor=(0, 1.22),
        ncol=1,
        fontsize=9,
        framealpha=0.9,
    )

    # ------------------------------------------------
    # Panel 2: Individual vs combined SH
    # ------------------------------------------------

    combined = (
        sh_combined[
            ["experiment_id", "success_rate"]
        ]
        .rename(columns={"success_rate": "shared_rate"})
    )

    panel2_paired = []

    for participant in [1, 2]:

        paired = individual_data[participant].merge(
            combined,
            on="experiment_id",
            how="inner",
        )

        paired_results[
            f"combined_SH_P{participant}"
        ] = paired.copy()

        panel2_paired.append(paired)

        axes[1].scatter(
            paired["individual_rate"],
            paired["shared_rate"],
            color=colors[participant],
            label=f"Participant {participant} (n={len(paired)})",
            s=55,
            alpha=0.8,
            edgecolors="black",
            linewidths=0.5,
        )

        for _, row in paired.iterrows():

            axes[1].annotate(
                str(row["experiment_id"]),
                (row["individual_rate"], row["shared_rate"]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=5.5,
            )

    # Calculate signed R² across both participants
    all_paired = pd.concat(
        panel2_paired,
        ignore_index=True,
    )

    annotate_signed_r2(
        axes[1],
        all_paired["individual_rate"].to_numpy(),
        all_paired["shared_rate"].to_numpy(),
    )

    axes[1].set_title(
        "Individual vs combined SH",
        pad=12,
    )

    axes[1].set_xlabel(
        "Individual-round success rate"
    )

    axes[1].set_ylabel(
        "Combined SH success rate"
    )

    axes[1].legend(
        loc="upper left",
        bbox_to_anchor=(0, 1.22),
        ncol=1,
        fontsize=9,
        framealpha=0.9,
    )

    # ------------------------------------------------
    # Formatting
    # ------------------------------------------------

    for ax in axes:

        margin = 0.05
        ax.plot(
            [-margin, 1 + margin],
            [-margin, 1 + margin],
            linestyle="--",
            color="grey",
            linewidth=1,
        )

        ax.set_xlim(-margin, 1 + margin)
        ax.set_ylim(-margin, 1 + margin)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"{method_name} success-rate comparisons",
        fontsize=14,
    )

    fig.savefig(
        output_dir / f"{method_name}_success_rate_comparisons.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    return paired_results


def make_kmeans_evasion_table(kmeans_labels_decided, ids_train):

    if len(kmeans_labels_decided) != len(ids_train):
        raise ValueError("Labels and IDs must have equal lengths.")

    rows = []

    for identifier, label in zip(ids_train, kmeans_labels_decided):

        parsed = parse_kmeans_id(identifier)

        if parsed is None:
            continue

        experiment_id, round_id, bout_id, evasion_index = parsed

        # Exclude experimental rounds entirely.
        if round_id in ("P1R1", "P1R2", "P1R3"):
            continue

        rows.append({
            "experiment_id": str(experiment_id),
            "round_id": str(round_id),
            "bout_id": str(bout_id),
            "evasion_index": int(evasion_index),
            "kmeans_success": int(label),
        })

    df = pd.DataFrame(rows)

    df = df.drop_duplicates(
        subset=[
            "experiment_id",
            "round_id",
            "bout_id",
            "evasion_index"
        ]
    )

    return df



def make_training_hdf5_tables(
    hdf5_path,
    kmeans_evasions,
    manually_excluded_as_non_fountains=False,
):

    rows = []

    # Select training bouts, not individual training evasions.
    training_bouts = set(
        zip(
            kmeans_evasions["experiment_id"].astype(str),
            kmeans_evasions["round_id"].astype(str),
            kmeans_evasions["bout_id"].astype(str),
        )
    )

    with h5py.File(hdf5_path, "r") as f:

        for exp in f.keys():

            for round_id in f[exp].keys():

                if round_id not in ("P1", "P2", "SH"):
                    continue

                for bout_id in f[exp][round_id].keys():

                    bout_key = (
                        str(exp),
                        str(round_id),
                        str(bout_id),
                    )

                    if bout_key not in training_bouts:
                        continue

                    bout = f[exp][round_id][bout_id]

                    characteristics = bout["bout_characteristics"]
                    qualities = bout["evasion_qualities"]
                    prey = bout["prey_characteristics"]

                    if characteristics["evasion_detected"][()] <= 0:
                        continue

                    excluded = (
                        int(characteristics["excluded"][()])
                        if "excluded" in characteristics else 0
                    )

                    if excluded and not manually_excluded_as_non_fountains:
                        continue

                    automatic_labels = np.asarray(
                        qualities["fnt_according_to_trends"][()]
                    ).astype(bool)

                    automatic_quality = np.asarray(
                        qualities["fnt_combined_quality"][()],
                        dtype=float
                    )

                    manual_labels = np.asarray(
                        prey["manual_fountain_detected"][()]
                    )

                    lengths = {
                        "automatic_labels": len(automatic_labels),
                        "automatic_quality": len(automatic_quality),
                        "manual_labels": len(manual_labels),
                    }

                    if len(set(lengths.values())) != 1:
                        raise ValueError(
                            f"Inconsistent evasion array lengths for "
                            f"{exp}/{round_id}/{bout_id}: {lengths}"
                        )

                    n = len(automatic_labels)

                    for evasion_index in range(n):

                        rows.append({
                            "experiment_id": str(exp),
                            "round_id": str(round_id),
                            "bout_id": str(bout_id),
                            "evasion_index": evasion_index,
                            "automatic_success": int(
                                automatic_labels[evasion_index]
                                and automatic_quality[evasion_index]
                                >= AUTOMATIC_QUALITY_THRESHOLD
                            ),
                            "manual_success": int(
                                manual_labels[evasion_index] == 1
                            ),
                        })

    evasion_df = pd.DataFrame(rows)

    bout_df = (
        evasion_df.groupby(
            ["experiment_id", "round_id", "bout_id"],
            as_index=False
        )
        .agg(
            automatic_success=("automatic_success", "max"),
            manual_success=("manual_success", "max"),
            n_evasions=("evasion_index", "size"),
        )
    )

    return evasion_df, bout_df


def get_comparison_pairs(metrics, combined_sh, value_column):
    """
    Returns:
        corresponding:
            Individual P1 vs SH P1, and individual P2 vs SH P2.

        combined:
            Individual P1/P2 vs combined SH.
    """

    individual = {}

    for participant, round_id in [(1, "P1"), (2, "P2")]:

        individual[participant] = (
            metrics[
                (metrics["round_id"] == round_id)
                & (metrics["participant"] == participant)
            ][["experiment_id", value_column]]
            .rename(columns={value_column: "alone"})
        )

    corresponding = {}
    combined = {}

    for participant in [1, 2]:

        shared = (
            metrics[
                (metrics["round_id"] == "SH")
                & (metrics["participant"] == participant)
            ][["experiment_id", value_column]]
            .rename(columns={value_column: "shared"})
        )

        corresponding[participant] = individual[participant].merge(
            shared,
            on="experiment_id",
            how="inner",
            validate="one_to_one",
        )

        shared_combined = (
            combined_sh[["experiment_id", value_column]]
            .rename(columns={value_column: "shared"})
        )

        combined[participant] = individual[participant].merge(
            shared_combined,
            on="experiment_id",
            how="inner",
            validate="one_to_one",
        )

    return corresponding, combined


def plot_success_count_comparisons(
    method_name,
    metrics,
    combined_sh,
    output_dir="../bout_info/scatter_comparisons",
):
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    colors = {
        1: "tab:blue",
        2: "tab:orange",
    }

    # Two definitions of success.
    row_definitions = [
        {
            "name": "Bout",
            "rate_column": "bout_success_rate",
            "count_column": "n_bouts",
            "success_label": "Bout success rate",
            "count_label": "Number of bouts",
        },
        {
            "name": "Evasion",
            "rate_column": "evasion_success_rate",
            "count_column": "n_evasions",
            "success_label": "Evasion success rate",
            "count_label": "Number of evasions",
        },
    ]

    fig, axes = plt.subplots(
        2, 5,
        figsize=(23, 10),
    )

    fig.subplots_adjust(
        left=0.06,
        right=0.98,
        bottom=0.15,
        top=0.87,
        wspace=0.40,
        hspace=0.48,
    )

    column_titles = [
        "Success rate:\nalone vs individual SH",
        "Individual counts:\nalone vs individual SH",
        "Individual counts:\nalone vs combined SH",
        "Alone vs combined SH\n(count distributions)",
        "Alone vs individual SH\n(count distributions)",
    ]

    for j, title in enumerate(column_titles):
        axes[0, j].set_title(title, fontsize=11, pad=12)

    # ------------------------------------------------
    # Helper: scatter plot
    # ------------------------------------------------

    def draw_scatter(ax, pairs, xlabel, ylabel, identity=False):

        all_paired = []

        for participant in [1, 2]:
            paired = pairs[participant].dropna(
                subset=["alone", "shared"]
            )

            all_paired.append(paired)

            ax.scatter(
                paired["alone"],
                paired["shared"],
                color=colors[participant],
                label=f"P{participant} (n={len(paired)})",
                s=45,
                alpha=0.8,
                edgecolors="black",
                linewidths=0.4,
            )

        # Signed R² across both participants.
        all_paired = pd.concat(all_paired, ignore_index=True)

        annotate_signed_r2(
            ax,
            all_paired["alone"].to_numpy(),
            all_paired["shared"].to_numpy(),
            position="bottom"
        )

        if identity:

            ax.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                color="grey",
                linewidth=1,
            )

            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)

        else:

            all_values = []

            for participant in [1, 2]:

                paired = pairs[participant]

                if not paired.empty:
                    all_values.extend(paired["alone"].dropna().tolist())
                    all_values.extend(paired["shared"].dropna().tolist())

            if all_values:
                upper = max(all_values)
                margin = max(1, upper * 0.08)
                lower = -margin
                upper += margin

                ax.set_xlim(lower, upper)
                ax.set_ylim(lower, upper)

                ax.plot(
                    [lower, upper],
                    [lower, upper],
                    linestyle="--",
                    color="grey",
                    linewidth=1,
                    zorder=0,
                )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)

    # ------------------------------------------------
    # Helper: boxplot with jittered points and means
    # ------------------------------------------------

    def draw_boxplot(ax, pairs, xlabel, ylabel, connect: bool = False):

        paired_data = []

        for participant in [1, 2]:
            paired = pairs[participant].dropna(
                subset=["alone", "shared"]
            ).copy()

            paired["participant"] = participant

            paired_data.append(paired)

        paired_data = pd.concat(
            paired_data,
            ignore_index=True,
        )

        if paired_data.empty:
            ax.text(
                0.5, 0.5,
                "No paired data",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

            return

        alone_values = paired_data["alone"].to_numpy()
        shared_values = paired_data["shared"].to_numpy()

        # --------------------------------------------
        # Boxplots
        # --------------------------------------------

        positions = [1, 2]

        ax.boxplot(
            [alone_values, shared_values],
            positions=positions,
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="black", linewidth=1.5),
            boxprops=dict(
                facecolor="lightgrey",
                edgecolor="black",
                alpha=0.65,
            ),
            whiskerprops=dict(color="black"),
            capprops=dict(color="black"),
        )

        rng = np.random.default_rng(42)

        # --------------------------------------------
        # Jitter individual observations
        # --------------------------------------------

        alone_jitter = rng.uniform(
            -0.12, 0.12, size=len(paired_data)
        )

        shared_jitter = rng.uniform(
            -0.12, 0.12, size=len(paired_data)
        )

        alone_x = 1 + alone_jitter
        shared_x = 2 + shared_jitter

        # --------------------------------------------
        # Connect corresponding observations
        # --------------------------------------------
        if connect:
            for i, row in paired_data.iterrows():
                participant = row["participant"]

                ax.plot(
                    [alone_x[i], shared_x[i]],
                    [row["alone"], row["shared"]],
                    color=colors[participant],
                    alpha=0.35,
                    linewidth=0.9,
                    zorder=2,
                )

        # --------------------------------------------
        # Scatter points
        # --------------------------------------------

        for participant in [1, 2]:
            mask = paired_data["participant"].to_numpy() == participant

            ax.scatter(
                alone_x[mask],
                alone_values[mask],
                color=colors[participant],
                s=28,
                alpha=0.8,
                edgecolors="black",
                linewidths=0.35,
                label=f"P{participant}",
                zorder=3,
            )

            ax.scatter(
                shared_x[mask],
                shared_values[mask],
                color=colors[participant],
                s=28,
                alpha=0.8,
                edgecolors="black",
                linewidths=0.35,
                zorder=3,
            )

        # --------------------------------------------
        # Connect group means
        # --------------------------------------------

        means = [
            np.mean(alone_values),
            np.mean(shared_values),
        ]

        ax.plot(
            positions,
            means,
            color="black",
            marker="D",
            markersize=7,
            linewidth=2,
            label="Mean",
            zorder=5,
        )

        ax.set_xticks(positions)
        ax.set_xticklabels(["Alone", "SH"])
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", alpha=0.2)

    # ------------------------------------------------
    # Main loop: two rows
    # ------------------------------------------------

    for row_idx, definition in enumerate(row_definitions):

        rate_column = definition["rate_column"]
        count_column = definition["count_column"]

        rate_pairs, _ = get_comparison_pairs(
            metrics,
            combined_sh,
            rate_column,
        )

        individual_pairs, combined_pairs = get_comparison_pairs(
            metrics,
            combined_sh,
            count_column,
        )

        # Row label.
        axes[row_idx, 0].text(
            -0.38, 0.5,
            definition["name"],
            transform=axes[row_idx, 0].transAxes,
            rotation=90,
            fontsize=13,
            fontweight="bold",
            ha="center",
            va="center",
        )

        # --------------------------------------------
        # Column 1: Success rates
        # --------------------------------------------

        draw_scatter(
            axes[row_idx, 0],
            rate_pairs,
            "Alone success rate",
            "Individual SH success rate",
            identity=True,
        )

        axes[row_idx, 0].legend(
            fontsize=8,
            loc="lower right",
        )

        # --------------------------------------------
        # Column 2: Individual counts vs individual SH
        # --------------------------------------------

        draw_scatter(
            axes[row_idx, 1],
            individual_pairs,
            f"Alone {definition['count_label'].lower()}",
            f"Individual SH {definition['count_label'].lower()}",
        )

        # --------------------------------------------
        # Column 3: Individual counts vs combined SH
        # --------------------------------------------

        draw_scatter(
            axes[row_idx, 2],
            combined_pairs,
            f"Alone {definition['count_label'].lower()}",
            f"Combined SH {definition['count_label'].lower()}",
        )

        # --------------------------------------------
        # Column 4: Boxplot alone vs combined SH
        # --------------------------------------------

        draw_boxplot(
            axes[row_idx, 3],
            combined_pairs,
            "Condition",
            definition["count_label"],
            connect=False
        )

        # --------------------------------------------
        # Column 5: Boxplot alone vs individual SH
        # --------------------------------------------

        draw_boxplot(
            axes[row_idx, 4],
            individual_pairs,
            "Condition",
            definition["count_label"],
            connect=True
        )

        # Row-specific title.
        axes[row_idx, 0].set_title(
            f"{definition['name']} success: "
            f"{definition['success_label']}",
            fontsize=10,
            pad=10,
        ) if row_idx == 1 else None

    fig.suptitle(
        f"{method_name}: success rates and attack counts",
        fontsize=16,
        y=0.96,
    )

    fig.savefig(
        output_dir / (
            f"{method_name}_success_and_count_comparisons.png"
        ),
        dpi=250,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)


def make_comparison_metrics(evasion_table):

    ev = evasion_table.copy()

    ev = ev.loc[:, ~ev.columns.duplicated()]

    success_column = next(
        (
            col for col in (
                "kmeans_success",
                "automatic_success",
                "manual_success",
                "success",
            )
            if col in ev.columns
        ),
        None,
    )

    if success_column is None:
        raise ValueError("No success column found.")

    ev["success"] = ev[success_column].astype(int)

    # Identify participant.
    ev["participant"] = ev.apply(
        lambda r: (
            participant_from_bout(r["bout_id"])
            if r["round_id"] == "SH"
            else (
                1 if r["round_id"] == "P1"
                else 2 if r["round_id"] == "P2"
                else None
            )
        ),
        axis=1,
    )

    # Every row represents one unique evasion.
    ev = ev.drop_duplicates(
        subset=[
            "experiment_id",
            "round_id",
            "bout_id",
            "evasion_index",
        ]
    )

    # --------------------------------------------
    # 1. Aggregate evasions into bouts
    # --------------------------------------------

    bout_keys = [
        "experiment_id",
        "round_id",
        "bout_id",
        "participant",
    ]

    bouts = (
        ev.groupby(
            bout_keys,
            as_index=False,
            dropna=False,
        )
        .agg(
            bout_success=("success", "max"),
            n_evasions=("evasion_index", "nunique"),
            successful_evasions=("success", "sum"),
        )
    )

    # --------------------------------------------
    # 2. Participant-level metrics
    # --------------------------------------------

    participant_metrics = (
        bouts.groupby(
            ["experiment_id", "round_id", "participant"],
            as_index=False,
            dropna=False,
        )
        .agg(
            n_bouts=("bout_id", "nunique"),
            successful_bouts=("bout_success", "sum"),
            n_evasions=("n_evasions", "sum"),
            successful_evasions=("successful_evasions", "sum"),
        )
    )

    participant_metrics["bout_success_rate"] = (
        participant_metrics["successful_bouts"]
        / participant_metrics["n_bouts"]
    )

    participant_metrics["evasion_success_rate"] = (
        participant_metrics["successful_evasions"]
        / participant_metrics["n_evasions"]
    )

    # --------------------------------------------
    # 3. Combined SH metrics
    # --------------------------------------------

    sh_bouts = bouts[bouts["round_id"] == "SH"]

    combined_sh = (
        sh_bouts.groupby("experiment_id")
        .agg(
            n_bouts=("bout_id", "nunique"),
            successful_bouts=("bout_success", "sum"),
            n_evasions=("n_evasions", "sum"),
            successful_evasions=("successful_evasions", "sum"),
        )
        .reset_index()
    )

    combined_sh["bout_success_rate"] = (
        combined_sh["successful_bouts"]
        / combined_sh["n_bouts"]
    )

    combined_sh["evasion_success_rate"] = (
        combined_sh["successful_evasions"]
        / combined_sh["n_evasions"]
    )

    # --------------------------------------------
    # 4. Sanity checks
    # --------------------------------------------

    print("\n--- METRICS SANITY CHECK ---")

    print(
        participant_metrics[
            [
                "round_id",
                "participant",
                "n_bouts",
                "n_evasions",
            ]
        ].to_string(index=False)
    )

    print("\nCombined SH:")

    print(
        combined_sh[
            [
                "experiment_id",
                "n_bouts",
                "n_evasions",
            ]
        ].to_string(index=False)
    )

    if (participant_metrics["n_evasions"]
            < participant_metrics["n_bouts"]).any():

        raise ValueError(
            "Some participant groups have fewer evasions than bouts."
        )

    return participant_metrics, combined_sh


def connect_sh_alone_observations(
    ax,
    df,
    value_col,
    id_cols,
    sh_x,
    alone_x,
    jitter=0,
    color="grey",
    alpha=0.5,
    linewidth=0.8,
):
    """
    Connect corresponding SH and Alone observations.

    sh_x and alone_x are the x-axis positions of the two boxplots.
    """

    paired = df.pivot_table(
        index=id_cols,
        columns="condition",
        values=value_col,
        aggfunc="first",
    ).dropna(subset=["SH", "Alone"])

    for _, row in paired.iterrows():

        ax.plot(
            [sh_x, alone_x],
            [row["SH"], row["Alone"]],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
            zorder=1,
        )


def plot_all_success_count_comparisons(
    kmeans_labels_decided,
    ids_train,
    output_dir="../bout_info/scatter_comparisons",
    output_hdf5_file="../database/bout_info_with_glued_bouts-aut_fnt1.h5",
    manually_excluded_as_non_fountains=False,
    diagnostics=False,
):
    import os

    os.makedirs(output_dir, exist_ok=True)

    # --------------------------------------------
    # 1. K-means training evasions
    # --------------------------------------------

    kmeans_evasions = make_kmeans_evasion_table(
        kmeans_labels_decided,
        ids_train,
    )

    # Exclude P1R1/P1R2/P1R3 experiments
    kmeans_evasions = kmeans_evasions[
        kmeans_evasions["round_id"].isin(["P1", "P2", "SH"])
    ].copy()

    if diagnostics:
        inspect_evasion_counts(
            kmeans_evasions,
            "1. Original K-means evasions"
        )
    # --------------------------------------------
    # 2. HDF5 tables restricted to training
    # --------------------------------------------

    automatic_evasions, automatic_bouts = make_training_hdf5_tables(
        output_hdf5_file,
        kmeans_evasions,
        manually_excluded_as_non_fountains,
    )

    # --------------------------------------------
    # 3. Match K-means and HDF5 observations
    # --------------------------------------------

    keys = [
        "experiment_id",
        "round_id",
        "bout_id",
        "evasion_index",
    ]

    multiple = (
        automatic_evasions.groupby(
            ["experiment_id", "round_id", "bout_id"]
        )
        .agg(
            n_evasions=("evasion_index", "nunique"),
            evasion_indices=(
                "evasion_index",
                lambda x: list(sorted(x))
            )
        )
        .query("n_evasions > 1")
    )

    print("\nBouts with multiple evasions:")
    print(multiple.to_string())
    automatic_evasions = automatic_evasions.merge(
        kmeans_evasions[keys],
        on=keys,
        how="inner",
    )
    # Identify HDF5 evasions that have no K-means counterpart.

    hdf5_keys = set(
        map(
            tuple,
            automatic_evasions[keys].astype(str).to_numpy()
        )
    )

    kmeans_keys = set(
        map(
            tuple,
            kmeans_evasions[keys].astype(str).to_numpy()
        )
    )

    missing_keys = hdf5_keys - kmeans_keys

    print("\nHDF5 evasions missing from K-means:")
    print("Number missing:", len(missing_keys))

    for key in sorted(missing_keys):
        print(key)

    # --------------------------------------------
    # 4. Calculate metrics
    # --------------------------------------------

    kmeans_metrics, kmeans_combined = make_comparison_metrics(
        kmeans_evasions.rename(
            columns={"kmeans_success": "success"}
        )
    )

    automatic_metrics, automatic_combined = make_comparison_metrics(
        automatic_evasions.rename(
            columns={"automatic_success": "success"}
        )
    )

    manual_metrics, manual_combined = make_comparison_metrics(
        automatic_evasions.rename(
            columns={"manual_success": "success"}
        )
    )
    # --------------------------------------------
    # 5. Keep only common groups
    # --------------------------------------------

    group_cols = [
        "experiment_id",
        "round_id",
        "participant",
    ]

    common_groups = (
        set(map(tuple, kmeans_metrics[group_cols].to_numpy()))
        & set(map(tuple, automatic_metrics[group_cols].to_numpy()))
        & set(map(tuple, manual_metrics[group_cols].to_numpy()))
    )

    def filter_groups(df):
        mask = df[group_cols].apply(tuple, axis=1).isin(common_groups)
        return df.loc[mask].copy()

    kmeans_metrics = filter_groups(kmeans_metrics)
    automatic_metrics = filter_groups(automatic_metrics)
    manual_metrics = filter_groups(manual_metrics)

    # --------------------------------------------
    # 6. Generate figures
    # --------------------------------------------

    results = {}

    methods = {
        "Kmeans": (kmeans_metrics, kmeans_combined),
        "Automatic": (automatic_metrics, automatic_combined),
        "Manual": (manual_metrics, manual_combined),
    }

    for method_name, (metrics, combined_sh) in methods.items():

        results[method_name] = plot_success_count_comparisons(
            method_name=method_name,
            metrics=metrics,
            combined_sh=combined_sh,
            output_dir=output_dir,
        )

    return {
        "figures": results,
        "metrics": {
            "Kmeans": kmeans_metrics,
            "Automatic": automatic_metrics,
            "Manual": manual_metrics,
        },
    }


def inspect_evasion_counts(df, name):

    print(f"\n{'='*55}")
    print(f"DIAGNOSTICS: {name}")
    print(f"{'='*55}")

    if df.empty:
        print("DataFrame is EMPTY")
        return

    bout_keys = [
        "experiment_id",
        "round_id",
        "bout_id",
    ]

    print("Total evasion rows:", len(df))

    print(
        "Unique bouts:",
        df[bout_keys].drop_duplicates().shape[0]
    )

    evasions_per_bout = df.groupby(bout_keys).size()

    print("\nDistribution of evasions per bout:")
    print(evasions_per_bout.value_counts().sort_index())

    print("\nBouts with multiple evasions:",
          (evasions_per_bout > 1).sum())

    print("Maximum evasions in one bout:",
          evasions_per_bout.max())

    print("Mean evasions per bout:",
          round(evasions_per_bout.mean(), 2))

    print("\nCounts by round:")

    print(
        df.groupby("round_id").agg(
            n_evasions=("evasion_index", "size"),
            n_bouts=("bout_id", "nunique"),
        )
    )


def create_angle_groups(angles):

    groups = []

    for lower, upper, name in ATTACK_ANGLE_BINS:

        mask = (
            (angles >= lower)
            & (angles < upper)
        )

        groups.append((name, mask))

    return groups


ATTACK_ANGLE_BINS = [
    (0, 60, "Front attack ([0-60] deg)"),
    (60, 120, "Side attack ([60-120] deg)"),
    (120, 180, "Back attack ([120-180] deg)"),
]


def get_attack_angle_groups(
    X_orig,
    evasion_offsets,
    frames_before,
):

    attack_angles = np.full(
        len(evasion_offsets),
        np.nan,
    )

    for i, offset in enumerate(evasion_offsets):

        idx = int(offset) - frames_before

        if 0 <= idx < X_orig.shape[2]:

            attack_angles[i] = X_orig[i, 0, idx]

    groups = []

    for lower, upper, name in ATTACK_ANGLE_BINS:

        mask = (
            (attack_angles >= lower)
            & (attack_angles < upper)
        )

        groups.append((name, mask))

    return attack_angles, groups


def get_initial_approach_angles(
    ids_all,
    output_hdf5_file='../database/bout_info_with_glued_bouts-aut_fnt1.h5',
):
    ids_all = np.asarray(ids_all).astype(str)

    # One entry per evasion
    initial_angles = np.full(len(ids_all), np.nan)

    # Cache angles so each bout is read only once
    bout_angle_cache = {}

    with h5py.File(output_hdf5_file, 'r', libver='latest') as f:

        for i, identifier in enumerate(ids_all):

            exp, round_id, bout_id, evasion_id = identifier.split('; ')

            bout_identifier = f"{exp}; {round_id}; {bout_id}"

            # Retrieve from cache if already processed
            if bout_identifier not in bout_angle_cache:

                try:
                    attack_angle = np.asarray(
                        f[exp][round_id][bout_id][
                            'predator_characteristics'
                        ]['predator_position_attack_angle'][()]
                    ).ravel()

                    if len(attack_angle):
                        bout_angle_cache[bout_identifier] = attack_angle[0]
                    else:
                        bout_angle_cache[bout_identifier] = np.nan

                except KeyError:
                    bout_angle_cache[bout_identifier] = np.nan

            initial_angles[i] = bout_angle_cache[bout_identifier]

    return initial_angles



def plot_attack_angle_manual_split(
    X_train_orig,
    attack_angle_before,
    y_labels,
    straightness_train=None,
    window_before=30,
    fps=None,
):
    """
    Nine rows:

    1-6: Individual attack-angle/manual-label groups.
    7: Front attack means (two manual labels).
    8: Side attack means (two manual labels).
    9: Back attack means (two manual labels).

    Same color within each attack-angle category.

    Solid = Non-fountain
    Dashed = Fountain

    No final all-groups comparison row.
    """

    import numpy as np

    attack_angle_before = np.asarray(
        attack_angle_before,
        dtype=float
    )

    y_labels = np.asarray(y_labels).astype(int)

    ATTACK_ANGLE_BINS = [
        (0, 60, "Front attack"),
        (60, 120, "Side attack"),
        (120, 180, "Back attack"),
    ]

    palette = [
        "#0072B2",
        "#D55E00",
        "#009E73",
    ]

    group_names = []
    group_masks = []
    group_colors = []
    group_linestyles = []

    # --------------------------------------------
    # Six individual groups
    # --------------------------------------------

    for i, (lower, upper, angle_name) in enumerate(
        ATTACK_ANGLE_BINS
    ):

        angle_mask = (
            (attack_angle_before >= lower)
            & (attack_angle_before < upper)
        )

        for label, manual_name, linestyle in [
            (0, "Non-fountain", "-"),
            (1, "Fountain", "--"),
        ]:

            group_masks.append(
                angle_mask & (y_labels == label)
            )

            group_names.append(
                f"{angle_name} - {manual_name}"
            )

            group_colors.append(palette[i])
            group_linestyles.append(linestyle)

    # --------------------------------------------
    # Three category-specific mean rows
    # --------------------------------------------

    category_mean_groups = []

    for i, (lower, upper, angle_name) in enumerate(
        ATTACK_ANGLE_BINS
    ):

        angle_mask = (
            (attack_angle_before >= lower)
            & (attack_angle_before < upper)
        )

        category_mean_groups.append({
            "name": angle_name,
            "color": palette[i],

            "non_fountain_mask": (
                angle_mask & (y_labels == 0)
            ),

            "fountain_mask": (
                angle_mask & (y_labels == 1)
            ),
        })

    # --------------------------------------------
    # Plot
    # --------------------------------------------

    plot_predator_metrics_grouped(
        X_train_orig=X_train_orig,
        group_masks=group_masks,
        group_names=group_names,
        straightness_train=straightness_train,
        window_before=window_before,
        fps=fps,

        mean_colors=group_colors,
        mean_linestyles=group_linestyles,

        category_mean_groups=category_mean_groups,
    )


from pathlib import Path
import plotly.graph_objects as go
import plotly.io as pio
import json


def plot_interactive_umap_with_videos(
    X_umap,
    ids,
    manual_labels,
    kmeans_labels,
    video_root,
    output_html="interactive_evasion_umap.html",
):
    """
    Standalone interactive UMAP with evasion video playback.

    Parameters
    ----------
    X_umap : array
        UMAP coordinates (n_samples, 2).

    ids : array
        Evasion IDs:
        experiment; round; bout; evasion

    manual_labels : array
        Manual Fountain annotations (0 or 1).

    kmeans_labels : array
        Decided K-means labels (0 or 1).

    video_root : str or Path
        Path to the bout_info directory.

    output_html : str or Path
        Output HTML path. By default, the HTML is saved
        in the parent directory of bout_info.
    """

    # --------------------------------------------------
    # Validate inputs
    # --------------------------------------------------

    X_umap = np.asarray(X_umap)
    ids = np.asarray(ids).astype(str)

    manual_labels = np.asarray(manual_labels).ravel().astype(int)
    kmeans_labels = np.asarray(kmeans_labels).ravel().astype(int)

    n = len(ids)

    if not (
        len(X_umap) == len(manual_labels)
        == len(kmeans_labels) == n
    ):
        raise ValueError("Input lengths do not match.")

    if X_umap.ndim != 2 or X_umap.shape[1] < 2:
        raise ValueError("X_umap must have at least two dimensions.")

    if not np.isin(manual_labels, [0, 1]).all():
        raise ValueError("Manual labels must be 0 or 1.")

    if not np.isin(kmeans_labels, [0, 1]).all():
        raise ValueError("K-means labels must be 0 or 1.")

    video_root = Path(video_root).expanduser().resolve()

    if not video_root.is_dir():
        raise FileNotFoundError(
            f"Video directory does not exist: {video_root}"
        )

    # Save HTML next to bout_info by default.
    if output_html == "interactive_evasion_umap.html":
        output_html = video_root.parent / output_html
    else:
        output_html = Path(output_html).expanduser().resolve()

    output_html.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Build metadata
    # --------------------------------------------------

    metadata = []

    for evasion_id, manual, kmeans in zip(
        ids, manual_labels, kmeans_labels
    ):

        parts = [p.strip() for p in evasion_id.split(";")]

        if len(parts) != 4:
            raise ValueError(f"Unexpected ID: {evasion_id}")

        experiment, round_id, bout, evasion = parts

        # Handle SH rounds, which are stored as Shared
        round_candidates = [round_id]

        if round_id == "SH":
            round_candidates.append("Shared")
        elif round_id == "Shared":
            round_candidates.append("SH")

        video_path = None

        for candidate_round in round_candidates:

            candidate_path = (
                    video_root
                    / experiment
                    / candidate_round
                    / bout
                    / f"bout_divisions_{bout}.mp4"
            )

            if candidate_path.is_file():
                video_path = candidate_path
                break

        if video_path is None:
            video_path = (
                    video_root
                    / experiment
                    / round_candidates[-1]
                    / bout
                    / f"bout_divisions_{bout}.mp4"
            )

        if manual == 1 and kmeans == 1:
            category = "Both Fountain"

        elif manual == 0 and kmeans == 0:
            category = "Both Non-fountain"

        elif manual == 1 and kmeans == 0:
            category = "Manual Fountain / K-means Non-fountain"

        else:
            category = "Manual Non-fountain / K-means Fountain"

        # Relative path from the HTML file to the video.
        try:
            relative_video = video_path.relative_to(
                output_html.parent
            )
        except ValueError:
            relative_video = Path(
                __import__("os").path.relpath(
                    video_path,
                    output_html.parent
                )
            )

        metadata.append({
            "id": evasion_id,
            "evasion": evasion,
            "manual": "Fountain" if manual == 1 else "Non-fountain",
            "kmeans": "Fountain" if kmeans == 1 else "Non-fountain",
            "category": category,
            "video": relative_video.as_posix(),
            "video_exists": video_path.is_file(),
        })
    missing_videos = [
        item for item in metadata
        if not item["video_exists"]
    ]

    print("Missing videos:", len(missing_videos))

    for item in missing_videos[:20]:
        print(item["id"])
        print(item["video"])

    # --------------------------------------------------
    # Build one Plotly trace
    # --------------------------------------------------

    category_colors = {
        "Both Fountain": "#009E73",
        "Both Non-fountain": "#0072B2",
        "Manual Fountain / K-means Non-fountain": "#E69F00",
        "Manual Non-fountain / K-means Fountain": "#56B4E9",
    }

    categories = list(category_colors.keys())

    fig = go.Figure()

    for category in categories:
        indices = [
            i for i, item in enumerate(metadata)
            if item["category"] == category
        ]

        fig.add_trace(
            go.Scattergl(
                x=X_umap[indices, 0],
                y=X_umap[indices, 1],
                mode="markers",
                name=category,

                marker=dict(
                    color=category_colors[category],
                    size=8,
                    opacity=0.8,
                ),

                customdata=[
                    [
                        metadata[i]["id"],
                        metadata[i]["manual"],
                        metadata[i]["kmeans"],
                        metadata[i]["category"],
                        metadata[i]["video"],
                        metadata[i]["video_exists"],
                    ]
                    for i in indices
                ],

                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Manual: %{customdata[1]}<br>"
                    "K-means: %{customdata[2]}<br>"
                    "%{customdata[3]}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Interactive Evasion UMAP",
        xaxis_title="UMAP 1",
        yaxis_title="UMAP 2",
        template="plotly_white",
        height=750,
        clickmode="event",
        showlegend=True,
    )

    # --------------------------------------------------
    # HTML
    # --------------------------------------------------

    plot_div = pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=True,
        div_id="umap_plot",
        config={"responsive": True}
    )
    import json

    filter_data = []

    for i, item in enumerate(metadata):
        filter_data.append({
            "x": float(X_umap[i, 0]),
            "y": float(X_umap[i, 1]),
            "info": [
                item["id"],
                item["manual"],
                item["kmeans"],
                item["category"],
                item["video"],
                item["video_exists"],
            ]
        })

    filter_data_json = json.dumps(filter_data)

    html = r"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">

        <title>Interactive Evasion UMAP</title>

        <style>

            body {
                font-family: Arial;
                margin: 15px;
                background: #f4f4f4;
            }

            .container {
                display: grid;
                grid-template-columns: 60% 40%;
                gap: 12px;
                height: 90vh;
            }

            .panel {
                background: white;
                padding: 12px;
                border-radius: 8px;
                min-width: 0;
                overflow: auto;
            }

            #umap_plot {
                width: 100%;
            }

            video {
                width: 100%;
                max-height: 55vh;
                background: black;
                margin-top: 15px;
            }

            select {
                width: 100%;
                padding: 8px;
                margin-bottom: 12px;
            }

            .info {
                line-height: 1.8;
                overflow-wrap: anywhere;
            }

            .label {
                display: inline-block;
                padding: 5px 9px;
                border-radius: 5px;
                font-weight: bold;
            }

            .fountain {
                background: #d9ead3;
                color: #274e13;
            }

            .non-fountain {
                background: #fce5cd;
                color: #783f04;
            }

        </style>
    </head>

    <body>

        <h2>Interactive Evasion UMAP</h2>

        <div class="container">

            <div class="panel">

                <h3>Filter evasions</h3>

                
                <div style="display:flex; gap:12px; margin-bottom:15px; flex-wrap:wrap;">
                
                    <div style="flex:1; min-width:180px;">
                        <label><b>Filter evasions</b></label>
                
                        <select id="category_filter">
                            <option value="All">All evasions</option>
                            <option value="Both Fountain">Both Fountain</option>
                            <option value="Both Non-fountain">Both Non-fountain</option>
                            <option value="Manual Fountain / K-means Non-fountain">
                                Manual Fountain / K-means Non-fountain
                            </option>
                            <option value="Manual Non-fountain / K-means Fountain">
                                Manual Non-fountain / K-means Fountain
                            </option>
                            <option value="Disagreements">All disagreements</option>
                            <option value="Agreements">All agreements</option>
                        </select>
                    </div>
                
                    <div style="flex:1; min-width:180px;">
                        <label><b>Color points by</b></label>
                
                        <select id="color_by">
                            <option value="agreement">Agreement / disagreement</option>
                            <option value="manual">Manual annotation only</option>
                            <option value="kmeans">K-means prediction only</option>
                        </select>
                    </div>
                
                </div>


                <div id="plot_container">
                    PLOT_PLACEHOLDER
                </div>

                <p id="point_count"></p>

            </div>

            <div class="panel">

                <h3>Selected evasion</h3>

                <div id="evasion_id">
                    Click a point to inspect its evasion
                </div>

                <div class="info">

                    <p>
                        <b>Manual annotation:</b><br>
                        <span id="manual_label">-</span>
                    </p>

                    <p>
                        <b>K-means prediction:</b><br>
                        <span id="kmeans_label">-</span>
                    </p>

                    <p>
                        <b>Classification:</b><br>
                        <span id="category_label">-</span>
                    </p>

                    <p id="video_status">
                        No video selected.
                    </p>

                </div>

                <video id="evasion_video" controls preload="metadata">
                </video>

            </div>

        </div>
        <script>

            const originalPoints = FILTER_DATA_PLACEHOLDER;
            
            const plot = document.getElementById("umap_plot");
            const video = document.getElementById("evasion_video");
            
            const filter = document.getElementById("category_filter");
            const colorBy = document.getElementById("color_by");
            
            // --------------------------------------------
            // FIXED AXIS RANGES
            // --------------------------------------------
            
            const xValues = originalPoints.map(p => p.x);
            const yValues = originalPoints.map(p => p.y);
            
            const xMin = Math.min(...xValues);
            const xMax = Math.max(...xValues);
            
            const yMin = Math.min(...yValues);
            const yMax = Math.max(...yValues);
            
            const xPadding = (xMax - xMin) * 0.05 || 1;
            const yPadding = (yMax - yMin) * 0.05 || 1;
            
            
            // --------------------------------------------
            // COLOR DEFINITIONS
            // --------------------------------------------
            
            const agreementColors = {
                "Both Fountain": "#009E73",
                "Both Non-fountain": "#0072B2",
                "Manual Fountain / K-means Non-fountain": "#E69F00",
                "Manual Non-fountain / K-means Fountain": "#56B4E9"
            };
            
            const manualColors = {
                "Fountain": "#009E73",
                "Non-fountain": "#0072B2"
            };
            
            const kmeansColors = {
                "Fountain": "#D55E00",
                "Non-fountain": "#56B4E9"
            };
            
            
            // --------------------------------------------
            // DETERMINE COLOR GROUP
            // --------------------------------------------
            
            function getColorGroup(info, method) {
            
                const manual = info[1];
                const kmeans = info[2];
                const category = info[3];
            
                if (method === "manual") {
                    return manual;
                }
            
                if (method === "kmeans") {
                    return kmeans;
                }
            
                return category;
            }
            
            
            // --------------------------------------------
            // GET LEGEND CATEGORIES
            // --------------------------------------------
            
            function getCategories(method) {
            
                if (method === "manual") {
                    return ["Non-fountain", "Fountain"];
                }
            
                if (method === "kmeans") {
                    return ["Non-fountain", "Fountain"];
                }
            
                return [
                    "Both Fountain",
                    "Both Non-fountain",
                    "Manual Fountain / K-means Non-fountain",
                    "Manual Non-fountain / K-means Fountain"
                ];
            }
            
            
            // --------------------------------------------
            // GET COLOR
            // --------------------------------------------
            
            function getPointColor(group, method) {
            
                if (method === "manual") {
                    return manualColors[group];
                }
            
                if (method === "kmeans") {
                    return kmeansColors[group];
                }
            
                return agreementColors[group];
            }
            
            
            // --------------------------------------------
            // CLICK HANDLER
            // --------------------------------------------
            
            function attachClickHandler() {
            
                plot.removeAllListeners("plotly_click");
            
                plot.on("plotly_click", function(event) {
            
                    if (!event.points || event.points.length === 0) {
                        return;
                    }
            
                    const info = event.points[0].customdata;
            
                    document.getElementById("evasion_id").textContent = info[0];
            
                    document.getElementById("manual_label").textContent = info[1];
            
                    document.getElementById("kmeans_label").textContent = info[2];
            
                    document.getElementById("category_label").textContent = info[3];
            
                    document.getElementById("video_status").textContent = "";
            
                    video.pause();
                    video.removeAttribute("src");
                    video.load();
            
                    if (!info[5]) {
            
                        document.getElementById("video_status").textContent =
                            "Video file not found: " + info[4];
            
                        return;
                    }
            
                    video.src = info[4];
                    video.load();
            
                    document.getElementById("video_status").textContent =
                        "Loading video...";
            
                    video.onloadedmetadata = function() {
            
                        document.getElementById("video_status").textContent =
                            "Video loaded successfully.";
                    };
            
                    video.onerror = function() {
            
                        document.getElementById("video_status").textContent =
                            "Could not load video: " + info[4];
                    };
            
                });
            }
            
            
            // --------------------------------------------
            // FILTER AND COLOR UPDATE
            // --------------------------------------------
            
            function updateFilter() {
            
                const selectedFilter = filter.value;
                const selectedColor = colorBy.value;
            
                // Filter the original dataset, not the
                // previously filtered dataset.
            
                const filteredPoints = originalPoints.filter(point => {
            
                    const category = point.info[3];
            
                    if (selectedFilter === "All") {
                        return true;
                    }
            
                    if (selectedFilter === "Agreements") {
                        return (
                            category === "Both Fountain" ||
                            category === "Both Non-fountain"
                        );
                    }
            
                    if (selectedFilter === "Disagreements") {
                        return category.includes("Manual");
                    }
            
                    return category === selectedFilter;
                });
            
            
                // ----------------------------------------
                // CREATE SEPARATE TRACES FOR EACH LEGEND
                // CATEGORY
                // ----------------------------------------
            
                const categories = getCategories(selectedColor);
            
                const traces = categories.map(category => {
            
                    const points = filteredPoints.filter(point => {
            
                        return getColorGroup(
                            point.info,
                            selectedColor
                        ) === category;
            
                    });
            
                    return {
            
                        x: points.map(p => p.x),
            
                        y: points.map(p => p.y),
            
                        customdata: points.map(p => p.info),
            
                        mode: "markers",
            
                        type: "scattergl",
            
                        name: category,
            
                        showlegend: true,
            
                        marker: {
            
                            color: getPointColor(
                                category,
                                selectedColor
                            ),
            
                            size: 8,
            
                            opacity: 0.8
                        },
            
                        hovertemplate:
                            "<b>%{customdata[0]}</b><br>" +
                            "Manual: %{customdata[1]}<br>" +
                            "K-means: %{customdata[2]}<br>" +
                            "%{customdata[3]}" +
                            "<extra></extra>"
                    };
            
                });
            
            
                // ----------------------------------------
                // UPDATE PLOT
                // ----------------------------------------
            
                const layout = {
            
                    title: "Interactive Evasion UMAP",
            
                    xaxis: {
            
                        title: "UMAP 1",
            
                        range: [
                            xMin - xPadding,
                            xMax + xPadding
                        ],
            
                        autorange: false
                    },
            
                    yaxis: {
            
                        title: "UMAP 2",
            
                        range: [
                            yMin - yPadding,
                            yMax + yPadding
                        ],
            
                        autorange: false
                    },
            
                    template: "plotly_white",
            
                    height: 700,
            
                    clickmode: "event",
            
                    showlegend: true,
            
                    legend: {
                        title: {
                            text: "Coloring"
                        },
                        orientation: "h",
                        y: -0.15,
                        x: 0
                    },
            
                    margin: {
                        b: 100
                    }
                };
            
            
                Plotly.react(
                    plot,
                    traces,
                    layout,
                    {
                        responsive: true
                    }
            
                ).then(() => {
            
                    attachClickHandler();
            
                });
            
            
                // ----------------------------------------
                // UPDATE COUNT
                // ----------------------------------------
            
                document.getElementById("point_count").textContent =
                    "Showing " + filteredPoints.length +
                    " / " + originalPoints.length + " evasions";
            
            }
            
            
            // --------------------------------------------
            // EVENT LISTENERS
            // --------------------------------------------
            
            filter.addEventListener(
                "change",
                updateFilter
            );
            
            colorBy.addEventListener(
                "change",
                updateFilter
            );
            
            
            // --------------------------------------------
            // INITIAL PLOT
            // --------------------------------------------
            
            updateFilter();


        </script>

    </body>
    </html>
    """
    html = html.replace(
        "PLOT_PLACEHOLDER",
        plot_div
    )

    html = html.replace(
        "FILTER_DATA_PLACEHOLDER",
        filter_data_json
    )

    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)

    print("Saved HTML:", output_html)
    print("Total evasions:", n)

    return str(output_html)


def plot_approach_angle_by_bout(
    ids_all,
    initial_approach_angles_all,
    density=False,
    bins=18,
):
    """
    Plot 1:
        Three histograms (Front, Side, Back).
        X = bout position within round.
        Y = count or proportion within each category.

    Plot 2:
        Same three histograms (Front, Side, Back).
        Y = count or proportion relative to ALL attacks
            across all three angle categories.

    Plot 3:
        One histogram per bout position.
        X = initial approach angle.
        Y = count or probability density.

    Included rounds:
        P1, P2, P1R1, P1R2, P1R3

    Excluded:
        SH
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # --------------------------------------------
    # Parse IDs
    # --------------------------------------------

    ids = np.asarray(ids_all).astype(str)

    angles = np.asarray(
        initial_approach_angles_all,
        dtype=float
    )

    if len(ids) != len(angles):
        raise ValueError(
            "ids_all and angles must have equal length."
        )

    records = []

    for identifier, angle in zip(ids, angles):

        parts = [
            p.strip()
            for p in identifier.split(";")
        ]

        if len(parts) != 4:
            continue

        participant, round_id, bout_id, individual = parts

        if round_id not in [
            "P1", "P2", "P1R1", "P1R2", "P1R3"
        ]:
            continue

        try:
            original_bout = int(
                bout_id.split("_")[0]
            )
        except ValueError:
            continue

        records.append({
            "participant": participant,
            "round": round_id,
            "original_bout": original_bout,
            "angle": angle,
        })

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError(
            "No valid observations found."
        )

    # --------------------------------------------
    # Remove invalid angles
    # --------------------------------------------

    df = df[
        np.isfinite(df["angle"])
        & (df["angle"] >= 0)
        & (df["angle"] < 180)
    ].copy()

    if df.empty:
        raise ValueError(
            "No valid approach angles found."
        )

    # --------------------------------------------
    # Calculate bout position within each round
    # --------------------------------------------

    bout_table = (
        df[
            ["participant", "round", "original_bout"]
        ]
        .drop_duplicates()
        .sort_values(
            ["participant", "round", "original_bout"]
        )
    )

    bout_table["bout_position"] = (
        bout_table.groupby(
            ["participant", "round"]
        ).cumcount() + 1
    )

    df = df.merge(
        bout_table,
        on=[
            "participant",
            "round",
            "original_bout",
        ],
        how="left",
    )

    max_bout = int(
        df["bout_position"].max()
    )

    print(
        f"Maximum number of bouts: {max_bout}"
    )

    # --------------------------------------------
    # Attack-angle categories
    # --------------------------------------------

    categories = [
        ("Front attack", 0, 60, "#0072B2"),
        ("Side attack", 60, 120, "#D55E00"),
        ("Back attack", 120, 180, "#009E73"),
    ]

    df["attack_category"] = pd.cut(
        df["angle"],
        bins=[0, 60, 120, 180],
        labels=[
            "Front attack",
            "Side attack",
            "Back attack",
        ],
        right=False,
    )

    bout_bins = np.arange(
        0.5,
        max_bout + 1.5,
        1,
    )

    bout_ticks = np.arange(
        1,
        max_bout + 1,
    )

    total_attacks = len(df)

    # ============================================
    # PLOT 1: BOUT POSITION BY ATTACK CATEGORY
    # PROPORTION WITHIN EACH CATEGORY
    # ============================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
        sharey=True,
    )

    for ax, (
        category_name,
        lower,
        upper,
        color,
    ) in zip(axes, categories):

        subset = df[
            df["attack_category"] == category_name
        ]

        values = subset["bout_position"]

        if density and len(values):
            weights = (
                np.ones(len(values)) / len(values)
            )
        else:
            weights = None

        ax.hist(
            values,
            bins=bout_bins,
            weights=weights,
            color=color,
            edgecolor="black",
            alpha=0.8,
            rwidth=0.85,
        )

        ax.set_title(
            f"{category_name}\n(n={len(values)})"
        )

        ax.set_xlabel(
            "Bout number within round"
        )

        ax.set_xticks(bout_ticks)

        ax.grid(
            axis="y",
            alpha=0.3,
        )

    axes[0].set_ylabel(
        "Proportion within attack category"
        if density
        else "Number of attacks"
    )

    fig.suptitle(
        "Attack distribution across bout positions "
        "(normalized within each category)",
        fontsize=15,
    )

    plt.tight_layout()
    plt.show()

    # ============================================
    # PLOT 2: BOUT POSITION BY ATTACK CATEGORY
    # DENSITY RELATIVE TO ALL ATTACKS
    # ============================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
        sharey=True,
    )

    for ax, (
            category_name,
            lower,
            upper,
            color,
    ) in zip(axes, categories):

        subset = df[
            df["attack_category"] == category_name
            ]

        values = subset["bout_position"]

        # Density relative to ALL attacks
        weights = (
            np.ones(len(values)) / total_attacks
            if density
            else None
        )

        ax.hist(
            values,
            bins=bout_bins,
            weights=weights,
            color=color,
            edgecolor="black",
            alpha=0.8,
            rwidth=0.85,
        )

        # Unique participants per bout position
        participant_counts = (
            subset.groupby("bout_position")["participant"]
            .nunique()
            .reindex(bout_ticks, fill_value=0)
        )

        # Annotate above bars
        for bout, n_participants in participant_counts.items():

            if n_participants == 0:
                continue

            bar_height = (
                len(subset[subset["bout_position"] == bout])
                / total_attacks
                if density
                else len(subset[subset["bout_position"] == bout])
            )

            ax.annotate(
                f"n={n_participants}",
                xy=(bout, bar_height),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_title(
            f"{category_name}\n(n={len(values)})"
        )

        ax.set_xlabel("Bout number within round")

        ax.set_xticks(bout_ticks)

        ax.grid(
            axis="y",
            alpha=0.3,
        )

    axes[0].set_ylabel(
        "Density across all attacks"
        if density
        else "Number of attacks"
    )

    fig.suptitle(
        "Attack distribution across bout positions "
        "(density relative to all attack categories)",
        fontsize=15,
    )

    plt.tight_layout()
    plt.show()

    # ============================================
    # PLOT 3: APPROACH-ANGLE HISTOGRAMS BY BOUT
    # ============================================

    n_cols = min(5, max_bout)

    n_rows = int(
        np.ceil(max_bout / n_cols)
    )

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    angle_bins = np.linspace(
        0,
        180,
        bins + 1,
    )

    for bout in range(1, max_bout + 1):

        row = (bout - 1) // n_cols
        col = (bout - 1) % n_cols

        ax = axes[row, col]

        subset = df[
            df["bout_position"] == bout
        ]

        values = subset["angle"].values

        ax.hist(
            values,
            bins=angle_bins,
            color="#56B4E9",
            edgecolor="black",
            alpha=0.8,
            density=density,
        )

        ax.axvline(
            60,
            color="#D55E00",
            linestyle="--",
            linewidth=1.5,
        )

        ax.axvline(
            120,
            color="#009E73",
            linestyle="--",
            linewidth=1.5,
        )

        ax.set_title(
            f"Bout {bout} (n={len(values)})"
        )

        ax.set_xlim(0, 180)

        ax.set_xlabel(
            "Initial approach angle (degrees)"
        )

        ax.set_ylabel(
            "Probability density"
            if density
            else "Count"
        )

        ax.grid(
            axis="y",
            alpha=0.3,
        )

    # Hide unused subplot axes
    for i in range(max_bout, n_rows * n_cols):

        row = i // n_cols
        col = i % n_cols

        axes[row, col].set_visible(False)

    fig.suptitle(
        "Initial approach-angle distribution by bout position",
        fontsize=15,
    )

    plt.tight_layout()
    plt.show()

    return df



def plot_approach_angle_by_bout_hdf5(
    output_hdf5_file='../database/bout_info_with_glued_bouts-aut_fnt1.h5',
    exclude=("6095799011", "2868834012", "9699700731", "3125015070"),
    density=False,
    bins=18,
    max_bout_to_plot=None,
):
    """
    Reads evasion data directly from HDF5.

    Generates five plots:

    1. Bout position by attack category, normalized within category.
    2. Bout position by attack category, normalized across all attacks.
    3. Initial approach-angle distributions by bout position.
    4. Attack-category distributions by bout position (three bars).
    5. Attack-category proportions within each bout position.

    max_bout_to_plot:
        Maximum bout position to display in plots 3, 4 and 5.
        None means display all eligible bout positions.
    """

    import h5py
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    included_rounds = [
        "P1", "P2", "P1R1", "P1R2", "P1R3"
    ]

    records = []
    bout_records = []

    # ============================================
    # 1. READ HDF5
    # ============================================

    with h5py.File(
        output_hdf5_file,
        'r',
        libver='latest'
    ) as f:

        for participant in f.keys():

            if participant in exclude:
                continue

            for round_id in f[participant].keys():

                if round_id not in included_rounds:
                    continue

                for bout_id in f[participant][round_id].keys():

                    bg = f[participant][round_id][bout_id]

                    bc = bg["bout_characteristics"]
                    pc = bg["prey_characteristics"]
                    pred = bg["predator_characteristics"]
                    eq = bg["evasion_qualities"]

                    evasion_detected = int(
                        np.asarray(
                            bc["evasion_detected"][()]
                        ).ravel()[0]
                    )

                    if evasion_detected <= 0:
                        continue

                    excluded_bout = int(
                        np.asarray(
                            bc["excluded"][()]
                        ).ravel()[0]
                    )

                    if excluded_bout == 1:
                        continue

                    fnt_trends = np.asarray(
                        eq["fnt_according_to_trends"][()]
                    ).ravel()

                    manual_fountain = np.asarray(
                        pc["manual_fountain_detected"][()]
                    ).ravel()

                    if evasion_detected != len(fnt_trends):
                        continue

                    if evasion_detected != len(manual_fountain):
                        continue

                    try:
                        original_bout = int(
                            bout_id.split("_")[0]
                        )
                    except ValueError:
                        continue

                    bout_records.append({
                        "participant": participant,
                        "round": round_id,
                        "bout": bout_id,
                        "original_bout": original_bout,
                    })

                    attack_angle = np.asarray(
                        pred[
                            "predator_position_attack_angle"
                        ][()]
                    ).ravel()

                    if len(attack_angle) == 0:
                        initial_angle = np.nan
                    else:
                        initial_angle = attack_angle[0]

                    for evasion_idx in range(evasion_detected):

                        records.append({
                            "participant": participant,
                            "round": round_id,
                            "bout": bout_id,
                            "original_bout": original_bout,
                            "evasion": evasion_idx,
                            "angle": initial_angle,
                        })

    df = pd.DataFrame(records)
    bout_table = pd.DataFrame(bout_records)

    if df.empty or bout_table.empty:
        raise ValueError("No eligible HDF5 bouts found.")

    # ============================================
    # 2. CALCULATE BOUT POSITION
    # ============================================

    bout_table = (
        bout_table
        .drop_duplicates(
            ["participant", "round", "bout"]
        )
        .sort_values(
            ["participant", "round", "original_bout"]
        )
        .copy()
    )

    bout_table["bout_position"] = (
        bout_table.groupby(
            ["participant", "round"]
        ).cumcount() + 1
    )

    df = df.merge(
        bout_table[
            [
                "participant",
                "round",
                "bout",
                "original_bout",
                "bout_position",
            ]
        ],
        on=[
            "participant",
            "round",
            "bout",
            "original_bout",
        ],
        how="left",
    )

    # ============================================
    # 3. REMOVE INVALID ANGLES
    # ============================================

    n_before = len(df)

    df = df[
        np.isfinite(df["angle"])
        & (df["angle"] >= 0)
        & (df["angle"] < 180)
    ].copy()

    print("Eligible HDF5 evasions:", n_before)
    print("Valid-angle evasions:", len(df))
    print("Invalid-angle evasions:", n_before - len(df))
    print("Eligible HDF5 bouts:", len(bout_table))
    print("Unique bouts with valid angles:", df["bout"].nunique())

    if df.empty:
        raise ValueError("No valid approach angles found.")

    # ============================================
    # 4. DETERMINE BOUT RANGE
    # ============================================

    max_bout = int(bout_table["bout_position"].max())

    if max_bout_to_plot is None:
        max_bout_to_plot = max_bout
    else:
        max_bout_to_plot = min(
            int(max_bout_to_plot),
            max_bout
        )

    if max_bout_to_plot < 1:
        raise ValueError("max_bout_to_plot must be at least 1.")

    print(f"Maximum eligible bout number: {max_bout}")
    print(f"Maximum bout number plotted: {max_bout_to_plot}")

    # Keep all data for plots 1 and 2.
    # Restrict plots 3, 4 and 5 to the selected bout range.
    plot_df = df[
        df["bout_position"] <= max_bout_to_plot
    ].copy()

    # ============================================
    # 5. ATTACK ANGLE CATEGORIES
    # ============================================

    categories = [
        ("Front attack", 0, 60, "#0072B2"),
        ("Side attack", 60, 120, "#D55E00"),
        ("Back attack", 120, 180, "#009E73"),
    ]

    category_names = [
        category[0] for category in categories
    ]

    colors = [
        category[3] for category in categories
    ]

    df["attack_category"] = pd.cut(
        df["angle"],
        bins=[0, 60, 120, 180],
        labels=category_names,
        right=False,
    )

    plot_df["attack_category"] = pd.cut(
        plot_df["angle"],
        bins=[0, 60, 120, 180],
        labels=category_names,
        right=False,
    )

    bout_bins = np.arange(
        0.5,
        max_bout + 1.5,
        1,
    )

    bout_ticks = np.arange(
        1,
        max_bout + 1,
    )

    plot_bout_ticks = np.arange(
        1,
        max_bout_to_plot + 1,
    )

    total_attacks = len(df)

    # ============================================
    # PLOT 1:
    # BOUT POSITION BY ATTACK CATEGORY
    # NORMALIZED WITHIN CATEGORY
    # ============================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
        sharey=True,
    )

    for ax, (
        category_name,
        lower,
        upper,
        color,
    ) in zip(axes, categories):

        subset = df[
            df["attack_category"] == category_name
        ]

        values = subset["bout_position"]

        weights = (
            np.ones(len(values)) / len(values)
            if density and len(values)
            else None
        )

        ax.hist(
            values,
            bins=bout_bins,
            weights=weights,
            color=color,
            edgecolor="black",
            alpha=0.8,
            rwidth=0.85,
        )

        ax.set_title(
            f"{category_name}\n(n={len(values)})"
        )

        ax.set_xlabel("Bout number within round")
        ax.set_xticks(bout_ticks)
        ax.tick_params(axis="x", labelrotation=90)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel(
        "Proportion within attack category"
        if density
        else "Number of attacks"
    )

    fig.suptitle(
        "Attack distribution across bout positions "
        "(normalized within each category)",
        fontsize=15,
    )

    plt.tight_layout()
    plt.show()

    # ============================================
    # PLOT 2:
    # BOUT POSITION BY ATTACK CATEGORY
    # DENSITY RELATIVE TO ALL ATTACKS
    # ============================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
        sharey=True,
    )

    for ax, (
        category_name,
        lower,
        upper,
        color,
    ) in zip(axes, categories):

        subset = df[
            df["attack_category"] == category_name
        ]

        values = subset["bout_position"]

        weights = (
            np.ones(len(values)) / total_attacks
            if density
            else None
        )

        ax.hist(
            values,
            bins=bout_bins,
            weights=weights,
            color=color,
            edgecolor="black",
            alpha=0.8,
            rwidth=0.85,
        )

        ax.set_title(
            f"{category_name}\n(n={len(values)})"
        )

        ax.set_xlabel("Bout number within round")
        ax.set_xticks(bout_ticks)
        ax.tick_params(axis="x", labelrotation=90)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel(
        "Density across all attacks"
        if density
        else "Number of attacks"
    )

    fig.suptitle(
        "Attack distribution across bout positions "
        "(density relative to all attack categories)",
        fontsize=15,
    )

    plt.tight_layout()
    plt.show()

    # ============================================
    # PLOT 3:
    # APPROACH-ANGLE HISTOGRAMS BY BOUT
    # ============================================

    n_cols = min(5, max_bout_to_plot)

    n_rows = int(
        np.ceil(max_bout_to_plot / n_cols)
    )

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    angle_bins = np.linspace(
        0,
        180,
        bins + 1,
    )

    for bout in range(1, max_bout_to_plot + 1):

        row = (bout - 1) // n_cols
        col = (bout - 1) % n_cols

        ax = axes[row, col]

        subset = plot_df[
            plot_df["bout_position"] == bout
        ]

        values = subset["angle"].values

        ax.hist(
            values,
            bins=angle_bins,
            color="#56B4E9",
            edgecolor="black",
            alpha=0.8,
            density=density,
        )

        ax.axvspan(
            0, 60,
            color="#0072B2",
            alpha=0.08,
        )

        ax.axvspan(
            60, 120,
            color="#D55E00",
            alpha=0.08,
        )

        ax.axvspan(
            120, 180,
            color="#009E73",
            alpha=0.08,
        )

        ax.axvline(
            60,
            color="#D55E00",
            linestyle="--",
            linewidth=1.5,
        )

        ax.axvline(
            120,
            color="#009E73",
            linestyle="--",
            linewidth=1.5,
        )

        ax.set_title(
            f"Bout {bout} (n={len(values)})",
            pad=10,
        )

        ax.set_xlim(0, 180)
        ax.set_xlabel("Initial approach angle (degrees)")
        ax.set_ylabel(
            "Probability density" if density else "Count"
        )

        ax.grid(axis="y", alpha=0.3)

    for i in range(max_bout_to_plot, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].set_visible(False)

    fig.suptitle(
        "Initial approach-angle distribution by bout position",
        fontsize=16,
        y=1.02,
    )

    fig.legend(
        handles=[
            plt.Rectangle(
                (0, 0), 1, 1,
                color=color,
                alpha=0.35,
                label=f"{name} ({lower}–{upper}°)",
            )
            for name, lower, upper, color in categories
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()

    # ============================================
    # PLOT 4:
    # THREE ATTACK-CATEGORY BARS PER BOUT
    # ============================================

    category_counts = (
        plot_df
        .groupby(
            ["bout_position", "attack_category"],
            observed=False,
        )
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=plot_bout_ticks,
            columns=category_names,
            fill_value=0,
        )
    )

    # Normalize within each bout if density=True
    if density:
        category_values = category_counts.div(
            category_counts.sum(axis=1).replace(0, np.nan),
            axis=0,
        ).fillna(0)
    else:
        category_values = category_counts

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        sharey=True,
        squeeze=False,
    )

    x = np.arange(3)
    bar_width = 0.7

    for bout in range(1, max_bout_to_plot + 1):

        row = (bout - 1) // n_cols
        col = (bout - 1) % n_cols

        ax = axes[row, col]

        values = category_values.loc[bout].values

        ax.bar(
            x,
            values,
            width=bar_width,
            color=colors,
            edgecolor="black",
            alpha=0.8,
        )

        ax.set_title(
            f"Bout {bout} (n={int(category_counts.loc[bout].sum())})",
            pad=10,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            ["Front", "Side", "Back"],
            rotation=45,
            ha="right",
        )

        ax.set_ylabel(
            "Proportion within bout" if density else "Number of attacks"
        )

        ax.grid(axis="y", alpha=0.3)

    for i in range(max_bout_to_plot, n_rows * n_cols):
        axes[i // n_cols, i % n_cols].set_visible(False)

    fig.suptitle(
        "Attack-category distribution within each bout position",
        fontsize=16,
        y=1.02,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    # ============================================
    # PLOT 5:
    # CATEGORY PROPORTION BY BOUT POSITION
    # NORMALIZED WITHIN EACH BOUT
    # ============================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
        sharey=True,
    )

    for ax, (
        category_name,
        lower,
        upper,
        color,
    ) in zip(axes, categories):

        values = category_values[category_name].values

        ax.bar(
            plot_bout_ticks,
            values,
            width=0.8,
            color=color,
            edgecolor="black",
            alpha=0.8,
        )

        category_total = int(
            category_counts[category_name].sum()
        )

        ax.set_title(
            f"{category_name}\n(n={category_total})"
        )

        ax.set_xlabel("Bout number within round")
        ax.set_xticks(plot_bout_ticks)
        ax.tick_params(axis="x", labelrotation=90)

        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel(
        "Proportion of attacks within bout"
    )

    fig.suptitle(
        "Attack-category proportions across bout positions "
        "(normalized within each bout)",
        fontsize=15,
    )

    plt.tight_layout()
    plt.show()

    return df
