from sklearn.cluster import KMeans
from notebook_scripts.preprocessing import get_wavelet_dataset
import matplotlib.pyplot as plt
import umap
import mplcursors
import numpy as np


def run_CWT_UMAP_workflow(
    wavelet="mexh",
    exclude=("6095799011", "2868834012"),
    window_before=10,
    window_after=10,
    n_neighbours=15,
    run_kmeans=True,
    n_clusters=2,
    include_predator_metrics=False,
    add_max_min_metrics=False,
    include_only_dist_to_COM=False,
    only_circularity=False,
    n_freqs=10,
    starting_period=0.5,
    end_period=10.,
    validate=False,
    print_ids=True,
    predator_only=False,
    color_labels=None,
    n_umap_components=2,
    use_cwt=True,
    include_acceleration=False,
    include_straightness=False,
    exclude_SH_rounds=False,
    return_straightness=False,
    return_evasion_start_offsets=False,
    use_all_data=False,
    return_umap=False,
):

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    (
        X_train, Y_train, ids_train, sorting_train,
        X_val, Y_val, ids_val, sorting_val,
        X_test, Y_test, ids_test, sorting_test,
        X,
        straightness_train, straightness_val, straightness_test,
        evasion_start_offsets_train,
        evasion_start_offsets_val,
        evasion_start_offsets_test,
    ) = get_wavelet_dataset(

        exclude=exclude,
        exclude_SH_rounds=exclude_SH_rounds,
        window_before=window_before,
        window_after=window_after,

        include_predator_metrics=include_predator_metrics,
        add_max_min_metrics=add_max_min_metrics,
        include_only_dist_to_COM=include_only_dist_to_COM,
        only_circularity=only_circularity,

        wavelet=wavelet,
        return_orig=True,

        n_freqs=n_freqs,
        starting_period=starting_period,
        end_period=end_period,

        predator_only=predator_only,

        use_cwt=use_cwt,
        include_acceleration=include_acceleration,
        include_straightness=include_straightness,
    )

    # --------------------------------------------------
    # Select data for UMAP and K-means
    # --------------------------------------------------

    if use_all_data:

        print("Using training + validation + test data")

        X_umap_input = np.concatenate(
            [X_train, X_val, X_test],
            axis=0,
        )

        ids_umap = np.concatenate(
            [ids_train, ids_val, ids_test],
            axis=0,
        )

        Y_umap = np.concatenate(
            [Y_train, Y_val, Y_test],
            axis=0,
        )

        sorting_umap = np.concatenate(
            [sorting_train, sorting_val, sorting_test],
            axis=0,
        )

        if return_straightness:

            straightness_umap = np.concatenate(
                [
                    straightness_train,
                    straightness_val,
                    straightness_test,
                ],
                axis=0,
            )

        if return_evasion_start_offsets:

            offsets_umap = np.concatenate(
                [
                    evasion_start_offsets_train,
                    evasion_start_offsets_val,
                    evasion_start_offsets_test,
                ],
                axis=0,
            )

    else:

        print("Using training data only")

        X_umap_input = X_train
        ids_umap = ids_train
        Y_umap = Y_train
        sorting_umap = sorting_train

        if return_straightness:
            straightness_umap = straightness_train

        if return_evasion_start_offsets:
            offsets_umap = evasion_start_offsets_train

    # --------------------------------------------------
    # Fit UMAP
    # --------------------------------------------------

    mapper = umap.UMAP(
        n_neighbors=n_neighbours,
        random_state=0,
        n_jobs=1,
        n_components=n_umap_components,
    ).fit(X_umap_input)

    X_umap = mapper.transform(X_umap_input)

    print("UMAP shape:", X_umap.shape)

    # --------------------------------------------------
    # Colour by manual labels or external labels
    # --------------------------------------------------

    if color_labels is None:

        labels_to_color = Y_umap

        colors = [
            {0: "orange", 1: "blue"}[int(label)]
            for label in labels_to_color
        ]

        X_plot = X_umap
        ids_plot = ids_umap

    else:

        labels_to_color = color_labels.reindex(ids_umap)

        missing = labels_to_color.isna()

        if missing.any():
            print(
                f"{missing.sum()} UMAP samples have no matching labels."
            )

        valid = ~missing

        X_plot = X_umap[valid]
        ids_plot = ids_umap[valid]

        labels_to_color = labels_to_color[valid].to_numpy()

        colors = [
            {0: "orange", 1: "blue"}[int(label)]
            for label in labels_to_color
        ]

    # --------------------------------------------------
    # UMAP plot
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 7))

    scatter = ax.scatter(
        X_plot[:, 0],
        X_plot[:, 1],
        c=colors,
        s=20,
        alpha=0.8,
    )

    ax.set_title(
        "UMAP — hover over a point to see its evasion ID"
    )

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")

    cursor = mplcursors.cursor(scatter, hover=True)

    @cursor.connect("add")
    def on_add(sel):

        idx = sel.index

        sel.annotation.set_text(
            str(ids_plot[idx])
        )

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # K-means
    # --------------------------------------------------

    if run_kmeans:

        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=3,
            n_init="auto",
        ).fit(X_umap)

        centers = kmeans.cluster_centers_

        plt.figure(figsize=(10, 7))

        plt.scatter(
            X_umap[:, 0],
            X_umap[:, 1],
            c=kmeans.labels_,
        )

        for i, (x, y) in enumerate(centers):

            plt.text(
                x, y, str(i),
                fontsize=14,
                fontweight="bold",
                color="white",
                ha="center",
                va="center",
                bbox=dict(
                    facecolor="black",
                    edgecolor="none",
                    boxstyle="circle,pad=0.3",
                ),
            )

        plt.title("K-means")
        plt.show()

        if print_ids:

            print(ids_umap[kmeans.labels_ == 1])

            print("------------------------------------------")

        # --------------------------------------------------
        # Return results
        # --------------------------------------------------

        if use_all_data:

            result = (
                kmeans.labels_,
                Y_umap,
                sorting_umap,
                X,
                ids_umap,
            )

            if return_straightness:
                result += (straightness_umap,)

            if return_evasion_start_offsets:
                result += (offsets_umap,)

        else:

            if validate:

                X_val_umap = mapper.transform(X_val)

                Y_hat_val = kmeans.predict(X_val_umap)

                result = (
                    kmeans.labels_,
                    Y_train,
                    sorting_train,
                    X,
                    ids_train,
                    Y_hat_val,
                    Y_val,
                    sorting_val,
                    ids_val,
                )

                if return_straightness:
                    result += (
                        straightness_train,
                        straightness_val,
                    )

                if return_evasion_start_offsets:
                    result += (
                        evasion_start_offsets_train,
                        evasion_start_offsets_val,
                    )

            else:

                result = (
                    kmeans.labels_,
                    Y_train,
                    sorting_train,
                    X,
                    ids_train,
                )

                if return_straightness:
                    result += (straightness_train,)

                if return_evasion_start_offsets:
                    result += (evasion_start_offsets_train,)
        if return_umap:
            result += (X_umap,)
        return result

    else:

        # UMAP only, without K-means

        result = (
            X_umap,
            Y_umap,
            sorting_umap,
            X,
            ids_umap,
        )

        if return_straightness:
            result += (straightness_umap,)

        if return_evasion_start_offsets:
            result += (offsets_umap,)

        return result
