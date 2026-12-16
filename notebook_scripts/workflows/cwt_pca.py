from sklearn.cluster import KMeans
from notebook_scripts.preprocessing import get_wavelet_dataset, standardize_data
from notebook_scripts.dimensionality_reduction import perform_PCA
from notebook_scripts.visualization import plot_PCA_scree, plot_PC_scatter_grid
from notebook_scripts.classification import build_SVM
import matplotlib.pyplot as plt


def run_CWT_PCA_SVM_workflow(
    n_components=6,
    window_relative_to="mid",
    window_before=10,
    window_after=10,
    include_predator_metrics=False,
    add_max_min_metrics=False,
    include_only_dist_to_COM=False,
    only_circularity=False,
    n_freqs=10,
    starting_period=0.5,
    end_period=5.,
    kernels=("linear", "poly", "rbf"),
    wavelet="mexh",
    exclude=("6095799011", "2868834012"),
    predator_only=False,
    use_cwt=True,
    include_acceleration=False,
    include_straightness=False,
):

    # --------------------------------------------------
    # 1. Build dataset
    # --------------------------------------------------

    (
        X_train, Y_train, ids_train, sorting_train,
        X_val, Y_val, ids_val, sorting_val,
        X_test, Y_test, ids_test, sorting_test
    ) = get_wavelet_dataset(

        window_relative_to=window_relative_to,
        window_before=window_before,
        window_after=window_after,

        include_predator_metrics=include_predator_metrics,
        add_max_min_metrics=add_max_min_metrics,
        include_only_dist_to_COM=include_only_dist_to_COM,
        only_circularity=only_circularity,

        n_freqs=n_freqs,
        starting_period=starting_period,
        end_period=end_period,

        wavelet=wavelet,
        exclude=exclude,

        predator_only=predator_only,

        use_cwt=use_cwt,
        include_acceleration=include_acceleration,
        include_straightness=include_straightness,
    )

    # --------------------------------------------------
    # 2. Standardize
    # --------------------------------------------------

    print("Standardizing data...")

    X_train_scaled, X_val_scaled, X_test_scaled = standardize_data(
        X_train,
        X_val,
        X_test
    )

    # --------------------------------------------------
    # 3. PCA
    # --------------------------------------------------

    print("Performing PCA...")

    plot_PCA_scree(X_train_scaled)

    X_train_pc, X_val_pc, X_test_pc = perform_PCA(
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        n_components=n_components
    )

    # --------------------------------------------------
    # 4. Plot PCA
    # --------------------------------------------------

    if n_components >= 3:

        plot_PC_scatter_grid(
            X_train_pc,
            Y_train
        )

    # --------------------------------------------------
    # 5. SVM
    # --------------------------------------------------

    print("Building SVM...")

    build_SVM(
        X_train_pc,
        Y_train,
        X_val_pc,
        Y_val,
        kernels=kernels
    )


def run_CWT_PCA_Kmeans_workflow(
    n_components=6,
    window_relative_to="mid",
    window_before=10,
    window_after=10,
    include_predator_metrics=False,
    add_max_min_metrics=False,
    include_only_dist_to_COM=False,
    only_circularity=False,
    n_freqs=10,
    starting_period=0.5,
    end_period=5.,
    use_first_2_pcs=False,
    n_clusters=2,
    validate=False,
    wavelet="mexh",
    exclude=("6095799011", "2868834012"),
    predator_only=False,
    use_cwt=True,
    include_acceleration=False,
    include_straightness=False,
):

    # --------------------------------------------------
    # 1. Build dataset
    # --------------------------------------------------

    (
        X_train, Y_train, ids_train, sorting_train,
        X_val, Y_val, ids_val, sorting_val,
        X_test, Y_test, ids_test, sorting_test
    ) = get_wavelet_dataset(

        window_relative_to=window_relative_to,
        window_before=window_before,
        window_after=window_after,

        include_predator_metrics=include_predator_metrics,
        add_max_min_metrics=add_max_min_metrics,
        include_only_dist_to_COM=include_only_dist_to_COM,
        only_circularity=only_circularity,

        n_freqs=n_freqs,
        starting_period=starting_period,
        end_period=end_period,

        wavelet=wavelet,
        exclude=exclude,

        predator_only=predator_only,

        use_cwt=use_cwt,
        include_acceleration=include_acceleration,
        include_straightness=include_straightness,
    )

    # --------------------------------------------------
    # 2. Standardize
    # --------------------------------------------------

    print("Standardizing data...")

    X_train_scaled, X_val_scaled, X_test_scaled = standardize_data(
        X_train,
        X_val,
        X_test
    )

    # --------------------------------------------------
    # 3. PCA
    # --------------------------------------------------

    print("Performing PCA...")

    plot_PCA_scree(X_train_scaled)

    X_train_pc, X_val_pc, X_test_pc = perform_PCA(
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        n_components=n_components
    )

    # --------------------------------------------------
    # 4. PCA visualization
    # --------------------------------------------------

    if n_components >= 3:

        plot_PC_scatter_grid(
            X_train_pc,
            Y_train
        )

    # --------------------------------------------------
    # 5. Select PCA dimensions
    # --------------------------------------------------

    if use_first_2_pcs:

        X_train_pc = X_train_pc[:, [0, 1]]
        X_val_pc = X_val_pc[:, [0, 1]]
        X_test_pc = X_test_pc[:, [0, 1]]

    # --------------------------------------------------
    # 6. K-means
    # --------------------------------------------------

    print("Performing K-means...")

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=3,
        n_init="auto"
    ).fit(X_train_pc)

    centers = kmeans.cluster_centers_

    # --------------------------------------------------
    # 7. Plot K-means
    # --------------------------------------------------

    if use_first_2_pcs:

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
                    boxstyle="circle,pad=0.3"
                )
            )

        plt.scatter(
            X_train_pc[:, 0],
            X_train_pc[:, 1],
            c=kmeans.labels_
        )

        plt.title("PCA + K-means")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.show()

    # --------------------------------------------------
    # 8. Validation
    # --------------------------------------------------

    if validate:

        y_hat_val = kmeans.predict(X_val_pc)

        return (
            kmeans.labels_,
            Y_train,
            y_hat_val,
            Y_val
        )

    return (
        kmeans.labels_,
        Y_train
    )
