from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import numpy as np
from notebook_scripts.dataset import build_dataset
from notebook_scripts.wavelets import wavelet_transform


def split_data(X_cwt, Y, ids, train_prop=0.8, random_state=42):
    X_cwt = np.asarray(X_cwt, dtype=float)
    Y = np.asarray(Y, dtype=int)
    ids = np.asarray(ids, dtype=str)

    # IDs look like "experiment; round; bout; evasion_index".
    # Group all evasions belonging to the same bout.
    groups = np.array([
        ";".join(identifier.split(";")[:-1]).strip()
        for identifier in ids
    ])

    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=train_prop,
        random_state=random_state
    )
    train_idx, remaining_idx = next(
        splitter.split(X_cwt, Y, groups)
    )

    # Split the remaining groups equally into validation and test.
    remaining_groups = groups[remaining_idx]
    remaining_y = Y[remaining_idx]

    splitter2 = GroupShuffleSplit(
        n_splits=1,
        train_size=0.5,
        random_state=random_state
    )
    val_rel, test_rel = next(
        splitter2.split(
            X_cwt[remaining_idx],
            remaining_y,
            remaining_groups
        )
    )

    val_idx = remaining_idx[val_rel]
    test_idx = remaining_idx[test_rel]

    return (
        X_cwt[train_idx], Y[train_idx], ids[train_idx], train_idx,
        X_cwt[val_idx], Y[val_idx], ids[val_idx], val_idx,
        X_cwt[test_idx], Y[test_idx], ids[test_idx], test_idx
    )


def standardize_data(X_train, X_val, X_test):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled, X_val_scaled, X_test_scaled


def get_wavelet_dataset(
    window_relative_to="mid",
    window_before=10,
    window_after=10,
    include_predator_metrics=False,
    wavelet="mexh",
    exclude=("6095799011", "2868834012"),
    return_orig=False,
    add_max_min_metrics=False,
    include_only_dist_to_COM=False,
    only_circularity=False,
    check_nans=True,
    n_freqs=10,
    starting_period=0.5,
    end_period=5.,
    predator_only=False,
    use_cwt=True,
    include_acceleration=False,
    include_straightness=False,
    exclude_SH_rounds=False,
    extract_straightness=True,
):

    print("Building dataset...")

    result = build_dataset(
        window_relative_to=window_relative_to,
        window_before=window_before,
        window_after=window_after,
        include_predator_metrics=include_predator_metrics,
        include_only_dist_to_COM=include_only_dist_to_COM,
        only_circularity=only_circularity,
        exclude=exclude,
        predator_only=predator_only,
        include_acceleration=include_acceleration,
        include_straightness=include_straightness,
        exclude_SH_rounds=exclude_SH_rounds,
        extract_straightness=extract_straightness,
    )

    (
        X,
        Y,
        fss,
        ids,
        max_circs,
        min_pols,
        straightness_values,
        evasion_start_offsets
    ) = result

    # --------------------------------------------------
    # CWT or original temporal signals
    # --------------------------------------------------

    if use_cwt:

        print("Wavelet transforming...")

        X_processed, Y = wavelet_transform(
            X,
            Y,
            fss,
            wavelet=wavelet,
            n_freqs=n_freqs,
            starting_period=starting_period,
            end_period=end_period
        )

    else:

        print("Skipping wavelet transformation...")

        X_processed = np.array([
            np.concatenate([
                np.asarray(signal).ravel()
                for signal in sample
            ])
            for sample in X
        ])

    # --------------------------------------------------
    # Add maximum and minimum metrics
    # --------------------------------------------------

    if add_max_min_metrics:

        X_processed = np.column_stack(
            (
                X_processed,
                max_circs,
                min_pols
            )
        )

    # --------------------------------------------------
    # Add straightness
    # --------------------------------------------------

    if include_straightness:

        X_processed = np.column_stack(
            (
                X_processed,
                straightness_values
            )
        )

    # --------------------------------------------------
    # Remove invalid samples
    # --------------------------------------------------

    if check_nans:

        valid = np.isfinite(X_processed).all(axis=1)

        X_processed = X_processed[valid]

        Y = np.asarray(Y)[valid]

        ids = np.asarray(ids)[valid]

        X = np.asarray(X, dtype=object)[valid]

        straightness_values = np.asarray(straightness_values)[valid]

        evasion_start_offsets = np.asarray(evasion_start_offsets)[valid]

    print(
        f"After removing NaNs: {X_processed.shape}, {np.asarray(Y).shape}"
    )

    # --------------------------------------------------
    # Split data
    # --------------------------------------------------

    print("Splitting data...")

    (
        X_train,
        Y_train,
        ids_train,
        sorting_train,

        X_val,
        Y_val,
        ids_val,
        sorting_val,

        X_test,
        Y_test,
        ids_test,
        sorting_test

    ) = split_data(
        X_processed,
        Y,
        ids
    )

    straightness_train = np.asarray(straightness_values)[sorting_train]
    straightness_val = np.asarray(straightness_values)[sorting_val]
    straightness_test = np.asarray(straightness_values)[sorting_test]

    evasion_start_offsets_train = np.asarray(evasion_start_offsets)[sorting_train]
    evasion_start_offsets_val = np.asarray(evasion_start_offsets)[sorting_val]
    evasion_start_offsets_test = np.asarray(evasion_start_offsets)[sorting_test]

    if return_orig:
        return (
            X_train, Y_train, ids_train, sorting_train,
            X_val, Y_val, ids_val, sorting_val,
            X_test, Y_test, ids_test, sorting_test,
            X,
            straightness_train, straightness_val, straightness_test,
            evasion_start_offsets_train, evasion_start_offsets_val, evasion_start_offsets_test
        )

    return (
        X_train, Y_train, ids_train, sorting_train,
        X_val, Y_val, ids_val, sorting_val,
        X_test, Y_test, ids_test, sorting_test
    )
