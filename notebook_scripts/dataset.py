import h5py
from typing import List
import numpy as np


def sort_SH_bout_keys(keys:  List) -> List:
    keys.sort(key=lambda x: int(x.split('_')[0]))
    if 'SH' == keys[0].split('_')[-1]:
        keys.sort(key=lambda x: int(x.split('_')[1]))
    return keys


def build_dataset(
    output_hdf5_file='../database/bout_info_with_glued_bouts-aut_fnt1.h5',
    window_relative_to="mid",
    window_before=10,
    window_after=10,
    include_predator_metrics=False,
    include_only_dist_to_COM=False,
    only_circularity=False,
    exclude=("6095799011", "2868834012"),
    predator_only=False,
    include_acceleration=False,
    include_straightness=False,
    exclude_SH_rounds=False,
    extract_straightness=True,
):
    X = []
    Y = []
    fss = []
    ids = []
    max_circs = []
    min_pols = []
    straightness_values = []
    evasion_start_offsets = []

    with h5py.File(output_hdf5_file, 'r', libver='latest') as f:

        for exp in f.keys():

            if exp in exclude:
                continue

            for roundID in f[exp].keys():
                if exclude_SH_rounds and "SH" in str(roundID):
                    continue

                for bout in sort_SH_bout_keys(
                    list(f[exp][roundID].keys())
                ):

                    bout_group = f[exp][roundID][bout]

                    bout_characteristics_group = bout_group[
                        "bout_characteristics"
                    ]

                    prey_characteristics_group = bout_group[
                        "prey_characteristics"
                    ]

                    predator_characteristics_group = bout_group[
                        "predator_characteristics"
                    ]

                    evasion_qualities_group = bout_group[
                        "evasion_qualities"
                    ]

                    evasion_detected = int(
                        bout_characteristics_group[
                            'evasion_detected'
                        ][()]
                    )

                    if evasion_detected <= 0:
                        continue

                    fnt_trends = evasion_qualities_group[
                        'fnt_according_to_trends'
                    ][()]

                    if (
                        evasion_detected != len(fnt_trends)
                        or bout_characteristics_group['excluded'][()] == 1
                    ):
                        continue

                    bout_identifier = f"{exp}; {roundID}; {bout}"

                    manual_fountain = prey_characteristics_group[
                        'manual_fountain_detected'
                    ][()]

                    if evasion_detected != len(manual_fountain):
                        continue

                    # Retrieve straightness independently of whether it is used as a feature.
                    straightness = None

                    if extract_straightness or include_straightness:

                        straightness_key = (
                            'predator_attack_straightness_evasion'
                        )

                        if straightness_key not in predator_characteristics_group:
                            raise KeyError(
                                f"Missing straightness dataset in {bout_identifier}"
                            )

                        straightness = np.asarray(
                            predator_characteristics_group[straightness_key][()]
                        ).ravel()

                        if len(straightness) != len(manual_fountain):
                            raise ValueError(
                                f"Straightness length mismatch in {bout_identifier}: "
                                f"{len(straightness)} vs {len(manual_fountain)}"
                            )

                    # Retrieve predator speed for acceleration.
                    for i in range(len(manual_fountain)):

                        evasion_start = int(
                            bout_characteristics_group[
                                'evasion_start'
                            ][()][i]
                        )

                        evasion_end = int(
                            bout_characteristics_group[
                                'evasion_end'
                            ][()][i]
                        )

                        mid_evasion = int(
                            (evasion_start + evasion_end) / 2
                        )

                        if window_relative_to == "start":
                            ref_point = evasion_start
                        elif window_relative_to == "mid":
                            ref_point = mid_evasion
                        else:
                            ref_point = evasion_end

                        start = ref_point - window_before
                        end = ref_point + window_after

                        circularity = prey_characteristics_group[
                            'circularity'
                        ][()][start:end]

                        polarisation = prey_characteristics_group[
                            'polarisation'
                        ][()][start:end]

                        attack_angle = predator_characteristics_group[
                            'predator_position_attack_angle'
                        ][()][start:end]

                        distance_to_com = predator_characteristics_group[
                            'predator_distance_to_com'
                        ][()][start:end]

                        predator_speed = predator_characteristics_group[
                            'predator_speed'
                        ][()][start:end]

                        # Check temporal window lengths.
                        if len(circularity) != window_before + window_after:
                            continue

                        if len(polarisation) != window_before + window_after:
                            continue

                        if include_predator_metrics:

                            if (
                                len(attack_angle) != window_before + window_after
                                or len(distance_to_com) != window_before + window_after
                                or len(predator_speed) != window_before + window_after
                            ):
                                continue

                            no_nans_in_predator_metrics = (
                                np.all(np.isfinite(attack_angle))
                                and np.all(np.isfinite(distance_to_com))
                                and np.all(np.isfinite(predator_speed))
                            )

                            if not no_nans_in_predator_metrics:
                                continue

                            if predator_only:

                                sample = [
                                    attack_angle,
                                    distance_to_com,
                                    predator_speed
                                ]

                            elif include_only_dist_to_COM:

                                sample = [
                                    circularity,
                                    polarisation,
                                    distance_to_com
                                ]

                            else:

                                sample = [
                                    circularity,
                                    polarisation,
                                    attack_angle,
                                    distance_to_com,
                                    predator_speed
                                ]

                        elif only_circularity:

                            sample = [circularity]

                        else:

                            sample = [
                                circularity,
                                polarisation
                            ]

                        # Add acceleration as another temporal signal.
                        if include_acceleration:

                            if len(predator_speed) != window_before + window_after:
                                continue

                            if not np.all(np.isfinite(predator_speed)):
                                continue

                            acceleration = np.gradient(
                                predator_speed
                            )

                            sample.append(acceleration)

                        # Extract scalar straightness for this evasion.
                        if extract_straightness or include_straightness:

                            straightness_i = straightness[i]

                        else:

                            straightness_i = np.nan

                        X.append(sample)
                        evasion_start_offsets.append(evasion_start - start)

                        Y.append(
                            1 if manual_fountain[i] == 1 else 0
                        )

                        fss.append(
                            bout_characteristics_group[
                                'bout_framerate'
                            ][()]
                        )

                        ids.append(
                            f"{bout_identifier}; {i}"
                        )

                        max_circs.append(
                            evasion_qualities_group[
                                'fnt_max_circ'
                            ][()][i]
                        )

                        min_pols.append(
                            evasion_qualities_group[
                                'fnt_min_pol'
                            ][i]
                        )

                        straightness_values.append(straightness_i)

    return (
        X,
        Y,
        fss,
        ids,
        max_circs,
        min_pols,
        straightness_values,
        evasion_start_offsets
    )


def get_metrics_dict(kmeans_labels_decided,
                     ids_train,
                     output_hdf5_file='../database/bout_info_with_glued_bouts-aut_fnt1.h5',
                     ):

    metrics_dict = {
        'individual_success_frequency': [],
        'individual_fountain_count': [],
        'individual_nbouts': [],
        'individuals': [],
        'boutIDs': [],
        'fountain_round': [],
        'fountain_round_time': [],
        'fountain_timestamps_round': [],
    }

    # Each entry in ids_train corresponds to an evasion-level ID.
    ids_train = np.asarray(ids_train).astype(str)
    kmeans_labels_decided = np.asarray(kmeans_labels_decided).ravel()

    if len(ids_train) != len(kmeans_labels_decided):
        raise ValueError(
            f"Mismatch: {len(ids_train)} IDs but "
            f"{len(kmeans_labels_decided)} K-means labels."
        )

    with h5py.File(output_hdf5_file, 'r', libver='latest') as f:
        for exp in f.keys():
            for roundID in f[exp].keys():

                if roundID == 'SH' or roundID not in ['P1', 'P2', 'P1R1']:
                    continue

                round_identifier = f"{exp}; {roundID}"

                if not any(
                        round_identifier in identifier
                        for identifier in ids_train
                ):
                    continue

                metrics_dict['individuals'].append(f"{exp}_{roundID}")
                metrics_dict['boutIDs'].append([])

                fountain_round = [0]
                fountain_round_time = [0]
                fountain_timestamps_round = [0]

                evasion_count = 0

                for bout in sort_SH_bout_keys(
                        list(f[exp][roundID].keys())
                ):
                    bout_identifier = f"{exp}; {roundID}; {bout}"

                    bout_group = f[exp][roundID][bout]
                    bc = bout_group['bout_characteristics']

                    evasion_detected = int(bc['evasion_detected'][()])
                    evasion_count += evasion_detected

                    # Find every evasion-level ID belonging to this bout.
                    matching_indices = np.array([
                        i for i, identifier in enumerate(ids_train)
                        if bout_identifier in identifier
                    ], dtype=int)

                    if len(matching_indices) == 0:
                        continue

                    if evasion_detected <= 0:
                        continue

                    # Retrieve the original K-means labels.
                    fountain = kmeans_labels_decided[matching_indices].astype(int)

                    # Preserve the original excluded-bout behavior.
                    if int(bc['excluded'][()]) == 1:
                        fountain = np.zeros_like(fountain)

                    timestamps = np.asarray(
                        bc['evasion_start_timestamp'][()],
                        dtype=float
                    ).ravel()

                    # Align labels and timestamps for this bout.
                    n = min(len(fountain), len(timestamps))
                    fountain = fountain[:n]
                    timestamps = timestamps[:n]

                    if n == 0:
                        continue

                    # One total per bout for the bout-order cumulative plot.
                    fountain_round.append(int(np.sum(fountain)))

                    # One entry per evasion for the time cumulative plot.
                    fountain_round_time.extend(fountain.tolist())
                    fountain_timestamps_round.extend(timestamps.tolist())

                    metrics_dict['boutIDs'][-1].append(bout_identifier)

                metrics_dict['individual_nbouts'].append(evasion_count)

                total_fountains = int(np.sum(fountain_round))

                metrics_dict['individual_fountain_count'].append(
                    total_fountains
                )

                metrics_dict['individual_success_frequency'].append(
                    total_fountains / evasion_count
                    if evasion_count > 0 else 0
                )

                metrics_dict['fountain_round'].append(fountain_round)
                metrics_dict['fountain_round_time'].append(
                    fountain_round_time
                )
                metrics_dict['fountain_timestamps_round'].append(
                    fountain_timestamps_round
                )
    return metrics_dict
