import itertools

import numpy as np
import pandas as pd
import scipy.spatial
import shapely
from tinyflux import TinyFlux
from helpers import *
from fountain_metric import *
from round_plotter import RoundPlotter
from typing import Dict, Union
import os
import file_last_modification_time_finder
import alpha_shapes

import sklearn

import h5py


class Round:

    def __init__(self,
                 file_path: str,
                 T_start: int = 0,
                 T: int = None,
                 n_agents: int = 50,
                 n_preds: int = 1,
                 center: Tuple[float, float] = (0., 0.),
                 radius: float = 20.,
                 width_in_m: float = 3.80,
                 remove_dup_timevals: bool = False,
                 infer_timestamps: bool = True,
                 write_timestamps_to_csv: bool = False,
                 dist_tolerance: float = 0.9,
                 margin: int = 0,
                 min_bout_length: int = 2,
                 speed_threshold: float = 0.,
                 speed_tolerance: float = 1.,
                 absolute_speed_threshold: float = None,
                 bout_ids_to_remove: Iterable[str] = None,
                 #evasion_vel_angle_change_limit: float = 90.,
                 #evasion_pred_dist_to_com_limit: float = 0.4,
                 dbscan_eps: float = 0.15,
                 detect_isolated_individuals: bool = True,
                 suffix: str = None,
                 round_id: str = None,
                 ):
        # Save experiment parameters
        self.file_path = file_path
        self.T_start = T_start
        self.T = T
        self.n_agents = n_agents
        self.n_preds = n_preds
        self.round_id = suffix if suffix is not None else (file_path.split('/')[-2][1:2] if self.n_preds == 1 else file_path.split('/')[-2][:2])
        self.round_name = (round_id if round_id is not None else self.round_id).upper()
        self.experiment_id = self.file_path.split('/')[-3]
        print("----------------------------------")
        print(f"Experiment: {self.experiment_id}, Round: {self.round_name}")
        print("----------------------------------")

        width = ((2 ** 0.5) * radius + radius * 2) / 2

        self.unit_space = width_in_m / (2 * radius)
        self.original_arena_width = width_in_m
        self.radius = radius * self.unit_space
        self.center = (center[0] * self.unit_space, center[1] * self.unit_space)
        self.width = width * self.unit_space
        print(f"Unit space: {self.unit_space}")

        self.arena_points = [(self.center[0] - self.width / 2, self.center[1] - self.width / 2),
                             (self.center[0] + self.width / 2, self.center[1] - self.width / 2),
                             (self.center[0] + self.width / 2, self.center[1] + self.width / 2),
                             (self.center[0] - self.width / 2, self.center[1] + self.width / 2)]

        # Initializing TinyFlux client
        print(f"Loading round data from {self.file_path}")
        assert os.path.exists(self.file_path)
        self.db = TinyFlux(self.file_path)

        # retrieving timestep data to determine recording order
        timesteps = self.db.get_field_values("ts")
        # normalizing timestep to start with 0
        timesteps = [t - min(timesteps) for t in timesteps]

        if T is None:
            T = len(timesteps)

        # retrieving timestamp data to determine time of each observation
        self.avg_fs = self.infer_fs()
        if infer_timestamps:
            self.timestamps = np.array(timesteps) / self.avg_fs
        else:
            self.timestamps = self.db.get_field_values("t")

        if write_timestamps_to_csv:
            write_column_to_csv(file_path=self.file_path, column=self.timestamps, column_name='f_t')

        self.timestamps = [t - min(self.timestamps) for t in self.timestamps]

        #check ctime ordering is the same as timesteps (but json files are more than rows of csv)
        #ctimes = infer_timestamps_from_json_files(self.file_path)
        #print(np.sum(np.array([ctimes[i] for i in sorted(range(len(timesteps)), key=lambda x: timesteps[x])]) != np.array([ctimes[i] for i in sorted(range(len(ctimes)), key=lambda x: ctimes[x])])))
        #assert [ctimes[i] for i in sorted(range(len(timesteps)), key=lambda x: timesteps[x])] == [ctimes[i] for i in sorted(range(len(ctimes)), key=lambda x: ctimes[x])]

        # retrieving data for a single agent
        self.agents_data = []
        self.agent_data_arrs = []

        for agent_id in range(self.n_agents):
            agent_x = self.db.get_field_values("x" + str(agent_id))
            agent_y = self.db.get_field_values("y" + str(agent_id))
            agent_data = [(agent_x[i] * self.unit_space + self.center[0], agent_y[i] * self.unit_space + self.center[1]) for i in range(len(timesteps))]
            # sorting agent data according to timesteps list
            agent_data = [agent_data[i] for i in sorted(range(len(timesteps)), key=lambda x: timesteps[x])]
            # slicing to length
            agent_data = agent_data[self.T_start:self.T]
            agent_data_arr = convert_list_of_tuples_to_array(agent_data)
            self.agents_data.append(agent_data)
            self.agent_data_arrs.append(agent_data_arr)

        # retrieving data for predator agent(s)
        self.preds_data = []
        self.pred_data_arrs = []

        for pred_id in range(self.n_preds):
            pred_x = self.db.get_field_values("prx" + str(pred_id))
            pred_y = self.db.get_field_values("pry" + str(pred_id))
            pred_data = [(pred_x[i] * self.unit_space + self.center[0], pred_y[i] * self.unit_space + self.center[1]) for i in range(len(timesteps))]
            # sorting pred data according to timesteps list
            pred_data = [pred_data[i] for i in sorted(range(len(timesteps)), key=lambda x: timesteps[x])]
            # slicing to length
            pred_data = pred_data[self.T_start:self.T]
            pred_data_arr = convert_list_of_tuples_to_array(pred_data)
            self.preds_data.append(pred_data)
            self.pred_data_arrs.append(pred_data_arr)

        # sorting and slicing timesteps and timestamps
        self.timesteps = np.array(sorted(timesteps)[T_start:T])
        self.timestamps = np.array(sorted(self.timestamps)[T_start:T])

        print(f"{np.sum(self.timestamps[1:] == self.timestamps[:-1])} duplicates in time detected")
        if remove_dup_timevals:
            print(f"Removing time duplicates")
            dup_filter = np.hstack([np.array([True]), self.timestamps[1:] != self.timestamps[:-1]])
            self.timesteps = self.timesteps[dup_filter]
            self.timestamps = self.timestamps[dup_filter]
            self.preds_data = [np.array(pred_data)[dup_filter] for pred_data in self.preds_data]
            self.pred_data_arrs = [np.array(pred_data_arr)[dup_filter] for pred_data_arr in self.pred_data_arrs]
            self.agents_data = [np.array(agent_data)[dup_filter] for agent_data in self.agents_data]
            self.agent_data_arrs = [np.array(agent_data_arr)[dup_filter] for agent_data_arr in self.agent_data_arrs]

        # storing agent center of mass over time
        self.agent_com = np.mean(np.array(self.agent_data_arrs), axis=0)

        self.pred_vel = self.compute_predator_velocity()

        # create bouts
        self.pred_bout_bounds = None
        self.pred_bout_lengths = None
        self.pred_data_arrs_bouts = None
        self.pred_vel_arrs_bouts = None
        self.agent_data_arrs_bouts = None
        self.timestamps_bouts = None
        self.agent_com_bouts = None
        self.pred_bout_ids_filtered = None

        self.pred_bout_bounds_filtered = None
        self.pred_bout_bounds_discarded = []
        self.pred_bout_ids_discarded = []
        self.pred_data_arrs_bouts_discarded = None
        self.agent_data_arrs_bouts_discarded = None
        self.timestamps_bouts_discarded = None
        self.agent_com_bouts_discarded = None
        self.segment_into_bouts(dist_tolerance=dist_tolerance, margin=margin,
                                min_bout_length=min_bout_length,
                                speed_threshold=speed_threshold, speed_tolerance=speed_tolerance,
                                absolute_speed_threshold=absolute_speed_threshold,
                                bout_ids_to_remove=bout_ids_to_remove)
        self.compute_bout_evasion_bounds()#vel_angle_change_limit=evasion_vel_angle_change_limit,
                                         #pred_dist_to_com_limit=evasion_pred_dist_to_com_limit)

        if detect_isolated_individuals:
            self.preds_agents_rel_pos = None
            self.compute_agents_rel_pos()

            self.preds_isolated_individuals = None
            self.detect_isolated_agents(dbscan_eps=dbscan_eps)

        print("Round Summary:")
        print(f"-> fs: {self.avg_fs}, dt = {1/self.avg_fs}")
        print(f"-> Start time: {self.timestamps[0]} s, End time: {self.timestamps[-1]} s")
        print(f"-> Total round duration: {self.timestamps[-1] - self.timestamps[0]} s")

    def infer_fs(self) -> float:

        round_identifier = self.file_path.split('/')[-2]
        json_file_folder = "/".join(self.file_path.split('/')[:-1] + [f'database_input{round_identifier}/'])
        if not os.path.exists(json_file_folder):
            json_file_folder = "/".join(self.file_path.split('/')[:-1] + [f'database_input{round_identifier.lower()}/'])

        if not os.path.exists(json_file_folder):
            round_identifier = self.file_path.split('/')[-1].split('.')[0].split('_')[-1]
            json_file_folder = "/".join(self.file_path.split('/')[:-1] + [f'database_input{round_identifier}/'])

        if not os.path.exists(json_file_folder):
            json_file_folder = "/".join(self.file_path.split('/')[:-1] + [f'database_input{self.file_path.split('/')[-2]}/'])

        if not os.path.exists(json_file_folder):
            round_identifier = self.file_path.split('/')[-1].split('.')[0]
            json_file_folder = "/".join(self.file_path.split('/')[:-1] + [f'database_input{''.join(round_identifier.split('_')[-2:]).lower()}/'])

        json_files = file_last_modification_time_finder.get_json_files(json_file_folder)
        print(f"Found {len(json_files)} json files in the folder.")

        # ordering files by filename
        json_files = file_last_modification_time_finder.sort_files_by_filename(json_files)

        json_files = [os.path.join(json_file_folder, file) for file in json_files]
        print(f"Files last modified between {file_last_modification_time_finder.file_last_modification_time_minutes_seconds(json_files[0])} and {file_last_modification_time_finder.file_last_modification_time_minutes_seconds(json_files[-1])}.")

        # getting the number of files that were in a given second
        _, num_files_between = file_last_modification_time_finder.find_consecutive_files_with_increasing_seconds(json_files)

        # calculated framerate in each minute
        framerates_per_min = [rate for rate in num_files_between]

        # removing first and last elements as these can be not full minutes
        framerates_per_min = framerates_per_min[1:-1]

        avg_fs = sum(framerates_per_min) / len(framerates_per_min)
        return avg_fs

    def compute_speed(self, data_arrs: List[NDArray[float]]) -> List[NDArray[float]]:
        return [np.insert(np.sqrt(np.sum(np.diff(data_arr, axis=0) ** 2, axis=1)) / (np.diff(self.timestamps)), 0, [0.,]) for data_arr in data_arrs]

    def compute_velocity(self, data_arrs: List[NDArray[float]]) -> List[NDArray[float]]:
        return [np.vstack([np.diff(data_arr, axis=0) / (np.diff(self.timestamps).reshape((-1, 1))), [0., 0.]]) for data_arr in data_arrs]

    def compute_predator_velocity(self):
        return self.compute_velocity(self.pred_data_arrs)

    def compute_agent_velocity(self):
        return self.compute_velocity(self.agent_data_arrs)

    def compute_agent_polarisation(self, smooth: bool = True, smoothing_args: Dict[str, Any] = None):
        agents_velocity = self.compute_agent_velocity()
        normalized_agents_velocity = [agent_velocity / np.linalg.norm(agent_velocity, axis=-1).reshape((-1, 1)) for agent_velocity in agents_velocity]
        normalized_agents_velocity_T = transpose_list_of_arrays(normalized_agents_velocity)
        polarisation = np.array([np.linalg.norm(np.mean(normalized_agent_velocity_T, axis=0)) for normalized_agent_velocity_T in normalized_agents_velocity_T])
        if smooth:
            polarisation = smooth_metric([polarisation], smoothing_args)[0]
        return polarisation

    def compute_agent_speed(self) -> List[NDArray[float]]:
        agents_data_speed = self.compute_speed(self.agent_data_arrs)
        return agents_data_speed

    def compute_agent_com_speed(self) -> NDArray[float]:
        return self.compute_speed([self.agent_com])[0]

    def compute_agent_com_velocity(self) -> NDArray[float]:
        return self.compute_velocity([self.agent_com])[0]

    def compute_predator_speed(self, smooth: bool = False, smoothing_args: Dict = None) -> List[NDArray[float]]:
        preds_speed = self.compute_speed(self.pred_data_arrs)
        if smooth:
            preds_speed = smooth_metric(data_arrs=preds_speed, smoothing_args=smoothing_args)

        return preds_speed

    def compute_predator_to_agent_com_speed_ratio(self) -> List[NDArray[float]]:
        agent_com_speed = self.compute_agent_com_speed()
        preds_speed = self.compute_predator_speed()
        return [preds_speed[pid]/agent_com_speed for pid in range(self.n_preds)]

    def compute_acceleration(self, datas_vel: List[NDArray[float]],
                             smooth: bool = True, smoothing_args: Dict = None) -> List[NDArray[float]]:
        datas_acc = [np.insert(np.diff(data_vel) / (np.diff(self.timestamps)), 0, [0., ]) for data_vel in datas_vel]
        if smooth and smoothing_args is not None:
            datas_acc = smooth_metric(data_arrs=datas_acc, smoothing_args=smoothing_args)

        return [np.insert(data_acc, 0, [0., ]) for data_acc in datas_acc]

    def compute_agent_acceleration(self, smooth: bool = True, smoothing_args: Dict = None) -> List[NDArray[float]]:
        agents_data_speed = self.compute_agent_speed()
        agents_data_acc = self.compute_acceleration(agents_data_speed, smooth, smoothing_args)

        return agents_data_acc

    def compute_predator_acceleration(self, smooth: bool = True, smoothing_args: Dict = None) -> List[NDArray[float]]:
        preds_data_speed = self.compute_predator_speed()
        preds_data_acc = self.compute_acceleration(preds_data_speed, smooth, smoothing_args)
        return preds_data_acc

    def compute_predator_distance_to_agents(self) -> List[NDArray[float]]:
        pred_dist_to_agents = [np.vstack([np.sqrt(np.sum((self.pred_data_arrs[pid] - self.agent_data_arrs[aid])**2, axis=1)) for aid in range(self.n_agents)]).T for pid in range(self.n_preds)]

        return pred_dist_to_agents

    def compute_predator_distance_to_agent_com(self) -> List[NDArray[float]]:
        pred_dist_to_agent_com = [np.sqrt(np.sum((pred_data_arr - self.agent_com)**2, axis=1)) for pred_data_arr in self.pred_data_arrs]

        return pred_dist_to_agent_com

    def compute_predator_distance_to_border(self) -> List[NDArray[float]]: # to implement
        pred_dist_to_border = [shortest_dist_to_polygon(self.arena_points, pred_data) for pred_data in self.pred_data_arrs]

        return pred_dist_to_border

    def compute_agent_com_distance_to_border(self) -> NDArray[float]:  # to implement
        agent_com_dist_to_border = shortest_dist_to_circle(self.center, self.radius, self.agent_com.T)

        return agent_com_dist_to_border

    def compute_predator_distance_to_center(self) -> List[NDArray[float]]:
        pred_dist_to_center = [euclidean_distance(np.array(self.center).reshape((-1,1)), pred_data_arr.T) for pred_data_arr in self.pred_data_arrs]

        return pred_dist_to_center

    def compute_predator_attack_angle(self, smooth: bool = False, smoothing_args: Dict = None,
                                      vanish_at_0_pred_vel: bool = True) -> List[NDArray[float]]:
        preds_attack_angles = [compute_angle(pred_data_arr[1:], self.agent_com[:-1], self.agent_com[1:]) for pred_data_arr in self.pred_data_arrs]
        if vanish_at_0_pred_vel:
            for pid in range(self.n_preds):
                preds_attack_angles[pid][:-1][np.all(self.pred_data_arrs[pid][1:] == self.pred_data_arrs[pid][:-1],axis=1)] = np.nan

        if smooth:
            preds_attack_angles = smooth_metric(data_arrs=preds_attack_angles, smoothing_args=smoothing_args)


        return [np.insert(pred_attack_angles, len(pred_attack_angles), [0., ]) for pred_attack_angles in preds_attack_angles]

    def compute_preys_behind_predator(self):
        pred_vel_arrs = self.compute_predator_velocity()

        preys_behind = [np.zeros((len(self.timestamps), len(self.agents_data))) for _ in range(self.n_preds)]
        for pid in range(self.n_preds):
            for tid in range(len(self.timestamps)):
                for aid in range(len(self.agents_data)):
                    pred_vel_vec = pred_vel_arrs[pid][tid]
                    agent_pos_vec = np.array(self.agents_data[aid][tid]) - self.preds_data[pid][tid]
                    preys_behind[pid][tid, aid] = 1 if agent_pos_vec @ pred_vel_vec < 0 else 0

        return preys_behind

    def compute_n_preys_behind_predator(self):
        preys_behind = self.compute_preys_behind_predator()

        return [np.sum(preys_behind[pid], axis=-1) for pid in range(self.n_preds)]

    def check_which_side_of_predator_preys_on(self):
        pred_vel_arrs = self.compute_predator_velocity()

        preys_sides = [np.zeros((len(self.timestamps), len(self.agents_data))) for _ in range(self.n_preds)]
        for pid in range(self.n_preds):
            for tid in range(len(self.timestamps)):
                for aid in range(len(self.agents_data)):
                    pred_vel_vec = get_perpendicular_vector(pred_vel_arrs[pid][tid])[0]
                    agent_pos_vec = np.array(self.agents_data[aid][tid]) - self.preds_data[pid][tid]
                    preys_sides[pid][tid, aid] = 1 if agent_pos_vec @ pred_vel_vec < 0 else -1

        return preys_sides

    def check_if_preys_on_both_sides_of_predator(self) -> List[NDArray[bool]]:
        prey_sides = self.check_which_side_of_predator_preys_on()

        return [np.logical_and(np.sum(prey_sides[pid], axis=-1) != -self.n_agents, np.sum(prey_sides[pid], axis=-1) != self.n_agents) for pid in range(self.n_preds)]

    def compute_agent_distance_to_nearest_neighbor(self) -> List[NDArray[float]]:
        agent_positions = transpose_list_of_arrays(self.agent_data_arrs)
        agent_nearest_neighbors = []
        for agent_positions_arr in agent_positions:
            dist_matrix = scipy.spatial.distance.squareform(scipy.spatial.distance.pdist(agent_positions_arr, metric=euclidean_distance))

            agent_nearest_neighbors.append(np.apply_along_axis(lambda arr: np.nanmin([val if val != 0 else np.nan for val in arr]), 0, dist_matrix))

        return transpose_list_of_arrays(agent_nearest_neighbors)

    def segment_into_bouts(self,
                           dist_tolerance: float = 0.9,
                           margin: int = 0,
                           min_bout_length: int = 2,
                           speed_threshold: float = 0.,
                           speed_tolerance: float = 1.,
                           absolute_speed_threshold: float = None,
                           bout_ids_to_remove: List[str] = None,
                           cut_margin_at_border: bool = True):
        self.margin = margin
        dist_threshold = dist_tolerance*self.width/2

        print(f"Segmenting bouts using threshold of {dist_threshold}, with a margin of {margin} observations, on predator distance from arena center {self.center}")
        pred_dist_to_center = self.compute_predator_distance_to_center()

        pred_points_during_bouts = [pred_dist_to_center < dist_threshold for pred_dist_to_center in pred_dist_to_center]
        temp = [get_bounds(pred_points_during_bouts, margin=margin) for pred_points_during_bouts in pred_points_during_bouts]
        self.pred_bout_bounds = [temp_el[0] for temp_el in temp]
        self.pred_bout_lengths = [temp_el[1] for temp_el in temp]
        self.pred_bout_ids = [np.arange(len(self.pred_bout_bounds[pid])).astype(str) + np.full(len(self.pred_bout_bounds[pid]), '_' + (self.round_id if self.n_preds == 1 else str(pid + 1) + "_SH")) for pid in range(self.n_preds)]
        self.pred_bout_ids_filtered = self.pred_bout_ids
        self.pred_bout_bounds_filtered = self.pred_bout_bounds

        print(f"--> found {np.sum([len(self.pred_bout_bounds[pid]) for pid in range(self.n_preds)])}")

        if min_bout_length is not None:
            self.apply_bout_length_filter(min_bout_length=min_bout_length)

        if speed_threshold is not None and speed_tolerance is not None:
            self.apply_bout_low_speed_filter(speed_threshold=speed_threshold, speed_tolerance=speed_tolerance)

        if absolute_speed_threshold is not None:
            self.apply_bout_high_speed_filter(absolute_speed_threshold=absolute_speed_threshold)

        if bout_ids_to_remove is not None:
            self.remove_bout_by_id(ids=bout_ids_to_remove)

        if cut_margin_at_border:
            self.cut_bout_margins_at_border()

        self.organize_bout_info()

    def filter_bouts(self, filters: Iterable[Iterable[bool]]):
        self.pred_bout_bounds_discarded.append([np.array(self.pred_bout_bounds_filtered[pid])[np.logical_not(filters[pid])] for pid in range(self.n_preds)])
        self.pred_bout_ids_discarded.append([self.pred_bout_ids_filtered[pid][np.logical_not(filters[pid])].tolist() for pid in range(self.n_preds)])

        self.pred_bout_bounds_filtered = [np.array(self.pred_bout_bounds_filtered[pid])[filters[pid]] for pid in range(self.n_preds)]
        self.pred_bout_ids_filtered = [self.pred_bout_ids_filtered[pid][filters[pid]] for pid in range(self.n_preds)]
        print(f"--> Discarded bouts: {self.pred_bout_ids_discarded[-1]}")

    def apply_bout_length_filter(self, min_bout_length: int):
        print(f"Discarding bouts with less than {min_bout_length} observations")

        pred_bout_length_filters = [np.array(self.pred_bout_lengths[pid]) >= min_bout_length for pid in
                                    range(self.n_preds)]

        self.filter_bouts(filters=pred_bout_length_filters)

        print(f"--> {np.sum([len(self.pred_bout_bounds_filtered[pid]) for pid in range(self.n_preds)])} remain")

    def apply_bout_low_speed_filter(self, speed_threshold: float, speed_tolerance: float):
        print(f"Discarding bouts with speed less than {speed_threshold} for more than {speed_tolerance*100}% of observations")
        preds_data_vel = self.compute_predator_speed()
        pred_bouts_vel = [[preds_data_vel[pid][self.pred_bout_bounds_filtered[pid][i][0]+self.margin:self.pred_bout_bounds_filtered[pid][i][1]-self.margin] for i in range(len(self.pred_bout_bounds_filtered[pid]))] for pid in range(self.n_preds)]
        pred_bout_speed_filters = [np.array([not np.sum(np.array(pred_bouts_vel[pid][i]) < speed_threshold)/len(pred_bouts_vel[pid][i]) > speed_tolerance for i in range(len(pred_bouts_vel[pid]))]) for pid in range(self.n_preds)]

        self.filter_bouts(filters=pred_bout_speed_filters)

        print(f"--> {np.sum([len(self.pred_bout_bounds_filtered[pid]) for pid in range(self.n_preds)])} remain")

    def apply_bout_high_speed_filter(self, absolute_speed_threshold: float):
        print(f"Discarding bouts with speed greater than {absolute_speed_threshold}")

        preds_data_vel = self.compute_predator_speed()
        pred_dists_to_com = self.compute_predator_distance_to_agent_com()
        pred_dists_to_border = self.compute_predator_distance_to_border()
        pred_bout_abs_speed_filters = [[] for _ in range(self.n_preds)]
        for pid in range(self.n_preds):
            for pred_bout_bound in self.pred_bout_bounds_filtered[pid]:
                pred_bouts_vel = [preds_data_vel[pid][pred_bout_bound[0]+self.margin:pred_bout_bound[1]-self.margin] for pid in
                                  range(self.n_preds)]

                pred_bout_abs_speed_filter = True

                for pid2 in range(self.n_preds):
                    if np.any(pred_bouts_vel[pid2] > absolute_speed_threshold):
                        invalid_val_ids = np.where(pred_bouts_vel[pid2] > absolute_speed_threshold)
                        if pid == pid2:
                            dist_filter = np.all(pred_dists_to_border[pid2][pred_bout_bound[0]+self.margin:pred_bout_bound[1]-self.margin][
                                                     invalid_val_ids] < 0.3 * self.width / 2)
                        else:
                            dist_filter = np.all(pred_dists_to_com[pid2][pred_bout_bound[0]+self.margin:pred_bout_bound[1]-self.margin][
                                                     invalid_val_ids] > 0.3 * self.width / 2)
                        pred_bout_abs_speed_filter = pred_bout_abs_speed_filter and dist_filter
                pred_bout_abs_speed_filters[pid].append(pred_bout_abs_speed_filter)

        self.filter_bouts(filters=pred_bout_abs_speed_filters)

        print(f"--> {np.sum([len(self.pred_bout_bounds_filtered[pid]) for pid in range(self.n_preds)])} remain")

    def cut_bout_margins_at_border(self):
        print(f"Cutting bout margins at border")

        self.margins = [[] for _ in range(self.n_preds)]
        self.vel_vec_adj_at_end = [[] for _ in range(self.n_preds)]
        for pid in range(self.n_preds):
            for i, bout_bounds in enumerate(self.pred_bout_bounds_filtered[pid]):
                bout_start, bout_end = bout_bounds

                pred_data_before = self.pred_data_arrs[pid][bout_start:bout_start + self.margin]
                pred_data_after = self.pred_data_arrs[pid][bout_end - self.margin:bout_end]

                cut_point_before = np.where(np.any(np.abs(pred_data_before) > self.original_arena_width / 2, axis=1))[0]
                cut_point_after = np.where(np.any(np.abs(pred_data_after) > self.original_arena_width / 2, axis=1))[0]
                cut_point_before = cut_point_before[-1] if len(cut_point_before) > 0 else 0
                cut_point_after = cut_point_after[0] if len(cut_point_after) > 0 else self.margin - 1

                self.pred_bout_bounds_filtered[pid][i] = np.array([bout_start + cut_point_before, bout_end])
                self.pred_bout_bounds[pid][np.argwhere(self.pred_bout_ids[pid] == self.pred_bout_ids_filtered[pid][i])[0][0]] = np.array([bout_start + cut_point_before, bout_end])
                self.margins[pid].append([self.margin - cut_point_before, cut_point_after])

                if cut_point_after == self.margin - 1:
                    self.vel_vec_adj_at_end[pid].append([0,0])
                else:
                    position_at_cut_point = pred_data_after[cut_point_after + 1]
                    if np.abs(position_at_cut_point[0]) > self.original_arena_width / 2:
                        self.vel_vec_adj_at_end[pid].append([np.sign(position_at_cut_point[0])*0.1, 0])
                    else:
                        self.vel_vec_adj_at_end[pid].append([0, np.sign(position_at_cut_point[1]*0.1)])

    def remove_bout_by_id(self, ids: List[str]):
        pred_bout_ids_filters = [np.logical_not(np.isin(self.pred_bout_ids_filtered[pid], ids)) for pid in range(self.n_preds)]

        self.filter_bouts(filters=pred_bout_ids_filters)

    def organize_bout_info(self):
        pred_bout_bounds_filtered = list(itertools.chain.from_iterable(self.pred_bout_bounds_filtered))
        self.pred_data_arrs_bouts = [np.vstack([pred_data_arr[pred_bout_bound_filtered[0]:pred_bout_bound_filtered[1]] for pred_bout_bound_filtered in pred_bout_bounds_filtered]) for pred_data_arr in self.pred_data_arrs]
        self.agent_data_arrs_bouts = [np.vstack(
            [agent_data_arr[pred_bout_bound_filtered[0]:pred_bout_bound_filtered[1]] for pred_bout_bound_filtered in pred_bout_bounds_filtered]) for agent_data_arr in self.agent_data_arrs]
        self.timestamps_bouts = np.concatenate(
            [self.timestamps[pred_bout_bound_filtered[0]:pred_bout_bound_filtered[1]] for pred_bout_bound_filtered in pred_bout_bounds_filtered])
        self.agent_com_bouts = np.concatenate([self.agent_com[pred_bout_bound_filtered[0]:pred_bout_bound_filtered[1]] for pred_bout_bound_filtered in pred_bout_bounds_filtered])

        # discarded bouts
        pred_bout_bounds_discarded = [list(itertools.chain.from_iterable(self.pred_bout_bounds_discarded[i])) for i in range(len(self.pred_bout_bounds_discarded))]

        self.pred_data_arrs_bouts_discarded = [[np.vstack(
            [pred_data_arr[pred_bout_bound_discarded[0]:pred_bout_bound_discarded[1]] for pred_bout_bound_discarded in
             pred_bout_bounds_discarded[i]]) for pred_data_arr in self.pred_data_arrs] if len(pred_bout_bounds_discarded[i]) > 0 else [] for i in range(len(pred_bout_bounds_discarded))]
        self.agent_data_arrs_bouts_discarded = [[np.vstack(
            [agent_data_arr[pred_bout_bound_discarded[0]:pred_bout_bound_discarded[1]] for pred_bout_bound_discarded in
             pred_bout_bounds_discarded[i]]) for agent_data_arr in self.agent_data_arrs] if len(pred_bout_bounds_discarded[i]) > 0 else [] for i in range(len(pred_bout_bounds_discarded))]
        self.timestamps_bouts_discarded = [np.concatenate(
            [self.timestamps[pred_bout_bound_discarded[0]:pred_bout_bound_discarded[1]] for pred_bout_bound_discarded in
             pred_bout_bounds_discarded[i]]) if len(pred_bout_bounds_discarded[i]) > 0 else [] for i in range(len(pred_bout_bounds_discarded))]
        self.agent_com_bouts_discarded = [np.concatenate(
            [self.agent_com[pred_bout_bound_discarded[0]:pred_bout_bound_discarded[1]] for pred_bout_bound_discarded in
             pred_bout_bounds_discarded[i]]) if len(pred_bout_bounds_discarded[i]) > 0 else [] for i in range(len(pred_bout_bounds_discarded))]

    def check_pred_in_school(self):
        pred_inter_school = [[] for _ in range(self.n_preds)]
        self.pred_enters_school_id = [[] for _ in range(self.n_preds)]
        self.pred_leaves_school_id = [[] for _ in range(self.n_preds)]
        self.pred_enters_school_timestamps = [[] for _ in range(self.n_preds)]
        self.pred_leaves_school_timestamps = [[] for _ in range(self.n_preds)]
        for pid in range(self.n_preds):
            previous_last_exit = 0
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid])):
                bout_idx = self.pred_bout_ids_filtered[pid][bout_id]
                bout_start, bout_end = self.pred_bout_bounds_filtered[pid][bout_id]

                agents_positions = turn_list_of_2d_arrays_into_3d_array(transpose_list_of_arrays([self.agent_data_arrs[aid][bout_start:bout_end] for aid in range(self.n_agents)]))

                pred_data_arrs = [np.copy(self.pred_data_arrs[pid]) for pid in range(self.n_preds)]
                pred_data_arrs[pid][bout_end - (self.margin - self.margins[pid][bout_id][1]):bout_end] = pred_data_arrs[pid][bout_end - (self.margin - self.margins[pid][bout_id][1])]
                pred_positions = pred_data_arrs[pid][bout_start:bout_end]

                in_school = []
                inter_school = [False]
                for id in range(agents_positions.shape[0]):
                    convexhull = scipy.spatial.ConvexHull(agents_positions[id])
                    convexhull_points = agents_positions[id][convexhull.vertices]
                    convexhull_polygon = shapely.geometry.Polygon(convexhull_points)
                    if id > 0:
                        inter_school.append(convexhull_polygon.intersects(shapely.geometry.LineString([Point(shapely.geometry.Point(*pred_positions[id])), Point(shapely.geometry.Point(*pred_positions[id - 1]))])))
                    in_school.append(convexhull_polygon.intersects(Point(shapely.geometry.Point(*pred_positions[id]))))

                in_range = False
                pred_enters_school_ids = []
                pred_leaves_school_ids = []
                for i in range(len(inter_school)):
                    if inter_school[i]:
                        if not in_range:
                            pred_enters_school_ids.append(i)
                            in_range = True
                    else:
                        if in_range:
                            pred_leaves_school_ids.append(i)
                            in_range = False
                if in_range:
                    pred_leaves_school_ids.append(i)

                pred_inter_school[pid].append(inter_school)
                self.pred_enters_school_id[pid].append(np.array(pred_enters_school_ids)[np.array(self.timestamps[bout_start:bout_end][pred_enters_school_ids]) > previous_last_exit])
                self.pred_leaves_school_id[pid].append(np.array(pred_leaves_school_ids)[np.array(self.timestamps[bout_start:bout_end][pred_enters_school_ids]) > previous_last_exit])
                self.pred_enters_school_timestamps[pid].append(self.timestamps[bout_start:bout_end][self.pred_enters_school_id[pid][-1].tolist()])
                self.pred_leaves_school_timestamps[pid].append(self.timestamps[bout_start:bout_end][self.pred_leaves_school_id[pid][-1].tolist()])
                previous_last_exit = self.pred_leaves_school_timestamps[pid][-1][-1] if len(self.pred_leaves_school_timestamps[pid][-1]) > 0 else previous_last_exit

        return pred_inter_school

    def compute_bout_evasion_bounds(self, prop_agents_behind: float = 0.95, min_length: int = 3):
        print("Computing bout evasion bounds")

        self.bout_evasion_start_times = [[] for _ in range(self.n_preds)]
        self.bout_evasion_start_ids = [[] for _ in range(self.n_preds)]

        self.bout_evasion_end_times = [[] for _ in range(self.n_preds)]
        self.bout_evasion_end_ids = [[] for _ in range(self.n_preds)]

        pred_in_school = self.check_pred_in_school()

        for pid in range(self.n_preds):
            evasions_count = 0
            for i in range(len(self.pred_bout_bounds_filtered[pid])):
                bout_start, bout_end = self.pred_bout_bounds_filtered[pid][i]
                bout_id = self.pred_bout_ids_filtered[pid][i]
                timestamps_bout = self.timestamps[bout_start:bout_end]
                j_start_arr = []
                j_end_arr = []
                start_of_search = bout_start + 1 if i == 0 or evasion_end_previous_bout_ids <= bout_start else evasion_end_previous_bout_ids
                for j in range(start_of_search, bout_end):

                    x_coords = [self.agent_data_arrs[n_agent][j - 1][0] for n_agent in range(self.n_agents)]
                    y_coords = [self.agent_data_arrs[n_agent][j - 1][1] for n_agent in range(self.n_agents)]

                    pred_data_arrs = [np.copy(self.pred_data_arrs[pid]) for pid in range(self.n_preds)]
                    pred_data_arrs[pid][bout_end - (self.margin - self.margins[pid][i][1]):bout_end] = pred_data_arrs[pid][bout_end - (self.margin - self.margins[pid][i][1])]

                    x_pred_future = pred_data_arrs[pid][j][0]
                    y_pred_future = pred_data_arrs[pid][j][1]

                    x_pred_now = pred_data_arrs[pid][j - 1][0]
                    y_pred_now = pred_data_arrs[pid][j - 1][1]

                    if j > bout_end - (self.margin - self.margins[pid][i][1]) and np.any(self.vel_vec_adj_at_end[pid][i] != 0):
                        pred_vel = np.array(self.vel_vec_adj_at_end[pid][i]) - np.array([x_pred_now, y_pred_now])
                    else:
                        pred_vel = np.array([x_pred_now - x_pred_future, y_pred_now - y_pred_future])

                    rel_x = np.array(x_pred_now) - np.array(x_coords)
                    rel_y = np.array(y_pred_now) - np.array(y_coords)

                    dot_array = []
                    for agent in range(self.n_agents):
                        dot_array.append(np.dot(np.array([rel_x[agent], rel_y[agent]]), pred_vel))

                    behind_mask = np.array(dot_array) < 0
                    front_mask = np.array(dot_array) > 0

                    if (j > bout_end - (self.margin - self.margins[pid][i][1]) and np.any(self.vel_vec_adj_at_end[pid][i] != 0) and np.sum(behind_mask) >= self.n_agents*prop_agents_behind) or np.sum(behind_mask) >= self.n_agents:
                        j_end_arr.append(j)

                    cross_products = pred_vel[0] * rel_y[:] - pred_vel[1] * rel_x[:]
                    left_mask = cross_products > 0
                    right_mask = cross_products < 0

                    front_left_mask = front_mask & left_mask
                    front_right_mask = front_mask & right_mask

                    behind_left_mask = behind_mask & left_mask
                    behind_right_mask = behind_mask & right_mask
                    # Combine: behind & left, behind & right
                    behind_left = np.sum(behind_left_mask)
                    behind_right = np.sum(behind_right_mask)
                    front_left = np.sum(front_left_mask)
                    front_right = np.sum(front_right_mask)

                    if ((front_left > 0) & (front_right > 0)) & ((behind_left >= 1) | (behind_right >= 1)) & (
                            behind_left + behind_right < self.n_agents):
                        # print(j)
                        j_start_arr.append(j)

                ######## check for continuity to eliminate edge-cases #######################
                seq_arr = find_sequential_subarrays(j_start_arr, min_length=min_length)
                nonseq_arr = find_nonsequential_subarrays(j_start_arr, min_length=min_length)
                if len(nonseq_arr) > 0:
                    for seq in nonseq_arr:
                        if seq[0] - bout_start < len(pred_in_school[pid][i]) and np.any(pred_in_school[pid][i][seq[0] - bout_start - 1: seq[0] - bout_start + 2]):
                            seq_arr.append(seq)

                evs_start_arr = []
                evs_end_arr = []
                for sl in range(len(seq_arr)):
                    evs_start = seq_arr[sl][0]

                    cond = np.array(j_end_arr) > np.array(evs_start)  ## end time should be bigger than start time
                    idx = np.argmax(cond) if cond.any() else np.nan  ## if there is no such end time, then there is no evasion end -- nan
                    if not np.isnan(idx):
                        evs_end = j_end_arr[idx]  ### take the first element which is larger than the start_of evasion
                    else:
                        evs_end = bout_end - 1

                    if sl == 0:
                        evs_start_arr.append(evs_start)
                        evs_end_arr.append(evs_end)
                    if sl > 0:  # & (evs_start > evs_end_arr[sl-1]):
                        evs_start_arr.append(evs_start)
                        evs_end_arr.append(evs_end)

                mask_start = np.array(evs_start_arr[1:]) > np.array(evs_end_arr[0:-1])
                mask_start = np.insert(mask_start, 0, True)

                if len(evs_start_arr) > 0:
                    evs_start_arr = np.array(evs_start_arr)[mask_start] - 1
                    evs_end_arr = np.array(evs_end_arr)[mask_start] - 1

                    if i > 0 and evs_start_arr[0] == evasion_end_previous_bout_ids:
                        evs_start_arr = evs_start_arr[1:]
                        evs_end_arr = evs_end_arr[1:]
                if len(evs_start_arr) > 0:
                    evs_end_arr = evs_end_arr[evs_start_arr < bout_end - (self.margin - self.margins[pid][i][1])]
                    evs_start_arr = evs_start_arr[evs_start_arr < bout_end - (self.margin - self.margins[pid][i][1])]

                if len(evs_start_arr) > 0:
                    self.bout_evasion_start_ids[pid].append(evs_start_arr - bout_start)
                    self.bout_evasion_end_ids[pid].append(evs_end_arr - bout_start + 1)
                    self.bout_evasion_start_times[pid].append(timestamps_bout[evs_start_arr - bout_start])
                    self.bout_evasion_end_times[pid].append(timestamps_bout[evs_end_arr - bout_start + 1])

                    evasion_end_previous_bout_ids = np.max(evs_end_arr) + 2
                else:
                    self.bout_evasion_start_ids[pid].append([-1])
                    self.bout_evasion_end_ids[pid].append([-1])
                    self.bout_evasion_start_times[pid].append([-1])
                    self.bout_evasion_end_times[pid].append([-1])

                    if i == 0:
                        evasion_end_previous_bout_ids = 0


    def compute_bout_evasion_straightness_metric(self, margin: int = 0, during_evasion: bool = True) -> List[NDArray[float]]:
        preds_bout_straightness_metric = []
        for pid in range(self.n_preds):
            bout_straightness_metric = np.full(len(self.pred_bout_bounds_filtered[pid]), -1.).tolist()
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid])):
                bout_start, bout_end = self.pred_bout_bounds_filtered[pid][bout_id]
                bout_idx = self.pred_bout_ids_filtered[pid][bout_id]
                if during_evasion:
                    if np.all(np.array(self.bout_evasion_start_ids[pid][bout_id]) >= 0):
                        evasion_starts, evasion_ends = self.bout_evasion_start_ids[pid][bout_id], self.bout_evasion_end_ids[pid][bout_id]
                        evasion_straightness_metrics = []
                        for evasion_id in range(len(evasion_starts)):
                            evasion_start = evasion_starts[evasion_id]
                            evasion_end = evasion_ends[evasion_id]
                            evasion_positions = self.pred_data_arrs[pid][max([0, bout_start + evasion_start-margin]):min([bout_start + evasion_end+margin, len(self.pred_data_arrs[pid])])]
                            distance_traveled = compute_distance_traveled(evasion_positions)
                            displacement = euclidean_distance(evasion_positions[0], evasion_positions[-1])
                            evasion_straightness_metrics.append(displacement/distance_traveled)
                        bout_straightness_metric[bout_id] = evasion_straightness_metrics
                else:
                    bout_positions = self.pred_data_arrs[pid][bout_start:bout_end - (self.margin - self.margins[pid][bout_id][1])]

                    distance_traveled = compute_distance_traveled(bout_positions)
                    displacement = euclidean_distance(bout_positions[0], bout_positions[-1])
                    bout_straightness_metric[bout_id] = displacement / distance_traveled

            preds_bout_straightness_metric.append(bout_straightness_metric)

        return preds_bout_straightness_metric

    def compute_bout_evasion_fountain_metric(self, margin: int = 0, method: str = "distance", n_closest_agents: int = 10) -> List[NDArray[float]]: #depricated
        agents_vel = self.compute_agent_velocity()
        preds_vel = self.compute_predator_velocity()
        preds_dist_to_agents = self.compute_predator_distance_to_agents()

        preds_bout_evasion_fountain_metric = []
        for pid in range(self.n_preds):
            bout_evasion_fountain_metric = np.full(len(self.pred_bout_bounds_filtered[pid]), -1.)
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid])):
                if self.bout_evasion_start_ids[pid][bout_id] >= 0:
                    bout_start, _ = self.pred_bout_bounds_filtered[pid][bout_id]
                    evasion_start = max([0, bout_start + self.bout_evasion_start_ids[pid][bout_id]-margin])
                    evasion_end = min([bout_start + self.bout_evasion_end_ids[pid][bout_id]+margin, len(self.pred_data_arrs[pid])])

                    pred_evasion_positions = self.pred_data_arrs[pid][evasion_start:evasion_end]
                    agents_evasion_positions = turn_list_of_2d_arrays_into_3d_array(transpose_list_of_arrays([self.agent_data_arrs[aid][evasion_start:evasion_end] for aid in range(self.n_agents)]))

                    if method == "distance":
                        pred_evasion_vel = preds_vel[pid][evasion_start:evasion_end]
                        agents_evasion_vel = turn_list_of_2d_arrays_into_3d_array(transpose_list_of_arrays([agents_vel[aid][evasion_start:evasion_end] for aid in range(self.n_agents)]))

                        pred_evasion_dist_to_agents = preds_dist_to_agents[pid][evasion_start:evasion_end]
                        flee_arr = np.full_like(pred_evasion_dist_to_agents, 0)
                        for tid in range(flee_arr.shape[0]):
                            n_closest_agents_ids = np.argpartition(pred_evasion_dist_to_agents[tid], n_closest_agents)[:n_closest_agents]
                            flee_arr[tid, n_closest_agents_ids] = 50

                        bout_evasion_fountain_metric[bout_id] = np.mean(extract_SII(pos_rep=agents_evasion_positions, vel_rep=agents_evasion_vel,
                                                                                    pred_pos_rep=pred_evasion_positions, pred_vel_rep=pred_evasion_vel,
                                                                                    flee=flee_arr))
            preds_bout_evasion_fountain_metric.append(bout_evasion_fountain_metric)

        return preds_bout_evasion_fountain_metric

    def compute_bout_evasion_circularity(self, all_timepoints: bool = False,
                                         fit: bool = True, fit_for: str = "all", fit_windows: List[List[int]] = None,
                                         smooth: bool = True, smoothing_args: Dict[str, Any] = None,
                                         ) -> Tuple[Union[List[NDArray[float]], List[List[NDArray[float]]]], List]:
        preds_dist_to_agent_com = self.compute_predator_distance_to_agent_com()

        preds_bout_evasion_circularity_metric = []
        preds_lr_info = []
        self.preds_convex_hulls = []
        self.preds_convex_hull_points = []
        self.preds_bounding_circles = []
        for pid in range(self.n_preds):
            bout_evasion_circularity_metric = np.full(len(self.pred_bout_bounds_filtered[pid]), -1.).tolist() if not all_timepoints else []
            lr_info = []
            convex_hulls = []
            convex_hull_points = []
            bounding_circles = []
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid])):
                if all_timepoints or np.all(np.array(self.bout_evasion_start_ids[pid][bout_id]) >= 0):
                    bout_start, bout_end = self.pred_bout_bounds_filtered[pid][bout_id]
                    evasion_starts = bout_start + self.bout_evasion_start_ids[pid][bout_id]
                    evasion_ends = bout_start + self.bout_evasion_end_ids[pid][bout_id]
                    agents_evasion_positions = turn_list_of_2d_arrays_into_3d_array(transpose_list_of_arrays([self.agent_data_arrs[aid][bout_start:bout_end] for aid in range(self.n_agents)]))

                    if all_timepoints:
                        ids = range(agents_evasion_positions.shape[0])
                    else:
                        ids = []
                        for evasion_id in range(len(evasion_starts)):
                            evasion_start = evasion_starts[evasion_id]
                            evasion_end = evasion_ends[evasion_id]
                            pred_dist_to_agent_com = preds_dist_to_agent_com[pid][evasion_start:evasion_end]
                            min_pred_dist_to_com_idx = np.argmin(pred_dist_to_agent_com) + (evasion_start - bout_start)
                            ids.append(min_pred_dist_to_com_idx)

                    bout_evasion_circularity_timepoints = []
                    evasion_bounding_circles = []
                    evasion_convex_hulls = []
                    evasion_convex_hull_points = []
                    for id in ids:
                        agent_pos_at_min_pred_dist_to_com = agents_evasion_positions[id]

                        convexhull = scipy.spatial.ConvexHull(agent_pos_at_min_pred_dist_to_com)
                        convexhull_points = agent_pos_at_min_pred_dist_to_com[convexhull.vertices]
                        convexhull_polygon = shapely.geometry.Polygon(convexhull_points)

                        min_bounding_circle = shapely.minimum_bounding_circle(convexhull_polygon)
                        circularity = convexhull_polygon.area / min_bounding_circle.area

                        if not all_timepoints:
                            evasion_bounding_circles.append(min_bounding_circle.exterior.coords)
                            evasion_convex_hulls.append(convexhull)
                            evasion_convex_hull_points.append(agent_pos_at_min_pred_dist_to_com)
                        bout_evasion_circularity_timepoints.append(circularity)
                    if not all_timepoints:
                        bout_evasion_circularity_metric[bout_id] = bout_evasion_circularity_timepoints
                        bounding_circles.append(evasion_bounding_circles)
                        convex_hulls.append(evasion_convex_hulls)
                        convex_hull_points.append(evasion_convex_hull_points)

                    if all_timepoints:
                        bout_evasion_circularity_timepoints = np.array(bout_evasion_circularity_timepoints)
                        if smooth:
                            bout_evasion_circularity_timepoints = smooth_metric([bout_evasion_circularity_timepoints], smoothing_args)[0]

                        if fit and np.all(np.array(self.bout_evasion_start_ids[pid][bout_id]) >= 0):
                            evasion_lr_info = []
                            for evasion_id in range(len(self.bout_evasion_start_ids[pid][bout_id])):
                                circularity_to_fit = bout_evasion_circularity_timepoints[self.bout_evasion_start_ids[pid][bout_id][evasion_id]:self.bout_evasion_end_ids[pid][bout_id][evasion_id]]
                                timestamps_to_fit = self.timestamps[bout_start:bout_end][self.bout_evasion_start_ids[pid][bout_id][evasion_id]:self.bout_evasion_end_ids[pid][bout_id][evasion_id]]
                                if fit_for != "all":
                                    if fit_windows is None:
                                        circularity_to_fit = circularity_to_fit[:np.argmax(circularity_to_fit) + 1]
                                        timestamps_to_fit = timestamps_to_fit[:np.argmax(circularity_to_fit) + 1]
                                    else:
                                        circularity_to_fit = circularity_to_fit[:fit_windows[pid][bout_id][evasion_id] + 1]
                                        timestamps_to_fit = timestamps_to_fit[:fit_windows[pid][bout_id][evasion_id] + 1]

                                evasion_lr_info.append(fit_lr_to_timeseries(timestamps_to_fit, circularity_to_fit))
                            lr_info.append(evasion_lr_info)
                        else:
                            lr_info.append(None)
                        bout_evasion_circularity_metric.append(bout_evasion_circularity_timepoints)

                else:
                    bounding_circles.append(None)
                    convex_hulls.append(None)
                    convex_hull_points.append(None)

            self.preds_bounding_circles.append(bounding_circles)
            self.preds_convex_hull_points.append(convex_hull_points)
            self.preds_convex_hulls.append(convex_hulls)
            preds_bout_evasion_circularity_metric.append(bout_evasion_circularity_metric)
            preds_lr_info.append(lr_info)

        return preds_bout_evasion_circularity_metric, preds_lr_info

    def compute_bout_evasion_convexity(self, compute_at: str = "end") -> Union[List[NDArray[float]], List[List[NDArray[float]]]]:
        preds_bout_evasion_convexity_metric = []
        for pid in range(self.n_preds):
            bout_evasion_convexity_metric = np.full(len(self.pred_bout_bounds_filtered[pid]), -1.).tolist() if compute_at != "all" else []
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid])):
                if compute_at == "all" or np.all(np.array(self.bout_evasion_start_ids[pid][bout_id]) >= 0):
                    bout_start, bout_end = self.pred_bout_bounds_filtered[pid][bout_id]

                    if compute_at == "end":
                        agents_evasions_positions = []
                        for evasion_end in bout_start + self.bout_evasion_end_ids[pid][bout_id]:
                            agents_evasions_positions.append([np.vstack([self.agent_data_arrs[aid][evasion_end] for aid in range(self.n_agents)])])
                    elif compute_at == "middle":
                        agents_evasions_positions = []
                        for evasion_id in range(len(self.bout_evasion_start_ids[pid][bout_id])):
                            evasion_middle = int(bout_start + (self.bout_evasion_start_ids[pid][bout_id][evasion_id] + self.bout_evasion_end_ids[pid][bout_id][evasion_id]) / 2)
                            agents_evasions_positions.append([np.vstack([self.agent_data_arrs[aid][evasion_middle] for aid in range(self.n_agents)])])
                    elif compute_at == "all":
                        agents_evasions_positions = [transpose_list_of_arrays([self.agent_data_arrs[aid][bout_start:bout_end] for aid in range(self.n_agents)])]
                    else:
                        raise ValueError(f"Invalid compute_at value: {compute_at}")

                    bout_evasion_convexity_metric_timepoints = []
                    for agents_evasion_positions in agents_evasions_positions:
                        for timepoint in agents_evasion_positions:
                            shaper = alpha_shapes.Alpha_Shaper(timepoint)
                            alpha_opt, alpha_shape = shaper.optimize()

                            if "Multi" in str(type(alpha_shape.boundary)):
                                alpha_coords = []
                                for geom in alpha_shape.boundary.geoms:
                                    alpha_x, alpha_y = geom.coords.xy
                                    if not geom.is_closed:
                                        alpha_x = np.array(list(alpha_x) + [alpha_x[0]])
                                        alpha_y = np.array(list(alpha_y) + [alpha_y[0]])
                                    alpha_coords.append(np.vstack([alpha_x, alpha_y]).T)
                                alpha_coords = np.vstack(alpha_coords)
                            else:
                                alpha_x, alpha_y = alpha_shape.boundary.coords.xy
                                if not alpha_shape.is_closed:
                                    alpha_x = np.array(list(alpha_x) + [alpha_x[0]])
                                    alpha_y = np.array(list(alpha_y) + [alpha_y[0]])
                                alpha_coords = np.vstack([alpha_x, alpha_y]).T

                            convexhull = scipy.spatial.ConvexHull(alpha_coords)
                            convexhull_coords = alpha_coords[convexhull.vertices]
                            convexity = shapely.Polygon(convexhull_coords).length / shapely.Polygon(alpha_coords).length
                            bout_evasion_convexity_metric_timepoints.append(convexity)
                        if compute_at != 'all':
                            bout_evasion_convexity_metric[bout_id] = bout_evasion_convexity_metric_timepoints
                    if compute_at == "all":
                        bout_evasion_convexity_metric.append(np.array(bout_evasion_convexity_metric_timepoints))

            preds_bout_evasion_convexity_metric.append(bout_evasion_convexity_metric)

        return preds_bout_evasion_convexity_metric

    def compute_bout_evasion_polarisation(self, compute_at: str = "end",
                                          fit: bool = True, fit_for: str = "all", smooth: bool = True, smoothing_args: Dict[str, Any] = None,
                                          ) -> Tuple[Union[List[NDArray[float]], List[List[NDArray[float]]]], List, List[List[int]]]:
        agents_polarisation = self.compute_agent_polarisation(smooth=smooth, smoothing_args=smoothing_args)

        preds_bout_evasion_polarisation_metric = []
        preds_lr_info = []
        preds_lr_window_bounds = []
        for pid in range(self.n_preds):
            bout_evasion_polarisation_metric = np.full(len(self.pred_bout_bounds_filtered[pid]), -1.).tolist() if compute_at != "all" else []
            lr_info = []
            lr_window_bounds = []
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid])):
                if compute_at == "all" or np.all(np.array(self.bout_evasion_start_ids[pid][bout_id]) >= 0):
                    bout_start, bout_end = self.pred_bout_bounds_filtered[pid][bout_id]

                    if compute_at == "end":
                        polarisation = []
                        for evasion_end in bout_start + self.bout_evasion_end_ids[pid][bout_id]:
                            polarisation.append(agents_polarisation[evasion_end])
                    elif compute_at == "middle":
                        polarisation = []
                        for evasion_id in range(len(self.bout_evasion_start_ids[pid][bout_id])):
                            evasion_middle = int(bout_start + (self.bout_evasion_start_ids[pid][bout_id][evasion_id] + self.bout_evasion_end_ids[pid][bout_id][evasion_id]) / 2)
                            polarisation.append(agents_polarisation[evasion_middle])
                    elif compute_at == "all":
                        polarisation = agents_polarisation[bout_start:bout_end]
                        if fit and np.all(np.array(self.bout_evasion_start_ids[pid][bout_id]) >= 0):
                            evasion_lr_window_bounds = []
                            evasion_lr_info = []
                            for evasion_id in range(len(self.bout_evasion_start_ids[pid][bout_id])):
                                polarisation_to_fit = polarisation[self.bout_evasion_start_ids[pid][bout_id][evasion_id]:self.bout_evasion_end_ids[pid][bout_id][evasion_id]]
                                timestamps_to_fit = self.timestamps[bout_start:bout_end][self.bout_evasion_start_ids[pid][bout_id][evasion_id]:self.bout_evasion_end_ids[pid][bout_id][evasion_id]]
                                if fit_for != "all":
                                    #window_bound = np.argmin(polarisation_to_fit[1:]) + 1
                                    #if window_bound <= 2:
                                    #    window_bound = len(polarisation_to_fit) - 1
                                    K = 4
                                    possible_bounds = np.argsort(polarisation_to_fit)[:K]
                                    possible_bounds = possible_bounds[possible_bounds > 2]
                                    if len(possible_bounds) > 0:
                                        window_bound = possible_bounds[0]
                                    else:
                                        window_bound = np.max(np.argsort(polarisation_to_fit)[:K])

                                    polarisation_to_fit = polarisation_to_fit[:window_bound + 1]
                                    timestamps_to_fit = timestamps_to_fit[:window_bound + 1]
                                    evasion_lr_window_bounds.append(window_bound)
                                else:
                                    evasion_lr_window_bounds.append(len(polarisation_to_fit))
                                evasion_lr_info.append(fit_lr_to_timeseries(timestamps_to_fit, polarisation_to_fit))
                            lr_window_bounds.append(evasion_lr_window_bounds)
                            lr_info.append(evasion_lr_info)
                        else:
                            lr_info.append(None)
                            lr_window_bounds.append(-1)
                    else:
                        raise ValueError(f"Invalid compute_at value: {compute_at}")

                    if compute_at != "all":
                        bout_evasion_polarisation_metric[bout_id] = polarisation
                    else:
                        bout_evasion_polarisation_metric.append(polarisation)

            preds_bout_evasion_polarisation_metric.append(bout_evasion_polarisation_metric)
            preds_lr_info.append(lr_info)
            preds_lr_window_bounds.append(lr_window_bounds)

        return preds_bout_evasion_polarisation_metric, preds_lr_info, preds_lr_window_bounds

    def detect_isolated_agents(self, dbscan_eps: float = 0.15):
        print(f"Detecting isolated using DBSCAN with eps={dbscan_eps}")
        agent_dist_to_nn = transpose_list_of_arrays(self.compute_agent_distance_to_nearest_neighbor())

        preds_isolated_individuals = []
        for pid in range(self.n_preds):
            isolated_individuals = []
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid])):
                bout_name = self.pred_bout_ids_filtered[pid][bout_id]
                bout_start, bout_end = self.pred_bout_bounds_filtered[pid][bout_id]
                bout_isolated_individuals = []
                for tid in range(bout_start, bout_end):
                    data = agent_dist_to_nn[tid]
                    dbscan = sklearn.cluster.DBSCAN(eps=dbscan_eps)
                    outliers = dbscan.fit_predict(data)
                    bout_isolated_individuals.append([outlier[0] for outlier in np.argwhere(outliers == -1)])
                isolated_individuals.append(bout_isolated_individuals)
            preds_isolated_individuals.append(isolated_individuals)

        self.preds_isolated_individuals = preds_isolated_individuals

    def compute_agents_rel_pos(self):
        print(f"Computing agent position relative to school and predator")
        preds_agents_rel_pos = []
        self.rel_pos_steps_back = []
        com_vels = self.compute_agent_com_velocity()
        for pid in range(self.n_preds):
            agents_rel_pos = []
            self.rel_pos_steps_back.append([])
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid])):
                bout_start, bout_end = self.pred_bout_bounds_filtered[pid][bout_id]
                evasion_agents_rel_pos = []
                evasion_rel_pos_steps_back = []
                for evasion_id in range(len(self.bout_evasion_start_ids[pid][bout_id])):
                    evasion_start = bout_start + self.bout_evasion_start_ids[pid][bout_id][evasion_id] if self.bout_evasion_start_ids[pid][bout_id][evasion_id] is not None else bout_start

                    bout_agents_rel_pos = []
                    steps_back = int(self.avg_fs/2)
                    evasion_rel_pos_steps_back.append(min([steps_back, evasion_start - bout_start]))
                    for tid in [evasion_start, evasion_start - evasion_rel_pos_steps_back[-1]]:

                        com_pos = self.agent_com[tid]
                        com_vel_vec = com_vels[tid] - com_pos

                        dd = map(lambda x: np.linalg.norm(x), transpose_list_of_arrays(self.agent_data_arrs)[tid] - com_pos.reshape((1, -1)))
                        max_dd = np.max(list(dd))

                        rel_pos_to_com = []
                        for aid in range(self.n_agents):
                            agent_pos_rel_to_com = self.agents_data[aid][tid] - com_pos
                            rel_pos_to_com.append(np.dot(com_vel_vec, agent_pos_rel_to_com) / (np.linalg.norm(com_pos) * np.linalg.norm(agent_pos_rel_to_com)))

                        ######### school division by bulk and edges #######################
                        rel_pos_to_school = []
                        for aid in range(self.n_agents):
                            a = self.agents_data[aid][tid]
                            rel_pos_to_school.append(int(sum((a - com_pos) * (a - com_pos)) < (max_dd / 3) * (max_dd / 3)))  # if true(1)-inside, false(0)-on the edges

                        edges_all = np.array(rel_pos_to_school) == 0
                        edges_front = np.logical_and(np.array(rel_pos_to_com) > 0.5, np.array(rel_pos_to_school) == 0)
                        edges_back = np.logical_and(np.array(rel_pos_to_com) < -0.5, np.array(rel_pos_to_school) == 0)
                        edges_side = np.logical_and(np.logical_and(edges_all, np.logical_not(edges_back)), np.logical_not(edges_front))
                        bulk = np.array(rel_pos_to_school) == 1

                        rel_pos = np.ones_like(rel_pos_to_com).astype(int)
                        rel_pos[edges_back] = 0
                        rel_pos[edges_side] = 2
                        rel_pos[bulk] = 3

                        bout_agents_rel_pos.append(rel_pos.tolist())
                    evasion_agents_rel_pos.append(bout_agents_rel_pos)
                agents_rel_pos.append(evasion_agents_rel_pos)
                self.rel_pos_steps_back[pid].append(evasion_rel_pos_steps_back)
            preds_agents_rel_pos.append(agents_rel_pos)

        self.preds_agents_rel_pos = preds_agents_rel_pos

    def compute_agent_rel_angular_pos(self):
        print(f"Computing agent angular position relative to predator velocity vector")
        preds_agents_rel_pos = []
        v_pred = self.compute_predator_velocity()
        for pid in range(self.n_preds):
            r_prey = [self.agent_data_arrs[aid] - self.pred_data_arrs[pid] for aid in range(self.n_agents)]
            agents_rel_pos = []
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid])):
                if np.all(np.array(self.bout_evasion_start_ids[pid][bout_id]) >= 0):
                    bout_start, bout_end = self.pred_bout_bounds_filtered[pid][bout_id]
                    evasion_agents_rel_pos = []
                    for evasion_id in range(len(self.bout_evasion_start_ids[pid][bout_id])):
                        evasion_start = bout_start + self.bout_evasion_start_ids[pid][bout_id][evasion_id]
                        evasion_end = bout_start + self.bout_evasion_end_ids[pid][bout_id][evasion_id]
                        bout_agents_rel_pos = []
                        for aid in range(self.n_agents):
                            bout_agent_rel_pos = []
                            for tid in range(evasion_end - evasion_start):
                                bout_agent_rel_pos.append(np.dot(r_prey[aid][evasion_start:evasion_end][tid], v_pred[pid][evasion_start:evasion_end][tid].T) / (np.linalg.norm(r_prey[aid][evasion_start:evasion_end][tid]) * np.linalg.norm(v_pred[pid][evasion_start:evasion_end][tid])))
                            bout_agents_rel_pos.append(np.array(bout_agent_rel_pos))
                        evasion_agents_rel_pos.append(bout_agents_rel_pos)
                else:
                    evasion_agents_rel_pos = None
                agents_rel_pos.append(evasion_agents_rel_pos)
            preds_agents_rel_pos.append(agents_rel_pos)

        return preds_agents_rel_pos

    def write_bout_info(self, output_path: str, exp_plotter_args: Dict[str, Any],
                        smooth_metrics: bool = True, smoothing_args: Dict[str, Any] = None,
                        mark_speed_spike: bool = False, speed_spike_threshold: float = 10.,
                        rel_pos_at_bout_start: bool = True, with_plots: bool = True, with_csv: bool = True,
                        with_hdf5: bool = False, manual_annotations: str = "", specific_bout: List[str] = None) -> None:
        exp_plotter = RoundPlotter(self, **exp_plotter_args)
        com_speed = self.compute_agent_com_speed()
        preds_speed = self.compute_predator_speed(smooth=True)
        preds_speed_unsmoothed = self.compute_predator_speed()
        preds_acc = self.compute_predator_acceleration(smooth=False)
        preds_attack_angle = self.compute_predator_attack_angle(smooth=False)
        preds_n_preys_behind = self.compute_n_preys_behind_predator()
        preds_straightness_evasion = self.compute_bout_evasion_straightness_metric()
        preds_straightness_bout = self.compute_bout_evasion_straightness_metric(during_evasion=False)
        preds_dist_to_com = self.compute_predator_distance_to_agent_com()
        agent_rel_pos_to_pred_vel = self.compute_agent_rel_angular_pos()

        convexity = self.compute_bout_evasion_convexity(compute_at="all")
        polarisation, polarisation_lr_info, polarisation_lr_window = self.compute_bout_evasion_polarisation(compute_at="all", smooth=smooth_metrics, smoothing_args=smoothing_args, fit_for="min")
        circularity, circularity_lr_info = self.compute_bout_evasion_circularity(all_timepoints=True, smooth=smooth_metrics, smoothing_args=smoothing_args, fit_for="max", fit_windows=polarisation_lr_window)

        polarisation_unsmoothed, _, _ = self.compute_bout_evasion_polarisation(compute_at="all", smooth=False, fit_for="min")
        circularity_unsmoothed, _ = self.compute_bout_evasion_circularity(all_timepoints=True, smooth=False)

        output_hdf5_file = f"{'/'.join(output_path.split('/')[:-2])}/bout_info.h5"

        #if os.path.isfile(output_hdf5_file) and with_hdf5:  # Empty the file if it already exists
        #    f = open(output_hdf5_file, "w+")
        #    f.close()
        if with_hdf5 and manual_annotations != "" and os.path.exists(manual_annotations):
            print("--->Including manual annotation in HDF5")
            manual_annotations_df = pd.read_excel(manual_annotations)
            manual_annotations_df = manual_annotations_df[manual_annotations_df["Experiment ID"] == int(self.experiment_id)]

        for pid_in_bout in range(self.n_preds):
            for bout_id in range(len(self.pred_bout_bounds_filtered[pid_in_bout])):

                bout_start, bout_end = self.pred_bout_bounds_filtered[pid_in_bout][bout_id]
                bout_unique_id = self.pred_bout_ids_filtered[pid_in_bout][bout_id]
                if specific_bout is None or bout_unique_id in specific_bout:
                    evasion_detected = True if np.all(np.array(self.bout_evasion_start_ids[pid_in_bout][bout_id]) >= 0) else False

                    if with_hdf5:
                        # HDF5 file
                        output_hdf5 = h5py.File(output_hdf5_file, 'a', libver='latest')
                        print(f"Writing bout data {self.pred_bout_ids_filtered[pid_in_bout][bout_id]} to {output_hdf5_file}...")

                        experiment_group = output_hdf5.require_group(self.experiment_id)
                        round_group = experiment_group.require_group(self.round_name)
                        bout_group = round_group.create_group(bout_unique_id)

                        # Bout characteristics
                        bout_characteristics_group = bout_group.create_group('bout_characteristics')
                        bout_characteristics_group.create_dataset('bout_id', dtype='S10', data=[bout_unique_id.encode("ascii", "ignore")])
                        bout_characteristics_group.create_dataset('bout_timestamps', dtype='f', data=self.timestamps[bout_start:bout_end])
                        bout_characteristics_group.create_dataset('bout_duration_secs', dtype='f', data=self.timestamps[bout_end] - self.timestamps[bout_start])
                        bout_characteristics_group.create_dataset('bout_duration_without_margin_secs', dtype='f', data=self.timestamps[bout_start:bout_end][-self.margin] - self.timestamps[bout_start:bout_end][self.margins[pid_in_bout][bout_id][0]])
                        bout_characteristics_group.create_dataset('predator_in_arena_duration_secs', dtype='f', data=self.timestamps[bout_end - (self.margin - self.margins[pid_in_bout][bout_id][1])] - self.timestamps[bout_start])
                        bout_characteristics_group.create_dataset('bout_framerate', dtype='f', data=self.avg_fs)
                        bout_characteristics_group.create_dataset('prey_trajectory', dtype='f', data=[self.agent_data_arrs[aid][bout_start:bout_end] for aid in range(self.n_agents)])
                        pred_data_arrs = [np.copy(self.pred_data_arrs[pid]) for pid in range(self.n_preds)]
                        pred_data_arrs[pid_in_bout][bout_end - (self.margin - self.margins[pid_in_bout][bout_id][1]):bout_end] = pred_data_arrs[pid_in_bout][bout_end - (self.margin - self.margins[pid_in_bout][bout_id][1])]
                        pred_trajectory = [pred_data_arrs[pid][bout_start:bout_end] for pid in range(self.n_preds)]
                        bout_characteristics_group.create_dataset('predator_trajectory', dtype='f', data=pred_trajectory)
                        bout_characteristics_group.create_dataset('evasion_detected', dtype='i', data=len(self.bout_evasion_start_ids[pid_in_bout][bout_id]) if evasion_detected else 0)
                        bout_characteristics_group.create_dataset('evasion_start', dtype='i', data=self.bout_evasion_start_ids[pid_in_bout][bout_id] if evasion_detected else -1)
                        bout_characteristics_group.create_dataset('evasion_end', dtype='i', data=self.bout_evasion_end_ids[pid_in_bout][bout_id] if evasion_detected else -1)
                        bout_characteristics_group.create_dataset('evasion_start_timestamp', dtype='f', data=self.bout_evasion_start_times[pid_in_bout][bout_id] if evasion_detected else -1)
                        bout_characteristics_group.create_dataset('evasion_end_timestamp', dtype='f', data=self.bout_evasion_end_times[pid_in_bout][bout_id] if evasion_detected else -1)
                        bout_characteristics_group.create_dataset('inside_arena_bout_end', dtype='i', data=bout_end - bout_start - (self.margin - self.margins[pid_in_bout][bout_id][1]))
                        bout_characteristics_group.create_dataset('inside_arena_bout_end_timestamp', dtype='f', data=self.timestamps[bout_end - (self.margin - self.margins[pid_in_bout][bout_id][1])])
                        bout_characteristics_group.create_dataset('in_convex_hull_start', dtype='i', data=self.pred_enters_school_id[pid_in_bout][bout_id] if len(self.pred_enters_school_id[pid_in_bout][bout_id]) > 0 else -1)
                        bout_characteristics_group.create_dataset('in_convex_hull_end', dtype='i', data=self.pred_leaves_school_id[pid_in_bout][bout_id] if len(self.pred_leaves_school_id[pid_in_bout][bout_id]) > 0 else -1)
                        bout_characteristics_group.create_dataset('in_convex_hull_start_timestamp', dtype='f', data=self.pred_enters_school_timestamps[pid_in_bout][bout_id] if len(self.pred_enters_school_timestamps[pid_in_bout][bout_id]) > 0 else -1)
                        bout_characteristics_group.create_dataset('in_convex_hull_end_timestamp', dtype='f', data=self.pred_leaves_school_timestamps[pid_in_bout][bout_id] if len(self.pred_leaves_school_timestamps[pid_in_bout][bout_id]) > 0 else -1)
                        bout_characteristics_group.create_dataset('predator_intersects_convex_hull', dtype='i',data=1 if len(self.pred_enters_school_id[pid_in_bout][bout_id]) > 0 else 0)
                        # fountain detection and score manual/automatic....
                        bout_characteristics_group.create_dataset('isolated_individual_detected', dtype='i', data=1 if np.any([len(self.preds_isolated_individuals[pid_in_bout][bout_id][tid]) > 0 for tid in range(bout_end - bout_start)]) else 0)

                        # Prey characteristics
                        prey_characteristics_group = bout_group.create_group('prey_characteristics')
                        prey_characteristics_group.create_dataset('circularity', dtype='f', data=circularity[pid_in_bout][bout_id] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('convexity', dtype='f', data=convexity[pid_in_bout][bout_id] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('polarisation', dtype='f', data=polarisation[pid_in_bout][bout_id] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('circularity_raw', dtype='f', data=circularity_unsmoothed[pid_in_bout][bout_id] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('polarisation_raw', dtype='f', data=polarisation_unsmoothed[pid_in_bout][bout_id] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('circularity_lr_slope', dtype='f', data=[circularity_lr_info[pid_in_bout][bout_id][evasion_id][1] for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id]))] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('polarisation_lr_slope', dtype='f', data=[polarisation_lr_info[pid_in_bout][bout_id][evasion_id][1] for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id]))] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('circularity_lr_intercept', dtype='f', data=[circularity_lr_info[pid_in_bout][bout_id][evasion_id][0] for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id]))] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('polarisation_lr_intercept', dtype='f', data=[polarisation_lr_info[pid_in_bout][bout_id][evasion_id][0] for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id]))] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('circularity_lr_window_fit_bound_values', dtype='f', data=[[circularity_lr_info[pid_in_bout][bout_id][evasion_id][1] * (self.bout_evasion_start_times[pid_in_bout][bout_id][evasion_id]) + circularity_lr_info[pid_in_bout][bout_id][evasion_id][0],
                                                                                                                              circularity_lr_info[pid_in_bout][bout_id][evasion_id][1] * (self.timestamps[bout_start:bout_end][polarisation_lr_window[pid_in_bout][bout_id][evasion_id] + 1 + self.bout_evasion_start_ids[pid_in_bout][bout_id][evasion_id]]) + circularity_lr_info[pid_in_bout][bout_id][evasion_id][0]] for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id]))] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('circularity_lr_window_bound_values', dtype='f', data=[[circularity[pid_in_bout][bout_id][self.bout_evasion_start_ids[pid_in_bout][bout_id][evasion_id]],
                                                                                                                             circularity[pid_in_bout][bout_id][polarisation_lr_window[pid_in_bout][bout_id][evasion_id] + self.bout_evasion_start_ids[pid_in_bout][bout_id][evasion_id] + 1]] for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id]))] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('polarisation_lr_window_fit_bound_values', dtype='f', data=[[polarisation_lr_info[pid_in_bout][bout_id][evasion_id][1] * (self.bout_evasion_start_times[pid_in_bout][bout_id][evasion_id]) + polarisation_lr_info[pid_in_bout][bout_id][evasion_id][0],
                                                                                                                               polarisation_lr_info[pid_in_bout][bout_id][evasion_id][1] * (self.timestamps[bout_start:bout_end][polarisation_lr_window[pid_in_bout][bout_id][evasion_id] + 1 + self.bout_evasion_start_ids[pid_in_bout][bout_id][evasion_id]]) + polarisation_lr_info[pid_in_bout][bout_id][evasion_id][0]] for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id]))] if evasion_detected else np.nan)
                        prey_characteristics_group.create_dataset('polarisation_lr_window_bound_values', dtype='f', data=[[polarisation[pid_in_bout][bout_id][self.bout_evasion_start_ids[pid_in_bout][bout_id][evasion_id]],
                                                                                                                              polarisation[pid_in_bout][bout_id][polarisation_lr_window[pid_in_bout][bout_id][evasion_id] + self.bout_evasion_start_ids[pid_in_bout][bout_id][evasion_id] + 1]] for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id]))] if evasion_detected else np.nan)

                        # Isolates characteristics
                        isolates_characteristics_group = bout_group.create_group('isolates_characteristics')
                        isolates_characteristics_group.create_dataset('isolated_individual_ids', dtype='i', data=flatten([self.preds_isolated_individuals[pid_in_bout][bout_id][tid] for tid in range(bout_end - bout_start) if len(self.preds_isolated_individuals[pid_in_bout][bout_id][tid]) > 0]) if evasion_detected else -1)
                        isolates_characteristics_group.create_dataset('isolated_individual_timeframes', dtype='i', data=flatten([[tid for _ in range(len(self.preds_isolated_individuals[pid_in_bout][bout_id][tid]))] for tid in range(bout_end - bout_start) if len(self.preds_isolated_individuals[pid_in_bout][bout_id][tid]) > 0]) if evasion_detected else -1)

                        isolates_characteristics_group.create_dataset('isolated_individual_relative_positions', dtype='i', data=[flatten([[self.preds_agents_rel_pos[pid_in_bout][bout_id][evasion_id][0 if rel_pos_at_bout_start else 1][isolate] for isolate in self.preds_isolated_individuals[pid_in_bout][bout_id][tid]] for tid in range(bout_end - bout_start) if len(self.preds_isolated_individuals[pid_in_bout][bout_id][tid]) > 0]) for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id]))] if evasion_detected else -1)
                        angular_pos_group = isolates_characteristics_group.create_group('isolated_individual_angular_position_wrt_pred_speed')
                        for evasion_id in range(len(self.bout_evasion_start_ids[pid_in_bout][bout_id])):
                            angular_pos_group.create_dataset(f'evasion_{evasion_id}', dtype='f', data=agent_rel_pos_to_pred_vel[pid_in_bout][bout_id][evasion_id] if evasion_detected else np.nan)

                        # Predator characteristics
                        pred_characteristics_group = bout_group.create_group('predator_characteristics')
                        pred_characteristics_group.create_dataset('predator_positions', dtype='f', data=self.pred_data_arrs[pid_in_bout][bout_start:bout_end])
                        pred_speed_bout = np.copy(preds_speed[pid_in_bout][bout_start:bout_end])
                        pred_speed_bout[-(self.margin - self.margins[pid_in_bout][bout_id][1]):] = np.nan
                        pred_characteristics_group.create_dataset('predator_speed', dtype='f', data=pred_speed_bout)
                        pred_speed_unsmoothed_bout = np.copy(preds_speed_unsmoothed[pid_in_bout][bout_start:bout_end])
                        pred_speed_unsmoothed_bout[-(self.margin - self.margins[pid_in_bout][bout_id][1]):] = np.nan
                        pred_characteristics_group.create_dataset('predator_speed_raw', dtype='f', data=pred_speed_unsmoothed_bout)
                        pred_attack_angle_bout = np.copy(preds_attack_angle[pid_in_bout][bout_start:bout_end])
                        pred_attack_angle_bout[-(self.margin - self.margins[pid_in_bout][bout_id][1]):] = np.nan
                        pred_characteristics_group.create_dataset('predator_position_attack_angle', dtype='f', data=pred_attack_angle_bout)
                        pred_dist_to_com_bout = np.copy(preds_dist_to_com[pid_in_bout][bout_start:bout_end])
                        pred_dist_to_com_bout[-(self.margin - self.margins[pid_in_bout][bout_id][1]):] = np.nan
                        pred_characteristics_group.create_dataset('predator_distance_to_com', dtype='f', data=pred_dist_to_com_bout)
                        pred_characteristics_group.create_dataset('predator_attack_straightness_evasion', dtype='f', data=preds_straightness_evasion[pid_in_bout][bout_id] if evasion_detected else np.nan)
                        pred_characteristics_group.create_dataset('predator_attack_straightness_bout', dtype='f', data=preds_straightness_bout[pid_in_bout][bout_id])

                        #Manual Annotations
                        if manual_annotations != "" and os.path.exists(manual_annotations):
                            manual_annotations_bout = manual_annotations_df[manual_annotations_df['Bout ID'] == bout_unique_id]

                            bout_characteristics_group.create_dataset('excluded', dtype='i', data=manual_annotations_bout['Excluded'])
                            bout_characteristics_group.create_dataset('manual_evasion_detected', dtype='i', data=manual_annotations_bout['Evasion Detected'].values.astype(int))

                            n_evasions_detected = int(manual_annotations_bout['Evasion Detected'].values.astype(int)[0])

                            manual_fountain_detected = manual_annotations_bout['Fountain Detected (Manual)'].values
                            prey_characteristics_group.create_dataset('manual_fountain_detected', dtype='f', data=manual_fountain_detected.astype(float) if n_evasions_detected < 2 else np.array(manual_fountain_detected[0].split(',')).astype(float))

                            manual_splitting_score = manual_annotations_bout['Manual Splitting Score'].values
                            prey_characteristics_group.create_dataset('manual_splitting_score', dtype='i', data=manual_splitting_score.astype(int) if n_evasions_detected < 2 else np.array(manual_splitting_score[0].split(',')).astype(int))

                            manual_arches_score = manual_annotations_bout['Manual Arches Score'].values
                            prey_characteristics_group.create_dataset('manual_arches_score', dtype='f', data=manual_arches_score.astype(float) if n_evasions_detected < 2 else np.array(manual_arches_score[0].split(',')).astype(float))

                            manual_reunition_score = manual_annotations_bout['Manual Reunition Score'].values
                            prey_characteristics_group.create_dataset('manual_reunition_score', dtype='i', data=manual_reunition_score.astype(int) if n_evasions_detected < 2 else np.array(manual_reunition_score[0].split(',')).astype(int))

                        output_hdf5.close()

                    if with_csv or with_plots:
                        bout_output_path = f"{output_path}/{self.pred_bout_ids_filtered[pid_in_bout][bout_id]}"
                        if not os.path.exists(bout_output_path):
                            os.makedirs(bout_output_path)

                    if with_csv:
                        print(f"Writing bout {self.pred_bout_ids_filtered[pid_in_bout][bout_id]}...")

                        # CSV file
                        output_csv = f"{bout_output_path}/{self.pred_bout_ids_filtered[pid_in_bout][bout_id]}.csv"

                        if os.path.isfile(output_csv):  # Empty the file if it already exists
                            f = open(output_csv, "w+")
                            f.close()

                        with open(output_csv, 'a') as output_file:
                            header = ",".join(["timestep", "timestamp", "coms", "circularity", "circularity_raw", "convexity", "polarisation", "polarisation_raw"])
                            for aid in range(self.n_agents):
                                header = ",".join([header, f"x{aid}", f"y{aid}"])
                            for pid in range(self.n_preds):
                                header = ",".join([header, f"prx{pid}", f"pry{pid}",
                                                           f"prs{pid}", f"pra{pid}", f"praa{pid}", f"prnpb{pid}"])
                            output_file.write(f"{header}\n")

                            for idx in range(bout_start, bout_end):
                                line = ",".join([str(self.timesteps[idx]), str(self.timestamps[idx]), str(com_speed[idx]),
                                                 str(circularity[pid_in_bout][bout_id][idx - bout_start]),
                                                 str(circularity_unsmoothed[pid_in_bout][bout_id][idx - bout_start]),
                                                 str(convexity[pid_in_bout][bout_id][idx - bout_start]),
                                                 str(polarisation[pid_in_bout][bout_id][idx - bout_start]),
                                                 str(polarisation_unsmoothed[pid_in_bout][bout_id][idx - bout_start])])
                                for aid in range(self.n_agents):
                                    line = ",".join([line, str(self.agents_data[aid][idx][0]), str(self.agents_data[aid][idx][1])])
                                for pid in range(self.n_preds):
                                    line = ",".join([line, str(self.preds_data[pid][idx][0]), str(self.preds_data[pid][idx][1]),
                                                           str(preds_speed[pid][idx]), str(preds_acc[pid][idx]),
                                                           str(preds_attack_angle[pid][idx]), str(preds_n_preys_behind[pid][idx])])
                                output_file.write(f"{line}\n")
                    if with_plots:
                        # Video
                        # change to single bout
                        exp_plotter.plot_single_bout(bout_id=self.pred_bout_ids_filtered[pid_in_bout][bout_id], show_com=True, save=True, show=False,
                                                     smoothing_args=smoothing_args,
                                                     mark_speed_spike=mark_speed_spike, speed_spike_threshold=speed_spike_threshold,
                                                     out_file_path=f"{bout_output_path}/bout_divisions_{self.pred_bout_ids_filtered[pid_in_bout][bout_id]}.mp4")

    def write_round_info(self, output_path: str, exp_plotter_args: Dict[str, Any],):
        exp_plotter = RoundPlotter(self, **exp_plotter_args)

        exp_plotter.plot_bout_division(save=True, show=False, out_file_path=f"{output_path}/bout_divisions_{self.round_id}.mp4")

if __name__ == "__main__":
    #find CoBeHumanExperimentsData/ -name '*.zip' -exec sh -c 'unzip -d "${1%.*}" "$1"' _ {} \;

    round_id = "2431419351"
    round_types = ["P1", "P2", "Shared", "P1R1", "P1R2", "P1R3"]
    round_type_id = 4
    file_path = f"./CoBeHumanExperimentsData/{round_id}/{round_types[round_type_id-1] if round_type_id < 4 else round_types[round_type_id-1][:2].upper()}/{round_id}_{round_types[round_type_id-1][:2].upper() if round_type_id < 4 else round_types[round_type_id-1]}.csv"

    if not os.path.exists(file_path):
        file_path = f"./CoBeHumanExperimentsData/{round_id}/{round_types[round_type_id-1][:2].upper()}/{round_id}_{round_types[round_type_id-1][:2].upper()}.csv"

    if not os.path.exists(file_path):
        file_path = f"./CoBeHumanExperimentsData/{round_id}/{round_types[round_type_id-1][:2].upper()}/{round_id}_{round_types[round_type_id-1][:2]}_{round_types[round_type_id - 1][2:]}.csv"

    exp = Round(file_path, n_preds=2 if round_type_id == 3 else 1, center=(0, 0),
                dist_tolerance=0.7, margin=80, min_bout_length=170,
                speed_tolerance=0.15, speed_threshold=0.475, absolute_speed_threshold=6.65, #0.15, 5., 70.
                bout_ids_to_remove=None, evasion_pred_dist_to_com_limit=None, evasion_vel_angle_change_limit=None, suffix=round_types[round_type_id - 1][1:])
    #exp.compute_bout_evasion_fountain_metric(method="convexhull")
    exp_plotter = RoundPlotter(exp, mac=True)
    #exp_plotter.plot_metrics(time_window_dur=2, smoothing_args={'kernel': gaussian, 'window_size': 100}, show_com=True, show_pred_vel_vector=True, #save=True, # saving does not seem to work yet, out_file_path=f"./CoBeHumanExperimentsDataAnonymized/{round_id}/{round_types[round_type_id-1]}/{round_id}_{round_types[round_type_id-1][:2].upper()}.mp4",
    #                        )

    #exp_plotter.plot_predator_acc_smoothings(time_window_dur=2, window_size=40, show_com=True)

    #exp_plotter.plot_bout_trajectories()
    #exp_plotter.plot_bout_trajectories(discarded=True, filter_number=0)  # minimum bout length filter
    #exp_plotter.plot_bout_trajectories(discarded=True, filter_number=1)  # speed filter
    #exp_plotter.plot_bout_trajectories(discarded=True, filter_number=2)  # absolute speed filter
    ##exp_plotter.plot_bout_trajectories(discarded=True, filter_number=3)  # manual removal by ID

    #exp_plotter.plot_bout_division(show_com=True, time_window_dur=20., save=False, out_file_path=f"bout_divisions_{round_id}_{round_types[round_type_id - 1]}.mp4")
    #exp.write_bout_info(output_path='.', exp_plotter_args={'mac': True})
    bout_id = "1_1R1"
    exp_plotter.plot_single_bout(bout_id=bout_id, with_metrics=True, save=False, out_file_path=f"/Users/Ghadi_1/Desktop/{round_id}_{bout_id}.gif",
                                 color_agents_by_rel_pos=True, rel_pos_at_evasion_start=False, plot_com_vel_vec=True)

    exp_plotter.plot_bout_metric(metric=exp.compute_predator_attack_angle(smooth=True), reference_times=exp.bout_evasion_start_times, reference_ids=exp.bout_evasion_start_ids)
    exp_plotter.plot_bout_metric_static(metric=exp.compute_bout_evasion_straightness_metric(), metric_name="straightness", overlay_bouts=True)
    exp_plotter.plot_bout_metric_static(metric=exp.compute_bout_evasion_straightness_metric(), metric_name="straightness", overlay_bouts=False)
    exp_plotter.plot_bout_metric(metric=exp.compute_predator_attack_angle(smooth=True), metric_name='Predator attack angle [degrees]',
                                 reference_times=exp.bout_evasion_start_times, reference_ids=exp.bout_evasion_start_ids, reference_time_name='evasion start [s]',
                                 overlay_bouts=True)
    exp_plotter.plot_bout_metric(metric=exp.compute_predator_distance_to_agent_com(), metric_name='Predator distance to agent COM',
                                 reference_times=exp.bout_evasion_start_times, reference_ids=exp.bout_evasion_start_ids, reference_time_name='evasion start [s]',
                                 overlay_bouts=True)
    exp_plotter.plot_bout_metric(metric=exp.compute_predator_to_agent_com_speed_ratio(), metric_name='Predator to agent COM speed ratio',
                                 reference_times=exp.bout_evasion_start_times, reference_ids=exp.bout_evasion_start_ids, reference_time_name='evasion start [s]',
                                 overlay_bouts=True)

