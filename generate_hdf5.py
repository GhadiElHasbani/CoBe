from rounds_manager import RoundsManager

rm = RoundsManager(input_path="./CoBeHumanExperimentsData", output_path="./database")

margin = 80
exp_args = {'center': (0, 0),
            'dist_tolerance': 0.7, 'margin': margin, 'min_bout_length':  2*margin + 10,
            'speed_tolerance': 0.15, 'speed_threshold': 0.475, 'absolute_speed_threshold': 6.65,
            'bout_ids_to_remove': None,
            #'evasion_pred_dist_to_com_limit': None, 'evasion_vel_angle_change_limit': None
            }

exp_plotter_args = {'mac': True}
specific_rounds = {"P1": 0, "P2": 1, "SH": 2, "P1R1": 3, "P1R2": 4, "P1R3": 5}

rm.write_bout_info(exp_args=exp_args, exp_plotter_args=exp_plotter_args,
                   manual_annotations="bout_info.xlsx",
                   with_plots=False,
                   with_csv=False,
                   with_hdf5=True,
                   )
