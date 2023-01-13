import numpy as np
import pandas as pd
from src.learning_model.dataset.data_set import DataSet
from src.learning_model.dataset.features.real import DataReal


def get_cantilever_data(clusters_of_interest=[1]):
    n_clusters = len(clusters_of_interest)
    data_path = "../data/cantilever/1538 Points/"
    input_data = pd.read_csv(data_path + "Inputs.csv")
    input_data = input_data.drop(columns="M_H4")
    output_data = pd.read_csv(data_path + "Outputs.csv")
    n_points, d_design = input_data.shape
    clustering = pd.read_csv(data_path + "Mode Clustering Sander/spectral_deform_6.csv")
    cluster_idx = np.empty((n_points, n_clusters), dtype=int)
    for icluster, cluster_of_interest in enumerate(clusters_of_interest):
        for ipoint in range(n_points):
            try:
                cluster_idx[ipoint, icluster] = np.where(
                    clustering[["M1", "M2", "M3", "M4", "M5", "M6"]].iloc[ipoint]
                    == cluster_of_interest
                )[0][0]
            except IndexError:
                cluster_idx[ipoint] = -1

    valid_points = np.where(np.prod(cluster_idx != -1, axis=1))[0]
    design_variables = {}
    for column in input_data.columns:
        design_variables[column] = DataReal.from_data(
            input_data[column].to_numpy()[valid_points], column
        )

    performance_attributes = {}
    for icluster, cluster_of_interest in enumerate(clusters_of_interest):
        perf_attr_array = np.empty((len(valid_points), 2))
        for ipoint, point_idx in enumerate(valid_points):
            cluster_entry = cluster_idx[point_idx, icluster] + 1
            column_names = ["M%d_F" % cluster_entry, "M%d_RFY" % cluster_entry]
            perf_attr_array[ipoint] = output_data.iloc[point_idx][column_names]

        performance_attributes["log_M_F%d" % cluster_of_interest] = DataReal.from_data(
            np.log(perf_attr_array[:, 0]), "log_M_F%d" % cluster_of_interest
        )
        performance_attributes["log_M_RF%d" % cluster_of_interest] = DataReal.from_data(
            np.log(np.abs(perf_attr_array[:, 1])), "log_M_RF%d" % cluster_of_interest
        )
    dataset = DataSet.from_features_list(
        list(design_variables.values()), list(performance_attributes.values())
    )
    return dataset


def get_log_modal_mass_y(
    reaction_force_y: np.ndarray, frequency: np.ndarray
) -> np.ndarray:
    log_modal_mass = 2 * np.log(np.abs(reaction_force_y)) - 4 * np.log(
        2 * np.pi * frequency
    )
    return log_modal_mass


def get_spiral_data(num_modes: int = 3, use_clustering=False):
    data_path = "../data/spiral/10513 points/"
    input_data = pd.read_csv(data_path + "Inputs.csv", index_col="design")
    # Apply log to columns such that they are more uniform
    apply_log = ["cs_half_width", "cs_half_height", "spiral_turns", "cs_scale"]
    input_data[apply_log] = np.log(input_data[apply_log])
    output_data = pd.read_csv(data_path + "Outputs.csv", index_col="design")
    num_modes_total = 12
    freq_columns = [f"M{i+1}_F" for i in range(num_modes_total)]
    reaction_force_columns = [f"M{i+1}_RFY" for i in range(num_modes_total)]
    freqs = output_data[freq_columns]
    if use_clustering:
        f = np.load(data_path + "permutation.npz")
        design_idx, branch_idx, mode_idx = (
            f["design_idx"],
            f["branch_idx"],
            f["mode_idx"],
        )
        modes_of_interest = np.empty((output_data.shape[0], 3), dtype=int)
        modes_of_interest[design_idx, branch_idx] = mode_idx
    else:
        reaction_force_y = output_data[reaction_force_columns]
        log_modal_mass_y = get_log_modal_mass_y(
            reaction_force_y.to_numpy(), freqs.to_numpy()
        )
        modes_of_interest = np.argsort(log_modal_mass_y, axis=1)[:, -num_modes:]

    design_variables = {}
    for column in input_data.columns:
        design_variables[column] = DataReal.from_data(
            input_data[column].to_numpy(), column
        )

    performance_attributes = {}
    for imode in range(num_modes):
        mode_freqs = output_data[freq_columns].to_numpy()[
            np.arange(output_data.shape[0]), modes_of_interest[:, -imode - 1]
        ]
        performance_attributes[f"log_M{imode+1}_F"] = DataReal.from_data(
            np.log(mode_freqs), f"log_M{imode+1}_F"
        )
        mode_reaction_force = output_data[reaction_force_columns].to_numpy()[
            np.arange(output_data.shape[0]), modes_of_interest[:, -imode - 1]
        ]
        performance_attributes[f"log_M{imode+1}_RFY"] = DataReal.from_data(
            np.log(np.abs(mode_reaction_force)), f"log_M{imode+1}_RFY"
        )
    dataset = DataSet.from_features_list(
        list(design_variables.values()), list(performance_attributes.values())
    )
    return dataset
