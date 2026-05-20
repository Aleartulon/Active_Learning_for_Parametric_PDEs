import numpy as np
import h5py
import os
import torch as tc
from torch import nn
from src.common_testing.common_functions import (
    compute_metrics_per_timestep,
    compute_metrics_per_field_per_timestep,
    compute_metrics_per_trajectory,
    plot_metrics_over_time,
    plot_metrics_per_field_over_time,
    plot_trajectory_comparison,
    plot_error_distribution,
    plot_metric_per_parameter_scatter,
)
from src.dataset_generation.support_functions import load_normalization_statistics, normalize_vector, inverse_normalize_fields


class Testing():
    def __init__(self, model:nn.Module() ,config_testing:dict):
        self.which_normalization_fields = config_testing['which_normalization_fields']
        self.which_normalization_parameters = config_testing['which_normalization_parameters']
        self.model_name = config_testing['model']
        self.device = config_testing['device']
        self.model = model
        self.path_to_test_data = config_testing['path_to_test_data'] + '/' + config_testing['name_test_file']
        self.save_dir = os.path.join(config_testing['path_to_model'], config_testing['images_folder'], 'metrics')
        self.path_to_normalization_statistics = config_testing['path_to_normalization_statistics']
        self.parameter_names = config_testing.get('parameter_names', None)
        self.plot_metrics_per_point = config_testing.get('plot_metrics_per_point', True)

        # Load normalization statistics
        self.maxima_or_mean_field, self.minima_or_std_field, \
        self.maxima_or_mean_parameter, self.minima_or_std_parameter = load_normalization_statistics(self.path_to_normalization_statistics)

        print("\n--- Normalization Statistics ---")
        print("Fields (maxima or mean):", self.maxima_or_mean_field)
        print("Fields (minima or std): ", self.minima_or_std_field)
        print("Parameters (maxima or mean):", self.maxima_or_mean_parameter)
        print("Parameters (minima or std): ", self.minima_or_std_parameter)
        print("--------------------------------\n")

        # Load test dataset from HDF5 (supports both stacked and legacy formats)
        with h5py.File(self.path_to_test_data, 'r') as f:
            if isinstance(f['parameters'], h5py.Dataset):
                self.parameters_raw = f['parameters'][()]
                self.fields_raw = {}
                for field_name in f['fields']:
                    self.fields_raw[field_name] = f['fields'][field_name][()]
                self.times = [f['times'][i] for i in range(len(f['times']))]
            else:
                n = len(f['parameters'])
                self.parameters_raw = np.stack([f['parameters'][str(i)][()] for i in range(n)], axis=0)
                self.fields_raw = {}
                for field_name in f['fields']:
                    self.fields_raw[field_name] = np.stack(
                        [f['fields'][field_name][str(i)][()] for i in range(n)], axis=0
                    )
                self.times = [f['times'][str(i)][()] for i in range(n)]

        self.field_names = list(self.fields_raw.keys())
        self.n_trajectories = len(self.times)

        # Which trajectories to plot
        traj_cfg = config_testing.get('trajectories_to_plot', 'all')
        if traj_cfg == 'all':
            self.trajectories_to_plot = list(range(self.n_trajectories))
        else:
            self.trajectories_to_plot = [idx for idx in traj_cfg if idx < self.n_trajectories]

        # Normalize parameters
        self.parameters = normalize_vector(
            self.parameters_raw.copy(), np.array(self.maxima_or_mean_parameter),
            np.array(self.minima_or_std_parameter), self.which_normalization_parameters
        ).astype(np.float32)

        # Normalize fields
        self.fields = {}
        for field_name in self.fields_raw:
            self.fields[field_name] = normalize_vector(
                self.fields_raw[field_name].copy(),
                self.maxima_or_mean_field[field_name],
                self.minima_or_std_field[field_name],
                self.which_normalization_fields,
            ).astype(np.float32)

    def common_testing(self, batch_size=16):
        os.makedirs(self.save_dir, exist_ok=True)
        print(f"\nRunning testing on {self.n_trajectories} trajectories (batch_size={batch_size})...")
        print(f"Results will be saved to: {self.save_dir}\n")

        all_predictions_norm = [None] * self.n_trajectories
        all_targets_norm = [None] * self.n_trajectories
        all_predictions_denorm = [None] * self.n_trajectories
        all_targets_denorm = [None] * self.n_trajectories
        all_times = [None] * self.n_trajectories

        # Group trajectory indices by time-series length to avoid unnecessary padding
        length_groups = {}
        for i in range(self.n_trajectories):
            T = len(self.times[i]) - 1  # number of timesteps (excluding IC)
            length_groups.setdefault(T, []).append(i)

        with tc.no_grad():
            done = 0
            for T, indices in length_groups.items():
                for batch_start in range(0, len(indices), batch_size):
                    batch_indices = indices[batch_start:batch_start + batch_size]
                    B = len(batch_indices)

                    # initial_condition: [B, n_fields, ...spatial]
                    ic_batch = []
                    for i in batch_indices:
                        ic_list = [tc.tensor(self.fields[fn][i, 0:1], device=self.device) for fn in self.field_names]
                        ic_batch.append(tc.cat(ic_list, dim=0))
                    initial_condition = tc.stack(ic_batch, dim=0)

                    # dts: [B, T, 1]
                    dts_batch = []
                    for i in batch_indices:
                        t = tc.tensor(self.times[i], dtype=tc.float32, device=self.device)
                        dts_batch.append((t[1:] - t[:-1]).unsqueeze(-1))
                    dts = tc.stack(dts_batch, dim=0)

                    # parameters: [B, T, n_params]
                    params_batch = []
                    for i in batch_indices:
                        p = tc.tensor(self.parameters[i], dtype=tc.float32, device=self.device)
                        params_batch.append(p.unsqueeze(0).expand(T, -1))
                    params = tc.stack(params_batch, dim=0)

                    # Run batched forward pass
                    result = self.model.forward(initial_condition, dts, params)
                    fields_pred = result["fields_prediction"]  # [B, T, n_fields, ...spatial]

                    # Process each trajectory in the batch
                    for j, i in enumerate(batch_indices):
                        pred_j = fields_pred[j]  # [T, n_fields, ...spatial]

                        # Ground truth (excluding initial condition)
                        gt_list = [tc.tensor(self.fields[fn][i, 1:], device=self.device) for fn in self.field_names]
                        gt = tc.stack(gt_list, dim=1)  # [T, n_fields, ...spatial]

                        pred_np = pred_j.cpu().numpy()
                        gt_np = gt.cpu().numpy()

                        all_predictions_norm[i] = pred_np
                        all_targets_norm[i] = gt_np
                        all_times[i] = self.times[i][1:]

                        # Denormalize
                        pred_denorm = inverse_normalize_fields(
                            pred_j, self.maxima_or_mean_field, self.minima_or_std_field, self.which_normalization_fields
                        ).cpu().numpy()
                        gt_denorm = inverse_normalize_fields(
                            gt, self.maxima_or_mean_field, self.minima_or_std_field, self.which_normalization_fields
                        ).cpu().numpy()

                        all_predictions_denorm[i] = pred_denorm
                        all_targets_denorm[i] = gt_denorm

                    done += B
                    print(f"  Batch done: {done}/{self.n_trajectories} trajectories processed.")

        # Find minimum time length across all trajectories for aligned metrics
        min_T = min(p.shape[0] for p in all_predictions_norm)

        # Truncate to common length for aggregated metrics
        preds_norm = np.stack([p[:min_T] for p in all_predictions_norm], axis=0)    # [N, T, n_fields, ...]
        targs_norm = np.stack([t[:min_T] for t in all_targets_norm], axis=0)
        preds_denorm = np.stack([p[:min_T] for p in all_predictions_denorm], axis=0)
        targs_denorm = np.stack([t[:min_T] for t in all_targets_denorm], axis=0)
        common_times = all_times[0][:min_T]

        # --- Metrics on denormalized data ---
        metrics = compute_metrics_per_timestep(preds_denorm, targs_denorm)
        metrics_per_field = compute_metrics_per_field_per_timestep(preds_denorm, targs_denorm)

        # --- Metrics on normalized data ---
        metrics_norm = compute_metrics_per_timestep(preds_norm, targs_norm)

        # --- Per-parameter-point metrics ---
        # dict keyed by tuple(parameters_raw[i]) -> dict of metric_name -> value (scalar or [T] array)
        metrics_per_param = {}
        for i in range(self.n_trajectories):
            md = compute_metrics_per_trajectory(all_predictions_denorm[i], all_targets_denorm[i])
            mn = compute_metrics_per_trajectory(all_predictions_norm[i], all_targets_norm[i])

            entry = {}
            for mname in ('MSE', 'RMSE', 'NRMSE'):
                # Overall (averaged over fields and space)
                entry[f'{mname}_denorm'] = float(np.mean(md[mname]))
                entry[f'{mname}_norm'] = float(np.mean(mn[mname]))
                entry[f'{mname}_denorm_per_t'] = md[mname]
                entry[f'{mname}_norm_per_t'] = mn[mname]
                # Per field
                for fi, fn in enumerate(self.field_names):
                    entry[f'{mname}_{fn}_denorm'] = float(np.mean(md[f'{mname}_per_field'][:, fi]))
                    entry[f'{mname}_{fn}_norm'] = float(np.mean(mn[f'{mname}_per_field'][:, fi]))
                    entry[f'{mname}_{fn}_denorm_per_t'] = md[f'{mname}_per_field'][:, fi]
                    entry[f'{mname}_{fn}_norm_per_t'] = mn[f'{mname}_per_field'][:, fi]

            param_key = tuple(self.parameters_raw[i].ravel().tolist())
            metrics_per_param[param_key] = entry

        self.metrics_per_param = metrics_per_param

        # --- Per-parameter scatter plots (scalar metrics only) ---
        if self.plot_metrics_per_point:
            per_point_dir = os.path.join(self.save_dir, '..', 'metrics_per_point')
            plot_metric_per_parameter_scatter(metrics_per_param, per_point_dir,
                                              parameter_names=self.parameter_names)

        # --- Print summary ---
        print("\n========== Test Results (denormalized) ==========")
        print(f"  Overall MSE:  {np.mean(metrics['MSE']):.6e}")
        print(f"  Overall RMSE: {np.mean(metrics['RMSE']):.6e}")
        print(f"  Overall NRMSE: {np.mean(metrics['NRMSE']):.6e}")
        print(f"  Final timestep MSE:  {metrics['MSE'][-1]:.6e}")
        print(f"  Final timestep RMSE: {metrics['RMSE'][-1]:.6e}")
        for fi, fn in enumerate(self.field_names):
            print(f"  Field '{fn}' - avg RMSE: {np.mean(metrics_per_field['RMSE'][:, fi]):.6e}")
        print("=================================================\n")

        print("========== Test Results (normalized) ==========")
        print(f"  Overall MSE:  {np.mean(metrics_norm['MSE']):.6e}")
        print(f"  Overall RMSE: {np.mean(metrics_norm['RMSE']):.6e}")
        print(f"  Overall NRMSE: {np.mean(metrics_norm['NRMSE']):.6e}")
        print("=================================================\n")

        # --- Plots ---
        # 1. Metrics over time (denormalized)
        plot_metrics_over_time(metrics, common_times, self.save_dir, prefix='denorm_')
        plot_metrics_over_time(metrics_norm, common_times, self.save_dir, prefix='norm_')

        # 2. Per-field metrics over time
        plot_metrics_per_field_over_time(metrics_per_field, common_times, self.field_names, self.save_dir, prefix='denorm_')

        # 3. Error distribution across trajectories
        plot_error_distribution(preds_denorm, targs_denorm, self.save_dir, prefix='denorm_')

        # 4. Trajectory comparisons (selected trajectories from config)
        fields_dir = os.path.join(self.save_dir, '..', 'field_comparisons')
        os.makedirs(fields_dir, exist_ok=True)
        for i in self.trajectories_to_plot:
            for fi, fn in enumerate(self.field_names):
                plot_trajectory_comparison(
                    all_predictions_denorm[i], all_targets_denorm[i],
                    all_times[i], fi, i, fields_dir, field_name=fn,
                    parameters=self.parameters_raw[i]
                )

        # --- Save metrics to file ---
        np.savez(
            os.path.join(self.save_dir, 'metrics.npz'),
            times=common_times,
            MSE_denorm=metrics['MSE'],
            RMSE_denorm=metrics['RMSE'],
            NRMSE_denorm=metrics['NRMSE'],
            MSE_norm=metrics_norm['MSE'],
            RMSE_norm=metrics_norm['RMSE'],
            NRMSE_norm=metrics_norm['NRMSE'],
            MSE_per_field_denorm=metrics_per_field['MSE'],
            RMSE_per_field_denorm=metrics_per_field['RMSE'],
            NRMSE_per_field_denorm=metrics_per_field['NRMSE'],
            field_names=np.array(self.field_names),
            metrics_per_param=np.array(metrics_per_param, dtype=object),
        )

        print(f"All results saved to {self.save_dir}")