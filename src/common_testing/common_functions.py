import numpy as np
import torch as tc
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from itertools import combinations
import os


def compute_metrics_per_timestep(predictions: np.ndarray, targets: np.ndarray):
    """
    Compute MSE, RMSE and normalized RMSE per timestep, averaged over trajectories and spatial dims.

    Args:
        predictions: [N_traj, T, n_fields, ...spatial]
        targets:     [N_traj, T, n_fields, ...spatial]
    Returns:
        dict with keys 'MSE', 'RMSE', 'NRMSE', each of shape [T]
    """
    # spatial dims are everything after (N, T, n_fields)
    spatial_axes = tuple(range(2, predictions.ndim))
    # MSE per trajectory per timestep: average over fields and spatial dims
    mse_per_traj = np.mean((predictions - targets) ** 2, axis=spatial_axes)  # [N, T]
    mse = np.mean(mse_per_traj, axis=0)  # [T]
    rmse = np.sqrt(mse)

    # NRMSE: normalize by range of targets per timestep
    target_range = np.mean(
        np.max(targets, axis=spatial_axes) - np.min(targets, axis=spatial_axes),
        axis=0
    )  # [T]
    nrmse = rmse / (target_range + 1e-10)

    return {'MSE': mse, 'RMSE': rmse, 'NRMSE': nrmse}


def compute_metrics_per_field_per_timestep(predictions: np.ndarray, targets: np.ndarray):
    """
    Compute MSE, RMSE, NRMSE per field per timestep.

    Args:
        predictions: [N_traj, T, n_fields, ...spatial]
        targets:     [N_traj, T, n_fields, ...spatial]
    Returns:
        dict with keys 'MSE', 'RMSE', 'NRMSE', each of shape [T, n_fields]
    """
    n_fields = predictions.shape[2]
    spatial_axes = tuple(range(3, predictions.ndim))

    # [N, T, n_fields]
    mse_per_traj = np.mean((predictions - targets) ** 2, axis=spatial_axes)
    mse = np.mean(mse_per_traj, axis=0)  # [T, n_fields]
    rmse = np.sqrt(mse)

    target_range = np.mean(
        np.max(targets, axis=spatial_axes) - np.min(targets, axis=spatial_axes),
        axis=0
    )  # [T, n_fields]
    nrmse = rmse / (target_range + 1e-10)

    return {'MSE': mse, 'RMSE': rmse, 'NRMSE': nrmse}


def compute_metrics_per_trajectory(prediction: np.ndarray, target: np.ndarray):
    """
    Compute MSE, RMSE, NRMSE for a single trajectory, per timestep and per field.

    Args:
        prediction: [T, n_fields, ...spatial]
        target:     [T, n_fields, ...spatial]
    Returns:
        dict with:
            'MSE', 'RMSE', 'NRMSE'                      -> [T]            (averaged over fields and space)
            'MSE_per_field', 'RMSE_per_field', 'NRMSE_per_field' -> [T, n_fields] (averaged over space)
    """
    spatial_axes = tuple(range(2, prediction.ndim))  # axes after (T, n_fields)
    sq_err = (prediction - target) ** 2

    # Per timestep, per field (averaged over spatial dims)
    mse_pf = np.mean(sq_err, axis=spatial_axes)              # [T, n_fields]
    rmse_pf = np.sqrt(mse_pf)
    target_range_pf = np.max(target, axis=spatial_axes) - np.min(target, axis=spatial_axes)
    nrmse_pf = rmse_pf / (target_range_pf + 1e-10)

    # Per timestep, overall (averaged over fields too)
    field_and_spatial_axes = tuple(range(1, prediction.ndim))
    mse = np.mean(sq_err, axis=field_and_spatial_axes)       # [T]
    rmse = np.sqrt(mse)
    target_range = np.mean(target_range_pf, axis=1)          # [T]
    nrmse = rmse / (target_range + 1e-10)

    return {
        'MSE': mse, 'RMSE': rmse, 'NRMSE': nrmse,
        'MSE_per_field': mse_pf, 'RMSE_per_field': rmse_pf, 'NRMSE_per_field': nrmse_pf,
    }


def plot_metric_per_parameter_scatter(metrics_per_param: dict, save_dir: str,
                                       parameter_names: list = None):
    """
    For each scalar metric in metrics_per_param, plot a 2D scatter over parameter
    pairs (one figure per pair of parameter dimensions). Array-valued (per-timestep)
    metrics are skipped. Color is the metric value on a log scale, mirroring the
    convention used by AdaptiveSamplingScheme.plot_heat_map_on_plane.

    Args:
        metrics_per_param: {param_tuple: {metric_name: scalar | ndarray}}
        save_dir: directory to write the plots into
        parameter_names: optional list of human-readable names per parameter dim
    """
    if not metrics_per_param:
        return

    params = np.array(list(metrics_per_param.keys()), dtype=float)  # [N, n_param_dims]
    if params.ndim != 2 or params.shape[1] < 1:
        return

    first_entry = next(iter(metrics_per_param.values()))
    scalar_keys = [
        k for k, v in first_entry.items()
        if np.isscalar(v) or (hasattr(v, 'ndim') and v.ndim == 0)
    ]
    if not scalar_keys:
        return

    os.makedirs(save_dir, exist_ok=True)

    n_dims = params.shape[1]

    def axis_name(idx):
        if parameter_names is not None and idx < len(parameter_names):
            return parameter_names[idx]
        return f'Dimension {idx}'

    dim_pairs = list(combinations(range(n_dims), 2))

    for metric_name in scalar_keys:
        values = np.array([metrics_per_param[k][metric_name] for k in metrics_per_param],
                          dtype=float)
        positive = values[values > 0]
        if positive.size == 0:
            continue
        vmin = positive.min()
        vmax = positive.max()
        if vmax <= vmin:
            vmax = vmin * 10 if vmin > 0 else 1.0

        if n_dims == 1:
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.scatter(params[:, 0], np.clip(values, vmin, None), s=40, c='steelblue')
            ax.set_yscale('log')
            ax.set_ylim(vmin, vmax)
            ax.set_xlabel(axis_name(0))
            ax.set_ylabel(f'{metric_name} (log)')
            ax.set_title(metric_name)
            ax.grid(True, alpha=0.3, which='both')
            fig.tight_layout()
            fig.savefig(os.path.join(save_dir, f'{metric_name}.png'), dpi=150)
            plt.close(fig)
            continue

        for dx, dy in dim_pairs:
            fig, ax = plt.subplots(figsize=(7, 6))
            sc = ax.scatter(params[:, dx], params[:, dy],
                            c=np.clip(values, vmin, None), cmap='winter', s=40,
                            norm=LogNorm(vmin=vmin, vmax=vmax))
            fig.colorbar(sc, ax=ax, label=f'{metric_name} (log)')
            ax.set_xlabel(axis_name(dx))
            ax.set_ylabel(axis_name(dy))
            dim_suffix = f'_dims{dx}{dy}' if n_dims > 2 else ''
            ax.set_title(f'{metric_name}{dim_suffix}')
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(save_dir, f'{metric_name}{dim_suffix}.png'), dpi=150)
            plt.close(fig)


def plot_metrics_over_time(metrics: dict, times: np.ndarray, save_dir: str, prefix: str = ''):
    """
    Plot MSE, RMSE, NRMSE vs time step.

    Args:
        metrics: dict with 'MSE', 'RMSE', 'NRMSE' arrays of shape [T]
        times: [T] array of time values
        save_dir: directory to save plots
        prefix: prefix for filenames
    """
    os.makedirs(save_dir, exist_ok=True)

    for metric_name, values in metrics.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(times, values, 'o-', markersize=3)
        ax.set_xlabel('Time')
        ax.set_ylabel(metric_name)
        ax.set_title(f'{prefix}{metric_name} over time')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, f'{prefix}{metric_name}_vs_time.png'), dpi=150)
        plt.close(fig)


def plot_metrics_per_field_over_time(metrics: dict, times: np.ndarray, field_names: list, save_dir: str, prefix: str = ''):
    """
    Plot per-field MSE, RMSE, NRMSE vs time step.
    """
    os.makedirs(save_dir, exist_ok=True)

    for metric_name, values in metrics.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, fn in enumerate(field_names):
            ax.plot(times, values[:, i], 'o-', markersize=3, label=fn)
        ax.set_xlabel('Time')
        ax.set_ylabel(metric_name)
        ax.set_title(f'{prefix}{metric_name} per field over time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, f'{prefix}{metric_name}_per_field_vs_time.png'), dpi=150)
        plt.close(fig)


def _format_params(params: np.ndarray) -> str:
    """Format parameter array as a compact string for plot titles."""
    return 'params = [' + ', '.join(f'{p:.4g}' for p in params.ravel()) + ']'


def plot_trajectory_comparison(prediction: np.ndarray, target: np.ndarray, times: np.ndarray,
                                field_idx: int, traj_idx: int, save_dir: str,
                                field_name: str = 'field', parameters: np.ndarray = None):
    """
    Plot predicted vs ground truth for a single trajectory and field at selected time steps.

    Args:
        prediction: [T, n_fields, ...spatial] for one trajectory
        target:     [T, n_fields, ...spatial] for one trajectory
        times:      [T] time values
        field_idx:  which field to plot
        traj_idx:   trajectory index (for labeling)
        save_dir:   directory to save
        field_name: name of the field
        parameters: raw parameter values for this trajectory
    """
    os.makedirs(save_dir, exist_ok=True)
    T = prediction.shape[0]
    n_snapshots = min(6, T)
    indices = np.linspace(0, T - 1, n_snapshots, dtype=int)

    fig, axes = plt.subplots(2, n_snapshots, figsize=(4 * n_snapshots, 6), squeeze=False)

    pred_snaps = [prediction[idx, field_idx] for idx in indices]
    targ_snaps = [target[idx, field_idx] for idx in indices]
    err_snaps = [np.abs(p - t) for p, t in zip(pred_snaps, targ_snaps)]
    row0_min = min(np.min(p.min()) for p in pred_snaps + targ_snaps)
    row0_max = max(np.max(p.max()) for p in pred_snaps + targ_snaps)
    row1_max = max(e.max() for e in err_snaps)
    row0_pad = 0.05 * (row0_max - row0_min) if row0_max > row0_min else max(abs(row0_max), 1.0) * 0.05
    row0_ylim = (row0_min - row0_pad, row0_max + row0_pad)
    row1_ylim = (0.0, row1_max * 1.05 if row1_max > 0 else 1.0)

    for col, idx in enumerate(indices):
        pred_snap = pred_snaps[col]
        targ_snap = targ_snaps[col]
        x = np.arange(pred_snap.shape[-1])

        axes[0, col].plot(x, targ_snap, 'b-', linewidth=1.5, label='Ground Truth')
        axes[0, col].plot(x, pred_snap, 'r--', linewidth=1.5, label='Model Prediction')
        axes[0, col].set_title(f't = {times[idx]:.4f}', fontsize=11)
        axes[0, col].set_ylim(row0_ylim)
        axes[0, col].grid(True, alpha=0.3)
        axes[0, col].legend(fontsize=7, loc='best')

        axes[1, col].plot(x, err_snaps[col], 'k-', linewidth=1.0, label='|Prediction - GT|')
        axes[1, col].set_ylim(row1_ylim)
        axes[1, col].grid(True, alpha=0.3)
        axes[1, col].legend(fontsize=7, loc='best')

    axes[0, 0].set_ylabel(field_name, fontsize=10)
    axes[1, 0].set_ylabel('Absolute Error', fontsize=10)
    title = f'Model Prediction vs Ground Truth - Trajectory {traj_idx} - {field_name}'
    if parameters is not None:
        title += f'\n{_format_params(parameters)}'
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f'trajectory_{traj_idx}_{field_name}.png'), dpi=150)
    plt.close(fig)


def plot_error_distribution(predictions: np.ndarray, targets: np.ndarray, save_dir: str, prefix: str = ''):
    """
    Plot histogram of per-trajectory total RMSE.
    """
    os.makedirs(save_dir, exist_ok=True)
    spatial_axes = tuple(range(2, predictions.ndim))
    # RMSE per trajectory (average over time and space)
    mse_per_traj = np.mean((predictions - targets) ** 2, axis=(1,) + spatial_axes)  # [N]
    rmse_per_traj = np.sqrt(mse_per_traj)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(rmse_per_traj, bins=max(10, len(rmse_per_traj) // 3), edgecolor='black', alpha=0.7)
    ax.set_xlabel('RMSE')
    ax.set_ylabel('Count')
    ax.set_title(f'{prefix}Distribution of RMSE across trajectories')
    ax.axvline(np.mean(rmse_per_traj), color='r', linestyle='--', label=f'Mean = {np.mean(rmse_per_traj):.4e}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f'{prefix}RMSE_distribution.png'), dpi=150)
    plt.close(fig)
