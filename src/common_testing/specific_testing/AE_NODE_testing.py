import numpy as np
import os
import torch as tc
import matplotlib.pyplot as plt
from src.dataset_generation.support_functions import inverse_normalize_fields


def ae_node_testing(testing_instance, images_dir: str):
    """
    AE_NODE-specific testing:
    1. Compare latent trajectories: AE-encoded ground truth vs NODE-predicted
    2. Visualize field predictions, AE reconstructions, and ground truth
    """
    os.makedirs(images_dir, exist_ok=True)
    model = testing_instance.model
    device = testing_instance.device
    field_names = testing_instance.field_names
    normalization = testing_instance.which_normalization_fields
    maxima_or_mean_field = testing_instance.maxima_or_mean_field
    minima_or_std_field = testing_instance.minima_or_std_field

    print("\n====== AE_NODE-specific testing ======")
    trajectories_to_plot = testing_instance.trajectories_to_plot
    print(f"  Plotting trajectories: {trajectories_to_plot}")

    output_scale = getattr(model.f_latent, 'output_scale', None)
    if output_scale is not None:
        print(f"  f_latent.output_scale = {output_scale.item():.6e}")
    else:
        print("  f_latent.output_scale not registered (legacy checkpoint)")

    with tc.no_grad():
        for i in trajectories_to_plot:
            # --- Prepare inputs ---
            ic_list = []
            for fn in field_names:
                ic_list.append(tc.tensor(testing_instance.fields[fn][i, 0:1], device=device))

            initial_condition = tc.cat(ic_list, dim=0).unsqueeze(0)  # [1, n_fields, ...spatial]

            t = tc.tensor(testing_instance.times[i], dtype=tc.float32, device=device)
            dts = (t[1:] - t[:-1]).unsqueeze(0).unsqueeze(-1)  # [1, T-1, 1]
            T = dts.size(1)

            params = tc.tensor(testing_instance.parameters[i], dtype=tc.float32, device=device)
            params = params.unsqueeze(0).unsqueeze(0).expand(1, T, -1)

            # --- Forward (NODE): autoregressive latent prediction ---
            result = model.forward(initial_condition, dts, params)
            latent_prediction, fields_pred = result["latent_prediction"], result["fields_prediction"]
            # latent_prediction: [1, T+1, latent_dim] (includes IC latent)
            # fields_pred: [1, T, n_fields, ...spatial]

            # --- AE inference: encode full ground truth trajectory ---
            gt_list = [tc.tensor(testing_instance.fields[fn][i], device=device) for fn in field_names]
            gt_fields = tc.stack(gt_list, dim=1)  # [T_full, n_fields, ...spatial]
            gt_fields_batch = gt_fields.unsqueeze(0)  # [1, T_full, n_fields, ...spatial]

            latent_ae, fields_ae_recon = model.AE_inference(gt_fields_batch)
            # latent_ae: [T_full, latent_dim]
            # fields_ae_recon: [1, T_full, n_fields, ...spatial]

            # --- Convert to numpy ---
            latent_node = latent_prediction.squeeze(0).cpu().numpy()  # [T+1, latent_dim]
            latent_ae_np = latent_ae.cpu().numpy()  # [T_full, latent_dim]
            times_np = testing_instance.times[i]

            # Denormalize fields for plotting
            pred_denorm = inverse_normalize_fields(
                fields_pred.squeeze(0), maxima_or_mean_field, minima_or_std_field, normalization
            ).cpu().numpy()  # [T, n_fields, ...spatial]

            ae_recon_denorm = inverse_normalize_fields(
                fields_ae_recon.squeeze(0), maxima_or_mean_field, minima_or_std_field, normalization
            ).cpu().numpy()  # [T_full, n_fields, ...spatial]

            gt_denorm_list = [tc.tensor(testing_instance.fields_raw[fn][i], device=device) for fn in field_names]
            gt_denorm = tc.stack(gt_denorm_list, dim=1).cpu().numpy()  # [T_full, n_fields, ...spatial]

            params_raw = testing_instance.parameters_raw[i]

            # --- Plot 1: Latent space comparison ---
            plot_latent_comparison(
                latent_node, latent_ae_np, times_np,
                traj_idx=i, save_dir=images_dir, parameters=params_raw
            )

            # --- Plot 2: Field predictions comparison (NODE vs AE recon vs GT) ---
            for fi, fn in enumerate(field_names):
                plot_field_comparison(
                    pred_denorm, ae_recon_denorm, gt_denorm,
                    times_np, field_idx=fi, traj_idx=i,
                    save_dir=images_dir, field_name=fn, parameters=params_raw
                )

            print(f"  Trajectory {i+1}/{testing_instance.n_trajectories} - AE_NODE plots saved.")

    print(f"AE_NODE-specific results saved to {images_dir}")
    print("======================================\n")


def _format_params(params: np.ndarray) -> str:
    """Format parameter array as a compact string for plot titles."""
    return 'params = [' + ', '.join(f'{p:.4g}' for p in params.ravel()) + ']'


def plot_latent_comparison(latent_node: np.ndarray, latent_ae: np.ndarray,
                           times: np.ndarray, traj_idx: int, save_dir: str,
                           parameters: np.ndarray = None):
    """
    Compare latent trajectories from NODE (autoregressive) vs AE (direct encoding of GT).

    Args:
        latent_node: [T+1, latent_dim] - NODE-predicted latent trajectory (includes IC)
        latent_ae:   [T_full, latent_dim] - AE-encoded ground truth
        times:       [T_full] time values
        traj_idx:    trajectory index for labeling
        save_dir:    directory to save
        parameters:  raw parameter values for this trajectory
    """
    latent_dim = latent_node.shape[1]
    colors = plt.cm.tab10(np.linspace(0, 1, latent_dim))

    fig, ax = plt.subplots(figsize=(10, 6))

    for d in range(latent_dim):
        ax.plot(times, latent_ae[:, d], '-+', color=colors[d], linewidth=1.5,
                markersize=7, label=f'$z_{{{d+1}}}$ AE')
        ax.plot(times, latent_node[:, d], ':o', color=colors[d], linewidth=1.5,
                markersize=5, markerfacecolor='none', label=f'$z_{{{d+1}}}$ NODE')

    ax.set_xlabel('Time')
    ax.set_ylabel('Latent value')
    title = f'Latent space comparison - Trajectory {traj_idx}'
    if parameters is not None:
        title += f'\n{_format_params(parameters)}'
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2, loc='center left', bbox_to_anchor=(1.02, 0.5))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f'latent_comparison_traj_{traj_idx}.png'), dpi=150)
    plt.close(fig)


def plot_field_comparison(pred_node: np.ndarray, recon_ae: np.ndarray, gt: np.ndarray,
                          times: np.ndarray, field_idx: int, traj_idx: int,
                          save_dir: str, field_name: str = 'field',
                          parameters: np.ndarray = None):
    """
    Compare fields: AE reconstruction vs AE+NODE prediction vs ground truth at selected timesteps.

    Args:
        pred_node: [T, n_fields, ...spatial] - AE+NODE predicted fields (t1 onwards)
        recon_ae:  [T_full, n_fields, ...spatial] - AE reconstructed fields (all timesteps)
        gt:        [T_full, n_fields, ...spatial] - ground truth (denormalized)
        times:     [T_full] time values
        field_idx: which field to plot
        traj_idx:  trajectory index
        save_dir:  directory to save
        field_name: name of the field
    """
    T_full = gt.shape[0]
    n_snapshots = min(6, T_full)
    indices = np.linspace(0, T_full - 1, n_snapshots, dtype=int)
    # indices into pred_node are shifted by 1 (pred_node starts at t1)
    x = np.arange(gt.shape[-1])

    fig, axes = plt.subplots(3, n_snapshots, figsize=(4 * n_snapshots, 9), squeeze=False)

    for col, idx in enumerate(indices):
        ax_ae = axes[0, col]
        ax_node = axes[1, col]
        ax_err = axes[2, col]

        gt_snap = gt[idx, field_idx]
        ae_snap = recon_ae[idx, field_idx]

        # Row 1: AE reconstruction vs Ground Truth
        ax_ae.plot(x, gt_snap, 'b-', linewidth=1.5, label='Ground Truth')
        ax_ae.plot(x, ae_snap, 'g--', linewidth=1.5, label='AE Reconstruction')
        ax_ae.set_title(f't = {times[idx]:.4f}', fontsize=11)
        ax_ae.grid(True, alpha=0.3)
        ax_ae.legend(fontsize=7, loc='best')

        # Row 2: AE+NODE prediction vs Ground Truth
        ax_node.plot(x, gt_snap, 'b-', linewidth=1.5, label='Ground Truth')
        if idx > 0 and (idx - 1) < pred_node.shape[0]:
            node_snap = pred_node[idx - 1, field_idx]
            ax_node.plot(x, node_snap, 'r--', linewidth=1.5, label='AE+NODE Prediction')
        else:
            ax_node.plot(x, ae_snap, 'r--', linewidth=1.5, label='AE+NODE (IC = AE)')
        ax_node.grid(True, alpha=0.3)
        ax_node.legend(fontsize=7, loc='best')

        # Row 3: Errors
        ax_err.plot(x, np.abs(ae_snap - gt_snap), 'g-', linewidth=1.0, label='|AE - GT|')
        if idx > 0 and (idx - 1) < pred_node.shape[0]:
            node_snap = pred_node[idx - 1, field_idx]
            ax_err.plot(x, np.abs(node_snap - gt_snap), 'r-', linewidth=1.0, label='|AE+NODE - GT|')
        ax_err.grid(True, alpha=0.3)
        ax_err.legend(fontsize=7, loc='best')

    axes[0, 0].set_ylabel(f'{field_name}\n(AE vs GT)', fontsize=10)
    axes[1, 0].set_ylabel(f'{field_name}\n(AE+NODE vs GT)', fontsize=10)
    axes[2, 0].set_ylabel('Absolute Error', fontsize=10)
    title = f'AE vs AE+NODE - Trajectory {traj_idx} - {field_name}'
    if parameters is not None:
        title += f'\n{_format_params(parameters)}'
    fig.suptitle(title, fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f'field_comparison_traj_{traj_idx}_{field_name}.png'), dpi=150)
    plt.close(fig)
