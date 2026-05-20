import os
import numpy as np
import matplotlib.pyplot as plt


def plot_metrics_comparison_across_checkpoints(dict_metrics: dict, save_dir: str, ylim: dict = None):
    """
    Plot each metric in `dict_metrics` with one curve per checkpoint.

    Args:
        dict_metrics: mapping checkpoint id -> NpzFile (output of np.load on metrics.npz)
        save_dir: directory where plots will be written (created if missing)
        ylim: optional per-metric mapping {metric_name: [ymin, ymax]}. Missing or
              null entries fall back to matplotlib auto-scaling.
    """
    os.makedirs(save_dir, exist_ok=True)
    ylim = ylim or {}

    ref_data = next(iter(dict_metrics.values()))
    times = ref_data["times"]
    field_names = [str(fn) for fn in ref_data["field_names"]]
    metric_keys = [k for k in ref_data.files if k not in ("times", "field_names")]

    n_ckpts = len(dict_metrics)
    ncol = max(1, (n_ckpts + 19) // 20)
    fontsize = 8 if n_ckpts > 15 else 10
    cmap = plt.get_cmap('viridis')
    colors = [cmap(i / max(n_ckpts - 1, 1)) for i in range(n_ckpts)]

    def _add_legend(ax):
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  ncol=ncol, fontsize=fontsize, frameon=False)

    for metric_name in metric_keys:
        metric_ylim = ylim.get(metric_name)
        values_ref = ref_data[metric_name]
        if values_ref.ndim == 1:
            fig, ax = plt.subplots(figsize=(8, 5))
            for color, (ckpt, data) in zip(colors, dict_metrics.items()):
                ax.plot(times, data[metric_name], 'o-', markersize=3, color=color, label=f"ckpt {ckpt}")
            ax.set_xlabel('Time')
            ax.set_ylabel(metric_name)
            ax.set_yscale('log')
            if metric_ylim is not None:
                ax.set_ylim(metric_ylim[0], metric_ylim[1])
            ax.set_title(f'{metric_name} over time across checkpoints')
            _add_legend(ax)
            ax.grid(True, which='both', alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(save_dir, f'{metric_name}_vs_time.png'), dpi=150, bbox_inches='tight')
            plt.close(fig)
        elif values_ref.ndim == 2:
            for fi, fn in enumerate(field_names):
                fig, ax = plt.subplots(figsize=(8, 5))
                for color, (ckpt, data) in zip(colors, dict_metrics.items()):
                    ax.plot(times, data[metric_name][:, fi], 'o-', markersize=3, color=color, label=f"ckpt {ckpt}")
                ax.set_xlabel('Time')
                ax.set_ylabel(f'{metric_name} ({fn})')
                ax.set_yscale('log')
                if metric_ylim is not None:
                    ax.set_ylim(metric_ylim[0], metric_ylim[1])
                ax.set_title(f'{metric_name} for field "{fn}" over time across checkpoints')
                _add_legend(ax)
                ax.grid(True, which='both', alpha=0.3)
                fig.tight_layout()
                fig.savefig(os.path.join(save_dir, f'{metric_name}_{fn}_vs_time.png'), dpi=150, bbox_inches='tight')
                plt.close(fig)

    print(f"Comparison plots saved to {save_dir}")
