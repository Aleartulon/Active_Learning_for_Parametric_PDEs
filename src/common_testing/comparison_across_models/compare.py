import os
import re
import numpy as np
from src.utils import load_config
from src.common_testing.main import main as run_testing
from src.common_testing.comparison_across_models.common_functions import plot_metrics_comparison_across_checkpoints

def main():
    print(f"PID: {os.getpid()}")
    # load testing config
    config_testing_comparison = load_config('configs/config_testing_comparison.yaml')
    config_testing = load_config('configs/config_testing.yaml')
    which_checkpoints = [x for x in range(config_testing_comparison['checkpoints_to_load']['to_keep'][0], config_testing_comparison['checkpoints_to_load']['to_keep'][1])]
    
    if config_testing_comparison['checkpoints_to_load']['compute_checkpoints']:
        
        for x in config_testing_comparison['checkpoints_to_load']['to_skip']:
            if x in which_checkpoints:
                which_checkpoints.remove(x)
        print("Checkpoints to consider: ", which_checkpoints)

        checkpoint_base = re.sub(r'\d+$', '', config_testing['which_checkpoint'])
        for c in which_checkpoints:
            config_testing['which_checkpoint'] = checkpoint_base + str(c)
            run_testing(config_testing)
            
            
    # now iterate over the metrics/ directory to get metrics.npz and compare errors over sampling iterations.
    PATH_ADA = os.path.join(config_testing['path_to_model'], "adaptive_sampling_schemes", config_testing['path_adaptive_sampling_scheme'])

    dict_metrics = {}
    for c in which_checkpoints:
        dict_metrics[str(c)] = np.load(f"{PATH_ADA}/images_{str(c)}/metrics/metrics.npz", allow_pickle=True)

    # save the metrics with plots of comparison
    comparison_dir = os.path.join(PATH_ADA, "comparison_metrics_across_checkpoints")
    plot_metrics_comparison_across_checkpoints(dict_metrics, comparison_dir, ylim=config_testing_comparison.get('ylim'))



if __name__ == '__main__':
    main()