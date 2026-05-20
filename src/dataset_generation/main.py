import os
# Force JAX onto CPU for dataset generation. Must be set before any JAX import.
os.environ['JAX_PLATFORMS'] = 'cpu'

import sys
import torch as tc
import yaml
import shutil
import argparse
from src.utils import load_config
from src.dataset_generation.PDEs.burgers_1D.burgers_1D_class import Burger_1D_Dataset
from src.dataset_generation.PDEs.diffusion_1D.diffusion_1D_class import Diffusion_1D_Dataset


def get_dataset_class(which_dataset: str):
    if which_dataset == 'burgers_1D':
        return Burger_1D_Dataset
    if which_dataset == 'diffusion_1D':
        return Diffusion_1D_Dataset
    else:
        raise TypeError('PDE not known')


def save_config_to_data_dir(config: dict, dest_path: str):
    """Save a config dict as YAML to the data directory.
    If the file already exists, prompt the user to confirm overwrite.
    """
    if os.path.exists(dest_path):
        if sys.stdin.isatty():
            response = input(f"Config file '{dest_path}' already exists. Overwrite? (y/n): ").strip().lower()
            if response != 'y':
                print(f"Skipping overwrite of '{dest_path}'.")
                return
        else:
            print(f"Config file '{dest_path}' already exists. Overwriting (non-interactive mode).")
    with open(dest_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Config saved to '{dest_path}'.")


def main(config_dataset_general: dict = None, config_dataset: dict = None,
         disable_benchmark: bool = False):
    max_cpus = 20
    os.sched_setaffinity(0, set(range(min(max_cpus, os.cpu_count()))))
    tc.set_num_threads(max_cpus)
    os.environ['OMP_NUM_THREADS'] = str(max_cpus)
    os.environ['MKL_NUM_THREADS'] = str(max_cpus)
    print(f"PID process: {os.getpid()}")

    # Load config from file if not provided
    if config_dataset_general is None:
        config_dataset_general = load_config('configs/configs_datasets/config_dataset_general.yaml')
    else:
        config_dataset_general = dict(config_dataset_general)  # avoid mutating caller's dict

    purpose_of_data = config_dataset_general['purpose_of_data']
    which_dataset = config_dataset_general['which_dataset']

    if config_dataset is None:
        config_dataset = load_config(f'configs/configs_datasets/config_{which_dataset}.yaml')
    else:
        config_dataset = dict(config_dataset)  # avoid mutating caller's dict

    if disable_benchmark:
        config_dataset['benchmark_jacobian_overhead'] = False

    config_dataset_general['path_saving_dataset'] = config_dataset_general['path_saving_dataset'] + '/' + which_dataset + '/'+ config_dataset_general['saving_directory_specification']

    # Save config files to the data directory
    save_path = config_dataset_general['path_saving_dataset']
    os.makedirs(save_path, exist_ok=True)
    save_config_to_data_dir(config_dataset_general, os.path.join(save_path, 'config_dataset_general.yaml'))
    save_config_to_data_dir(config_dataset, os.path.join(save_path, f'config_{which_dataset}.yaml'))

    # Initialize dataset
    dataset = get_dataset_class(which_dataset)(config_dataset, config_dataset_general)

    print('---------- config_dataset ----------')
    if config_dataset is not None:
        for key, value in config_dataset.items():
            print(key, ' : ', value)

    print('---------- config_dataset general ----------')
    if config_dataset_general is not None:
        for key, value in config_dataset_general.items():
            print(key, ' : ', value)

    if purpose_of_data == 'testing':
        print('--------------------------------Build testing dataset--------------------------------')
    elif purpose_of_data == 'training':
        print('--------------------------------Build training dataset--------------------------------')
    elif purpose_of_data == 'validation':
        print('--------------------------------Build validation dataset--------------------------------')
    else:
        raise TypeError('Purpose of data not known')
    
    dataset.build_dataset(config_dataset_general['sampling_iteration'])
if __name__ == '__main__':
    main()