import multiprocessing as mp
import os
import numpy as np
import h5py
from src.common_training.adaptive_sampling_schemes.help_functions.jacobian_geometry import get_parameters_to_be_sampled_based_on_training_gradients
from src.dataset_generation.support_functions import (
    IncrementalDatasetWriter,
    get_parameters_to_be_sampled
)


_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)


def _worker_init():
    for var in _THREAD_ENV_VARS:
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


class Generate_Dataset:
    """Base class for parametric-PDE dataset generation.

    Subclasses must set ``dataset_name`` and provide:
        - ``_solve_one_task(args)``: staticmethod that runs a single PDE solve
          and returns ``(params, fields_dict, times, jacobians_or_None, err)``.
          ``fields_dict`` maps field name to a single trajectory array (e.g.
          ``{'solution': u}``). ``jacobians_or_None`` mirrors that structure
          with parameter-sensitivity arrays when computed, else ``None``.
          On failure, returns ``(params, None, None, None, err_repr)``.
        - ``_build_task_args(self, parameters, seed)``: pack the args tuple
          consumed by ``_solve_one_task`` for one (parameter, seed) pair.
    """

    dataset_name: str = None

    def __init__(self, config_dataset: dict, config_dataset_general: dict):
        self.config_dataset = config_dataset
        self.purpose_of_data = config_dataset_general['purpose_of_data']
        self.sampling_info = config_dataset_general['sampling_info'][self.purpose_of_data]
        self.path_saving_dataset = config_dataset_general['path_saving_dataset']
        self.which_normalization_fields = config_dataset_general['which_normalization_fields']
        self.which_normalization_parameters = config_dataset_general['which_normalization_parameters']
        # Whether to compute and persist per-grid-point parameter sensitivities
        # alongside the fields. Off by default to keep the cheap path cheap.
        self.compute_jacobians = bool(config_dataset_general.get('compute_jacobians', False))
        self.use_jacobian_information = config_dataset_general['sampling_info']['validation']['use_jacobian_information']

        # Consistency between compute_jacobians (governs the dataset being written now)
        # and use_jacobian_information['use'] (consumes a 'jacobians' group from a
        # pre-existing training file at validation-generation time). Mismatches silently
        # produce a training file without jacobians that later crashes the validation
        # generation with a KeyError on f['jacobians'].
        if self.use_jacobian_information.get('use', False):
            if self.purpose_of_data == 'training' and not self.compute_jacobians:
                raise ValueError(
                    "config_dataset_general inconsistency: sampling_info.validation."
                    "use_jacobian_information.use=True requires compute_jacobians=True "
                    "when purpose_of_data='training', otherwise the training file written "
                    "now won't carry the 'jacobians' group the later validation step reads."
                )
            if self.purpose_of_data == 'validation':
                training_path = self.use_jacobian_information.get('path_to_training_data')
                if not training_path or not os.path.isfile(training_path):
                    raise FileNotFoundError(
                        f"use_jacobian_information.use=True but path_to_training_data "
                        f"does not exist: {training_path!r}"
                    )
                with h5py.File(training_path, 'r') as f:
                    if 'jacobians' not in f:
                        raise KeyError(
                            f"use_jacobian_information.use=True but training file "
                            f"{training_path!r} has no 'jacobians' group — regenerate it "
                            f"with compute_jacobians=True."
                        )

        os.makedirs(self.path_saving_dataset, exist_ok=True)

        self.number_of_ic_realizations = self.sampling_info.get('number_of_ic_realizations', 1)
        self.rng = np.random.default_rng()

    @staticmethod
    def _solve_one_task(args):
        raise NotImplementedError

    def _build_task_args(self, parameters, seed: int):
        raise NotImplementedError

    def build_dataset(self, sampling_iteration: int, parameters=None, overwrite: bool = True,
                      ic_realizations: int = None, update_normalization_stats: bool = True,
                      compute_jacobians: bool = None):
        if self.dataset_name is None:
            raise ValueError(f"{type(self).__name__} must set class attribute `dataset_name`.")

        if compute_jacobians is not None:
            self.compute_jacobians = bool(compute_jacobians)
            
        if self.purpose_of_data == 'validation' and self.use_jacobian_information['use'] and parameters is None:
            print('Getting parameters based on training jacobians information')
            parameters_to_be_sampled = get_parameters_to_be_sampled_based_on_training_gradients(self.use_jacobian_information)

        elif parameters is None:
            print('Getting parameters based on sampling info')
            parameters_to_be_sampled = get_parameters_to_be_sampled(self.sampling_info)
        else:
            print('Getting parameters from caller (not from config file)')
            parameters_to_be_sampled = parameters
            
        n_ic = ic_realizations if ic_realizations is not None else self.number_of_ic_realizations
        n_workers = int(os.environ.get("DATASET_GEN_WORKERS", "6"))

        seeds = self.rng.integers(0, 2**31 - 1, size=len(parameters_to_be_sampled) * n_ic)
        tasks = []
        idx = 0
        for p in parameters_to_be_sampled:
            for _ in range(n_ic):
                tasks.append(self._build_task_args(p, int(seeds[idx])))
                idx += 1

        ctx = mp.get_context("spawn")
        pool = ctx.Pool(processes=n_workers, maxtasksperchild=100, initializer=_worker_init)

        with IncrementalDatasetWriter(
            self.path_saving_dataset, self.dataset_name, self.purpose_of_data,
            self.which_normalization_fields, self.which_normalization_parameters, sampling_iteration,
            overwrite=overwrite, update_stats=update_normalization_stats,
            save_jacobians=self.compute_jacobians,
        ) as writer:
            for params, fields, T, jacobians, err in pool.imap_unordered(type(self)._solve_one_task, tasks, chunksize=1):
                print(f"params={params}")
                if fields is None:
                    print(f"  Skipping failed task: {err}")
                    continue
                writer.add_trajectory(fields, np.array(params), T, jacobians=jacobians)

        pool.close()
        pool.join()
        
        with h5py.File(f'{self.path_saving_dataset}/data_{self.purpose_of_data}_{self.dataset_name}_dataset.h5', 'r') as f:
            for group in f:
                if group == 'fields' or group == 'jacobians':
                    for i in f[group]:
                        print(f'{self.purpose_of_data} {group} - {i}, shape is {np.shape(f[group][i])}')
                else:  
                    print(f'{self.purpose_of_data} {group}, shape is {np.shape(f[group])}')
                    
        print(f"[{self.purpose_of_data}] Total simulated time series: {writer.count}")
        return 0