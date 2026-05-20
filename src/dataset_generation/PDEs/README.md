# Requirements to add an additional PDE solver

In `src.dataset_generation.PDEs` a new PDE solver can be added for a new `{new_PDE}` system.

# What to do

1. Create the directory `src/dataset_generation/PDEs/{new_PDE}/` with an `__init__.py` file.
2. Create the config `configs/configs_datasets/config_{new_PDE}.yaml`.
3. Create the script `src/dataset_generation/PDEs/{new_PDE}/{new_PDE}_class.py`.
4. In `{new_PDE}_class.py`:
   - Implement a module-level `_solve_one_task(args)` function (see contract below).
   - Define `class {New_PDE}_Dataset(Generate_Dataset)` that subclasses the base class in `src/dataset_generation/base_dataset.py`.
5. Register the new PDE in `src/dataset_generation/main.py`:
   - Add an import for your class at the top of the file.
   - Add an `elif which_dataset == '{new_PDE}':` branch that instantiates your class.
6. Set `which_dataset: '{new_PDE}'` in `configs/configs_datasets/config_dataset_general.yaml` when you want to generate data for your PDE.

# Config requirements

`sampling_info` lives in `configs/configs_datasets/config_dataset_general.yaml` (shared across PDEs) and must contain entries for `training`, `validation`, and `testing`. Each entry must contain at least `which_sampling`, `number_of_samples`, and the corresponding sampling bounds. When switching `which_dataset` between PDEs, update `sampling_info` accordingly — bounds and parameter counts are PDE-specific.

`configs/configs_datasets/config_{new_PDE}.yaml` should hold only PDE-specific settings (e.g. `n_grid_points`, `domain_length`). See `configs/configs_datasets/config_burgers_1D.yaml` for a reference.

# Class requirements

Subclassing `Generate_Dataset` removes all dataset-generation boilerplate (parameter resolution, multiprocessing pool, `IncrementalDatasetWriter`, normalization tracking). The subclass only declares what is PDE-specific:

1. **`dataset_name`** (class attribute): used as the suffix of the saved HDF5 file, e.g. `'burgers_1D'`.
2. **`_solve_one_task`** (staticmethod, bound from the module-level function via `_solve_one_task = staticmethod(_solve_one_task)`): runs a single PDE solve. Contract:
   - Input: an args tuple produced by `_build_task_args`.
   - Returns `(params, fields_dict, times, err)` on success, with `fields_dict` mapping field name to a single trajectory array (e.g. `{'solution': u}`).
   - On failure returns `(params, None, None, err_repr)` — the base class skips and logs the error.
   - Must be defined at module level (not as a closure) so it can be pickled and sent to spawn workers.
3. **`_build_task_args(self, parameters, seed)`**: pack the per-task args tuple consumed by `_solve_one_task`. Free to read PDE-specific config off `self`.
4. **`__init__`**: call `super().__init__(config_dataset, config_dataset_general)` first, then read PDE-specific fields off `config_dataset` (grid resolution, domain size, number of solver retries, …).

`build_dataset(sampling_iteration, parameters=None, overwrite=True, ic_realizations=None, update_normalization_stats=True)` is inherited and does not need to be overridden in normal cases. The adaptive sampling loop supplies an explicit `parameters` argument and `overwrite=False` to append metric-driven trajectories; the initial build uses the defaults. `number_of_ic_realizations` is read from `sampling_info` and defaults to 1 — PDEs without IC randomness can simply ignore the seed inside `_solve_one_task`.

```python
from src.dataset_generation.base_dataset import Generate_Dataset


def _solve_one_task(args):
    # ... unpack args, run solver, return (params, {'solution': field}, T, None)
    ...


class New_PDE_Dataset(Generate_Dataset):
    dataset_name = 'new_PDE'
    _solve_one_task = staticmethod(_solve_one_task)

    def __init__(self, config_dataset, config_dataset_general):
        super().__init__(config_dataset, config_dataset_general)
        self.n_grid_points = config_dataset.get('n_grid_points', 64)
        # ... other PDE-specific config

    def _build_task_args(self, parameters, seed):
        return (*parameters, self.n_grid_points, seed)
```

All support functions are available via `from src.dataset_generation.support_functions import *`.

# Reference implementation

See `src/dataset_generation/PDEs/burgers_1D/burgers_1D_class.py` for a complete working example.
