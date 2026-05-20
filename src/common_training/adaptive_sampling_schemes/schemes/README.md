# Requirements adaptive sampling schemes

Each scheme in `src.common_training.adaptive_sampling_schemes.schemes` decides where the PDE solver gets called next during the adaptive sampling loop. The training driver is agnostic of the scheme: it instantiates the scheme via the dispatcher in `src.common_training.adaptive_sampling_schemes.__init__` and calls `sample(...)` once per cycle from `src.common_training.adaptive_sampling`.

# How to set up a new scheme called {new_scheme} in src.common_training.adaptive_sampling_schemes.schemes:

1) Build a directory `src.common_training.adaptive_sampling_schemes.schemes.{new_scheme}` and the script `src.common_training.adaptive_sampling_schemes.schemes.{new_scheme}.sampling_scheme.py`;

2) Build a class `{new_scheme}` which inherits from `AdaptiveSamplingScheme` (in `src.common_training.adaptive_sampling_schemes.common_functions`) and in the `__init__` function takes `(self, config_sampling: dict, config_general_sampling: dict, config_training: dict, config_dataset: dict, config_dataset_general: dict, parameters_graph: Parameters_Graph)` and calls `super().__init__(...)` with the same six args before reading any scheme-specific fields;

3) Update the function `src.common_training.adaptive_sampling_schemes.__init__.py` to have `elif which_adaptive_sampling_scheme == '{new_scheme}': return {new_scheme}(config_sampling, config_general_sampling, config_training, config_dataset, config_dataset_general, parameters_graph)`;

4) Add a config file in `configs.configs_sampling_schemes` called `config_{new_scheme}.yaml` which is read by the class as `config_sampling`. The filename must match the dispatch key — `src.common_training.main` builds the path as `f'configs/configs_sampling_schemes/config_{which_sampling}.yaml'`;

5) Set `which_adaptive_sampling_scheme: '{new_scheme}'` in `configs.config_general_sampling.yaml` for the run.

# Requirements of the class {new_scheme} to function within the adaptive sampling loop

1) the class `{new_scheme}` must implement `sample(self, model_trained, initial_training_dataset: str, initial_validation_dataset: str, training_count: int)` which is called once per cycle by `src.common_training.adaptive_sampling.adaptive_sampling_cycle`. It must return `True` to continue with another cycle and `False` to stop (typically `False` when no new points were proposed or the solver budget is exhausted).

2) inside `sample()`, before any call to the PDE solver, snapshot the current size of each h5 dataset that will be appended to via `start_idx = self._snapshot_param_count(dataset_path)`. After all solver calls have finished, register the new rows on `self.parameters_graph` via `self._register_new_trajectories(dataset_path, start_idx, purpose_of_data)`. Without the snapshot, `_register_new_trajectories` re-registers existing rows; without the register call, `self.parameters_graph` drifts out of sync with the h5 files.

3) route every call to the PDE solver through `self.run_solver_on_new_parameters(new_parameters, dataset_path, purpose_of_data, training_count)`. This is the only entry point that enforces the solver budget (`self._max_solver_calls`) and dispatches the right PDE dataset class via `get_dataset_class(self.which_PDE)`, so no PDE-specific code lives in the scheme.

4) after writing to both training and validation files in the same cycle, call `check_no__doubles_training_validation(initial_training_dataset, initial_validation_dataset)` from `src.common_training.common_functions` so a proposal collision between the two splits surfaces immediately.

5) do not re-store the configs or `parameters_graph` on `self` in `__init__` — the base class already does it. Read only scheme-specific fields after `super().__init__(...)`.

# What is provided by `AdaptiveSamplingScheme`

After `super().__init__(...)` runs, every scheme has access to:

1) **Config refs**: `self.config_sampling`, `self.config_general_sampling`, `self.config_training`, `self.config_dataset`, `self.config_dataset_general`, `self.parameters_graph`.

2) **Parameter-space metadata**: `self.which_PDE`, `self.dimensions_to_sample`, `self.to_sample_dims`, `self.fixed_values`, `self.total_dim`, `self.other_dims`, `self.dim_pairs`, `self.dim_triples`, `self.dim_singles`, `self.radius_neighbour`, `self.parameter_names`, `self.param_min_per_dim`, `self.param_max_per_dim` (use the last two to clip proposals). `dim_singles` is the 1-D fallback (wrapped as 1-tuples), used by callers when `dim_pairs` is empty (only one varying dim).

3) **Solver budget**: `self._max_solver_calls`, `self._solver_calls`, `self._check_solver_budget()`. The counter is seeded with the trajectories already on the graph at `training_count = 0`, so the cap covers initial dataset + adaptive additions together.

4) **h5 / graph helpers**: `self._snapshot_param_count(dataset_path)`, `self._param_count(h5file)`, `self._read_params_slice(h5file, start_idx)`, `self._register_new_trajectories(dataset_path, start_idx, purpose_of_data)`.

5) **Solver dispatch**: `self.run_solver_on_new_parameters(new_parameters, dataset_path, purpose_of_data, sampling_iteration)` — budget-checked, append-only PDE solver call.

6) **Metric / plotting helpers** (used by metric-driven schemes; ignore them if your scheme samples without metrics): `self.update_nearest_neighbours_in_parameters_graph()`, `self.update_errors_in_parameters_graph(model, nodes, dataset_path)`, `self.plot_heat_map_on_plane(...)`, `self.plot_train_val_distribution(...)`.

# Per-iteration diagnostic plots (standard block)

Every scheme that wants visual diagnostics emits the same core figures, once per `sample()` call, before any solver call so the plots reflect the state the model was actually trained on this cycle. The shared recipe is:

1) Call `self.update_errors_in_parameters_graph(model_trained, self.parameters_graph.training_nodes, initial_training_dataset)` and the same on the validation split, so each node carries an `MSE` entry for the just-trained model.

2) For every projection in `self.dim_pairs` (and `self.dim_triples` when more than two varying dims), emit:
    - `self.plot_heat_map_on_plane(self.parameters_graph.training_nodes, dims, ['MSE', self.which_field_to_plot], 'training', training_count, self.parameters_graph.param_scale, self.parameters_graph.param_min)`
    - same call with `validation_nodes` / `'validation'`
    - `self.plot_train_val_distribution(self.parameters_graph.training_nodes, self.parameters_graph.validation_nodes, dims, training_count, self.parameters_graph.param_scale, self.parameters_graph.param_min)`

    When there is only one varying dim, `dim_pairs` is empty; fall back to `self.dim_singles` so the diagnostics are still emitted. Both `plot_heat_map_on_plane` and `plot_train_val_distribution` accept 1-, 2-, and 3-D projections — the 1-D variant draws the metric on a log y-axis (heat map) or the train/val split as a strip (distribution).

3) `self.which_field_to_plot` is the field key passed into `plot_heat_map_on_plane`. Read it in `__init__` as `self.which_field_to_plot = config_sampling.get('which_field_to_plot', 'solution')` and set it in `config_{new_scheme}.yaml`.

Scheme-specific panels (diversity, jacobian mismatch, etc.) are added on top of this block by the scheme itself — see `Jacobian_Based._plot_iteration_diagnostics` and `Error_Based.sample` for examples.

# Reference patterns

- **Metric-driven** (`Error_Based`, `Jacobian_Based`): inside `sample()`, snapshot indices → update per-node metrics on `self.parameters_graph` → propose new points from the graph using those metrics → call `run_solver_on_new_parameters` for each `(purpose, metric)` combination → register the new trajectories. `Jacobian_Based.sample` also interjects a scheme-specific graph update (`update_united_graph`) between solve and register; that is the only reason snapshot/solve/register is not bundled into a single helper.

- **Non-metric** (`Random_Based`): inside `sample()`, snapshot indices → draw new parameters from a sampler (e.g. `random_grid` in `src.dataset_generation.support_functions`) → call `run_solver_on_new_parameters` for training and validation → register the new trajectories. No metric update, no per-node proposal step.
