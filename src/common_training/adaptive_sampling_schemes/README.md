# Adaptive sampling schemes

This directory contains a sequence of adaptive sampling schemes used to study the effect of different adaptive sampling schemes on various Deep Learning models on various PDEs. 

The objective is to characterize each adaptive sampling scheme by an *implicit bias* often overlooked in the literature and study its behaviour when coupled with the biases of the DL models and the physics of a given PDE. For example a uniform sampling implicitely assumes that the physics of the solution is equally difficult to be learned everywhere, and thus uniform sampling is expected to perform better than sparse sampling or error based sampling.

# Error based sampling

## Per-iteration flow

One call to `Error_Based.sample()`:
1. Record the current sizes of the training and validation HDF5 files (`start_idx_{train,val}`) so new trajectories can be located at the end.
2. For every existing node in the parameters graph, compute MSE (model vs. ground truth) and diversity (manifold distance to neighbours).
3. For each (dataset, metric) pair, call `call_solver_based_on_metric`: draw candidate parameters around nodes whose last metric value exceeds `tolerance`, solve the PDE for each, append the resulting trajectories to the HDF5 file.
4. After all four sub-calls have run, `_register_new_trajectories` scans each file from its recorded `start_idx` and registers every appended trajectory on the graph via `Parameters_Graph.add_point` (merging counts/indices when a new param rounds to an existing node key).

The graph is intentionally **frozen** for the whole `sample()` call. New nodes only appear at the end, so within any sub-call every node is guaranteed to carry the metric being queried — no "node without MSE" / "node without diversity" special cases.

## Config keys (`configs/configs_sampling_schemes/config_Error_Based.yaml`)

```yaml
sampling_info:
  diversity:
    tolerance: <float>        # only sample around nodes whose latest diversity exceeds this
    samples_per_point: <int>  # attempts per eligible node per iteration
    distance: <float>         # normalized perturbation radius (see below)
  MSE:
    tolerance: <float>
    samples_per_point: <int>
    distance: <float>
```

`distance` and `radius_neighbour` (in `config_general_sampling.yaml`) are both **normalized** radii: they express a fraction of each dimension's range. Perturbations are drawn in normalized coordinates and mapped back to raw units, so a `distance` of 0.1 means "10% of the span along every sampled dimension". This matches the kd-tree query used by `Parameters_Graph.compute_neighbours`.

Each metric gets its own `distance` because diversity and error typically warrant different exploration radii (diversity probes the manifold structure over a wider neighbourhood; MSE refines locally around high-error points).

## Checkpoint layout

Every checkpoint produced by an adaptive run — including the iteration-0 baseline — lives inside that run's own scheme directory, so different adaptive-sampling variants (same physics / dataset / model / training `description`, but different adaptive-sampling scheme or `description`) cannot overwrite each other's checkpoints.

```
<dir_no_adaptive_sampling>/
  adaptive_sampling_schemes/
    <scheme>/<description>/       <-- this is dir_adaptive_sampling
      checkpoints/
        checkpoint_0           <-- iteration-0 baseline (per-scheme)
        model_0
        checkpoint_1           <-- adaptive iterations
        model_1
        checkpoint_2
        model_2
        ...
      Parameters_Graphs/
      scripts/                  (config backup)
```

Where:
- `dir_no_adaptive_sampling = <physics_model>/<which_dataset>/<which_model>/<training.description>`
- `dir_adaptive_sampling    = <dir_no_adaptive_sampling>/adaptive_sampling_schemes/<scheme>/<sampling.description>`

### Routing rule

`save_checkpoint` / `load_checkpoint` in `common_training/common_functions.py` always pick `dir_adaptive_sampling/checkpoints` when an adaptive run is active, regardless of `training_number`. Purely non-adaptive runs (no `dir_adaptive_sampling` on `config_training`) fall back to `dir_no_adaptive_sampling/checkpoints`.

### Implications for testing

`common_testing/main.py` builds `checkpoint_path` as `os.path.join(path_to_model, 'adaptive_sampling_schemes', path_adaptive_sampling_scheme, which_checkpoint)` for every `which_checkpoint` value, so `config_testing.which_checkpoint: 'checkpoints/checkpoint_N'` always resolves inside the scheme dir.

Configs are backed up to `dir_adaptive_sampling/scripts/` (via `backup_scripts`), which is where the testing script looks for the snapshotted training configs.

## Resume / partial-run recovery

The adaptive loop writes `checkpoint_{training_count}` at the end of every training cycle (the within-cycle save mechanism in `training_loop.py` uses `self.training_number`, which `Adaptive_Sampling.perform_training_cycle` sets to the current `training_count`). To resume from iteration N:

- Set `max_iteration_to_keep: N` in `config_general_sampling.yaml`.

That single setting does three things in `Adaptive_Sampling.__init__`:
1. Truncates both HDF5 datasets to drop trajectories with `sampling_iteration > N`. Training rows that were promoted from validation after iteration N (`moved_from_validation_at_iteration > N`) are restored to the validation file with their original `sampling_iteration` before being dropped from training, so the pre-promotion split is reconstructed exactly.
2. Initializes `self.training_count = N` so numbering resumes at `N+1`.
3. Loads `checkpoint_{N}` from `dir_adaptive_sampling/checkpoints` (matching the unified routing rule above), so the loaded model stays in sync with the truncated dataset.

For a fresh run, omit `max_iteration_to_keep` (or set it to null); the loader falls back to `checkpoint_0` inside the same `dir_adaptive_sampling/checkpoints`. Set `first_model_trained: false` if you instead want the adaptive run to start by performing the initial (iteration 0) training itself (which then writes `checkpoint_0` into the scheme dir for subsequent runs to resume from).
