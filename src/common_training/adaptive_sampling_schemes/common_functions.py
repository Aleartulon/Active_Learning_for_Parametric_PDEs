import os
import numpy as np
import h5py
import torch as tc
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle
from itertools import combinations
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader
from src.common_training.common_functions import PDEDataset
from src.common_training.adaptive_sampling_schemes.help_functions.jacobian_geometry import node_key
from src.dataset_generation.support_functions import load_normalization_statistics, inverse_normalize_vector
from src.dataset_generation.main import get_dataset_class

class AdaptiveSamplingScheme():
    #Base for sampling schemes. Tracks cumulative solver invocations across the
    #whole adaptive run and exposes a budget check so subclasses can short-circuit
    #before calling the PDE solver. The counter is seeded with the points already
    #present in parameters_graph at training_count = 0, so the cap covers the
    #initial dataset together with anything added by adaptive sampling.

    def __init__(self, config_sampling: dict, config_general_sampling: dict, config_training: dict,
                 config_dataset: dict, config_dataset_general: dict, parameters_graph: 'Parameters_Graph'):
        #stash config refs and graph
        self.config_sampling = config_sampling
        self.config_general_sampling = config_general_sampling
        self.config_training = config_training
        self.config_dataset = config_dataset
        self.config_dataset_general = config_dataset_general
        self.parameters_graph = parameters_graph

        #fields shared by every adaptive scheme
        self.compute_jacobians_when_solving_PDE = config_general_sampling['compute_jacobians_when_solving_PDE']
        self.radius_neighbour = config_general_sampling['radius_neighbour']
        self.parameter_names = config_general_sampling.get('parameter_names', None)
        self.which_PDE = config_general_sampling['which_PDE']

        #dimensions split (sampled vs fixed) used by every scheme that draws new points
        self.dimensions_to_sample = config_general_sampling['dimensions_to_sample']
        self.to_sample_dims = list(self.dimensions_to_sample['to_sample'])
        self.fixed_values = list(self.dimensions_to_sample['fixed'])
        self.total_dim = len(self.to_sample_dims) + len(self.fixed_values)
        self.other_dims = [d for d in range(self.total_dim) if d not in self.to_sample_dims]
        # All 2-D projections we need to plot: one per pair of varying dims
        # (e.g. 3 varying dims → (0,1), (0,2), (1,2)).
        self.dim_pairs = list(combinations(self.to_sample_dims, 2))
        # 3-D projections (empty when fewer than 3 varying dims; that's fine,
        # the iteration loops just no-op).
        self.dim_triples = list(combinations(self.to_sample_dims, 3))
        # 1-D fallback: only used by callers when there is a single varying dim
        # (no pairs to plot). Wrapped as 1-tuples so it matches the dim_pairs
        # / dim_triples iteration convention.
        self.dim_singles = [(d,) for d in self.to_sample_dims]

        #optional override for IC realizations per proposed parameter point,
        #split per purpose. None for an entry = defer to the PDE class default
        #from config_dataset.
        ic_cfg = config_sampling.get('ic_realizations', {}) or {}
        self.ic_realizations_training = ic_cfg.get('training', None)
        self.ic_realizations_validation = ic_cfg.get('validation', None)

        #per-dimension min/max from initial training nodes (used to clip new proposals)
        training_keys = np.asarray(list(parameters_graph.training_nodes.keys()), dtype=float)
        self.param_min_per_dim = training_keys.min(axis=0)
        self.param_max_per_dim = training_keys.max(axis=0)
        print("-------------------- Maxima and minima parameters found by adaptive sampling initialization: --------------------")
        print(self.param_max_per_dim)
        print(self.param_min_per_dim)
        print("--------------------")

        #solver-budget bookkeeping
        self._max_solver_calls = config_general_sampling.get('maximum_number_solver_calls', None)
        self._solver_calls = (
            sum(n['count'] for n in parameters_graph.training_nodes.values())
            + sum(n['count'] for n in parameters_graph.validation_nodes.values())
        )

    def _ic_realizations_for(self, purpose_of_data: str):
        if purpose_of_data == 'training':
            return self.ic_realizations_training
        if purpose_of_data == 'validation':
            return self.ic_realizations_validation
        raise ValueError(f"Unknown purpose_of_data: {purpose_of_data}")

    def update_nearest_neighbours_in_parameters_graph(self):
        self.parameters_graph.compute_neighbours(
            mode='knn', query_nodes=self.parameters_graph.training_nodes,
            reference_nodes=self.parameters_graph.training_nodes, k=1,
        )
        self.parameters_graph.compute_neighbours(
            mode='knn', query_nodes=self.parameters_graph.validation_nodes,
            reference_nodes=self.parameters_graph.validation_nodes, k=1,
        )

    def update_errors_in_parameters_graph(self, model_trained, nodes: dict, dataset_path: str):
        #Compute per-parameter MSE on the given node set against its dataset and stash
        #the result on the graph. Needed by every scheme (proposal-driving for MSE-based
        #ones, validation→training promotion check for everyone).
        batch_size = self.config_general_sampling.get('batch_size', 16)
        num_workers = self.config_general_sampling.get('num_workers', 4)
        compute_mse_per_parameter(model_trained, dataset_path, nodes,
                                  batch_size=batch_size, num_workers=num_workers,
                                  normalization_fields=self.config_training['which_normalization_fields'],
                                  normalization_parameters=self.config_training['which_normalization_parameters'])

    @staticmethod
    def _param_count(h5file):
        node = h5file['parameters']
        return node.shape[0] if isinstance(node, h5py.Dataset) else len(node)

    def _snapshot_param_count(self, dataset_path: str) -> int:
        with h5py.File(dataset_path, 'r') as f:
            return self._param_count(f)

    @staticmethod
    def _read_params_slice(h5file, start_idx: int):
        node = h5file['parameters']
        if isinstance(node, h5py.Dataset):
            return node[start_idx:]
        n = len(node)
        return np.stack([node[str(i)][()] for i in range(start_idx, n)], axis=0)

    def _register_new_trajectories(self, dataset_path: str, start_idx: int, purpose_of_data: str):
        with h5py.File(dataset_path, 'r') as f:
            total = self._param_count(f)
            if total <= start_idx:
                return
            written_params = self._read_params_slice(f, start_idx)
        for offset, p in enumerate(written_params):
            key = node_key(p)
            self.parameters_graph.add_point(
                key, {'count': 1, 'index': [start_idx + offset]}, purpose_of_data
            )
        #If the file carries the moved_from_validation_at_iteration column (set up by the
        #validation→training move path), keep it in lock-step with the per-row datasets
        #so truncate_above_iteration can mask by row position. Solver-added rows are not
        #moved-from-validation by definition, so -1 is the correct value.
        if purpose_of_data == 'training':
            with h5py.File(dataset_path, 'r+') as f:
                if 'moved_from_validation_at_iteration' in f:
                    dset = f['moved_from_validation_at_iteration']
                    if dset.shape[0] < total:
                        old_len = int(dset.shape[0])
                        dset.resize(total, axis=0)
                        dset[old_len:] = -1
        #count every trajectory written by the solver, including duplicates of an existing
        #parameter key (count>1). Keeps _solver_calls aligned with the seed in __init__.
        self._solver_calls += (total - start_idx)

    def run_solver_on_new_parameters(self, new_parameters: list, dataset_path: str,
                                     purpose_of_data: str, sampling_iteration: int):
        #Solve the PDE for a list of pre-computed parameter tuples and append the
        #resulting trajectories to dataset_path. Proposal generation lives in the
        #subclass; this helper only enforces the solver budget and drives the writer.
        if not self._check_solver_budget():
            print(f"Solver budget reached ({self._max_solver_calls} calls); skipping.")
            return 0

        if len(new_parameters) == 0:
            return 0

        #instantiate the PDE dataset class so it handles IC generation, solver, and dataset writing.
        #Override path_saving_dataset and purpose_of_data so trajectories are appended to the existing file.
        cfg_ds_general = {
            **self.config_dataset_general,
            'purpose_of_data': purpose_of_data,
            'path_saving_dataset': os.path.dirname(dataset_path),
        }
        cfg_ds = {**self.config_dataset, 'benchmark_jacobian_overhead': False}
        pde_dataset = get_dataset_class(self.which_PDE)(cfg_ds, cfg_ds_general)
        pde_dataset.build_dataset(sampling_iteration=sampling_iteration + 1,
                                  parameters=np.asarray(new_parameters),
                                  overwrite=False,
                                  ic_realizations=self._ic_realizations_for(purpose_of_data),
                                  update_normalization_stats=False,
                                  compute_jacobians=self.compute_jacobians_when_solving_PDE)

        return len(new_parameters)

    def plot_heat_map_on_plane(self, dictionary_of_errors: dict, which_dimensions: list, which_error,
                               training_or_validation: str, training_count: int,
                               param_scale=None, param_min=None):
        n_dims = len(which_dimensions)
        if n_dims not in (1, 2, 3):
            raise ValueError(f"which_dimensions must have 1, 2 or 3 entries, got {n_dims}.")

        key_path = [which_error] if isinstance(which_error, str) else list(which_error)
        label = '/'.join(key_path)

        def lookup(d):
            for k in key_path:
                if not isinstance(d, dict) or k not in d:
                    return None
                d = d[k]
            if isinstance(d, list):
                return d[-1] if d else None
            return d

        coords = [[] for _ in range(n_dims)]
        error = []
        for key in dictionary_of_errors:
            value = lookup(dictionary_of_errors[key])
            if value is None:
                continue
            for i, d in enumerate(which_dimensions):
                coords[i].append(key[d])
            error.append(value)

        coords = [np.array(c) for c in coords]
        error = np.array(error)

        if error.size == 0:
            return

        positive = error[error > 0]
        if positive.size == 0:
            return
        vmin = positive.min()
        vmax = positive.max()
        if vmax <= vmin:
            vmax = vmin * 10 if vmin > 0 else 1.0

        scales = [param_scale[d] if param_scale is not None else 1.0 for d in which_dimensions]
        mins = [param_min[d] if param_min is not None else 0.0 for d in which_dimensions]

        # Resolve human-readable axis names if configured; otherwise fall back to the dim index.
        def axis_name(idx):
            if self.parameter_names is not None and idx < len(self.parameter_names):
                return self.parameter_names[idx]
            return f'Dimension {idx}'
        names = [axis_name(d) for d in which_dimensions]

        safe_label = label.replace('/', '_')
        out_dir = self.config_general_sampling['dir_adaptive_sampling'] + '/Parameters_Graphs/'
        dim_str = ''.join(str(d) for d in which_dimensions)

        # The neighbour radius is defined in normalized parameter space, so in the
        # 'physical' view it becomes an ellipsoid with axes r*scale_d. Collapse to a
        # single radius using the geometric mean of the scales so it stays visually
        # readable when axes have very different ranges. (Only drawn in 2-D below;
        # sphere overlays in 3-D would clutter the figure.)
        radius_geom_mean = self.radius_neighbour * np.power(np.prod(scales), 1.0 / n_dims)

        variants = [
            ('physical', coords, names, radius_geom_mean),
            ('normalized',
             [(c - mins[i]) / scales[i] for i, c in enumerate(coords)],
             [f'{n} (normalized)' for n in names],
             self.radius_neighbour),
        ]

        for suffix, xyz, axis_labels, radius in variants:
            fig = plt.figure()
            if n_dims == 3:
                ax = fig.add_subplot(111, projection='3d')
            else:
                ax = fig.add_subplot(111)
            if n_dims == 1:
                # 1-D fallback: param on x-axis, metric value on y-axis (log scale).
                # No colormap needed; skip the diversity radius overlay too.
                ax.scatter(xyz[0], np.clip(error, vmin, None), s=40, c='steelblue')
                ax.set_yscale('log')
                ax.set_ylim(vmin, vmax)
                ax.set_xlabel(axis_labels[0])
                ax.set_ylabel(f'{label} (log)')
                ax.grid(True, alpha=0.3, which='both')
            else:
                sc = ax.scatter(*xyz, c=np.clip(error, vmin, None), cmap='winter', s=40,
                                norm=LogNorm(vmin=vmin, vmax=vmax))
                fig.colorbar(sc, ax=ax, label=f'{label} (log)')
                
                if key_path[0] == 'diversity' and n_dims == 2:
                    for xi, yi in zip(xyz[0], xyz[1]):
                        ax.add_patch(Circle((xi, yi), radius,
                                            fill=False, edgecolor='red', linewidth=0.5, alpha=0.5))
                    ax.set_aspect('equal', adjustable='datalim')
                ax.set_xlabel(axis_labels[0])
                ax.set_ylabel(axis_labels[1])
                if n_dims == 3:
                    ax.set_zlabel(axis_labels[2])
            ax.set_title(f'{training_or_validation} {label} heat map ({suffix})')
            plt.savefig(out_dir + f'/{training_or_validation}_{safe_label}_dims{dim_str}_heat_map_{training_count}_{suffix}.png', dpi=150)
            plt.close(fig)

    def plot_train_val_distribution(self, training_nodes: dict, validation_nodes: dict,
                                    which_dimensions: list, training_count: int,
                                    param_scale=None, param_min=None):
        #Scatter of training (blue) and validation (red) parameter samples on the
        #given 2-D or 3-D projection of parameter space. Mirrors plot_heat_map_on_plane's
        #physical/normalized dual-variant convention so the figures stack visually with it.
        n_dims = len(which_dimensions)
        if n_dims not in (1, 2, 3):
            raise ValueError(f"which_dimensions must have 1, 2 or 3 entries, got {n_dims}.")

        def _coords(nodes):
            if not nodes:
                return [np.empty(0) for _ in range(n_dims)]
            keys = np.asarray(list(nodes.keys()), dtype=float)
            return [keys[:, d] for d in which_dimensions]

        train_coords = _coords(training_nodes)
        val_coords = _coords(validation_nodes)
        if train_coords[0].size == 0 and val_coords[0].size == 0:
            return

        scales = [param_scale[d] if param_scale is not None else 1.0 for d in which_dimensions]
        mins = [param_min[d] if param_min is not None else 0.0 for d in which_dimensions]

        def _axis_name(idx):
            if self.parameter_names is not None and idx < len(self.parameter_names):
                return self.parameter_names[idx]
            return f'Dimension {idx}'
        names = [_axis_name(d) for d in which_dimensions]

        out_dir = self.config_general_sampling['dir_adaptive_sampling'] + '/Parameters_Graphs/'
        dim_str = ''.join(str(d) for d in which_dimensions)

        variants = [
            ('physical', train_coords, val_coords, names),
            ('normalized',
             [(c - mins[i]) / scales[i] for i, c in enumerate(train_coords)],
             [(c - mins[i]) / scales[i] for i, c in enumerate(val_coords)],
             [f'{n} (normalized)' for n in names]),
        ]

        for suffix, train_xyz, val_xyz, axis_labels in variants:
            fig = plt.figure()
            if n_dims == 3:
                ax = fig.add_subplot(111, projection='3d')
            else:
                ax = fig.add_subplot(111)
            if n_dims == 1:
                # 1-D: plot a strip on a constant y-line so both sets are visible.
                if train_xyz[0].size > 0:
                    ax.scatter(train_xyz[0], np.zeros_like(train_xyz[0]),
                               c='blue', s=20, alpha=0.6,
                               label=f'training ({train_xyz[0].size})')
                if val_xyz[0].size > 0:
                    ax.scatter(val_xyz[0], np.zeros_like(val_xyz[0]),
                               c='red', s=20, alpha=0.6,
                               label=f'validation ({val_xyz[0].size})')
                ax.set_yticks([])
                ax.set_xlabel(axis_labels[0])
            else:
                if train_xyz[0].size > 0:
                    ax.scatter(*train_xyz, c='blue', s=20, alpha=0.6,
                               label=f'training ({train_xyz[0].size})')
                if val_xyz[0].size > 0:
                    ax.scatter(*val_xyz, c='red', s=20, alpha=0.6,
                               label=f'validation ({val_xyz[0].size})')
                ax.set_xlabel(axis_labels[0])
                ax.set_ylabel(axis_labels[1])
                if n_dims == 3:
                    ax.set_zlabel(axis_labels[2])
            ax.set_title(f'training/validation distribution ({suffix})')
            ax.legend(loc='best', fontsize='small')
            plt.savefig(
                out_dir + f'/train_val_distribution_dims{dim_str}_{training_count}_{suffix}.png',
                dpi=150,
            )
            plt.close(fig)

    def _check_solver_budget(self) -> bool:
        if self._max_solver_calls is None:
            return True
        return self._solver_calls < self._max_solver_calls


class Parameters_Graph():
    
    #this class is a graph where the nodes are parameters and metrics values associated to that node (like errors, weight gradients, manifold gradients and so on)
    #that can be useful for deciding where to sample next.
    #can we model the flow of information between the nodes given the metrics to decide where to sample (?). can it be useful?
    
    def __init__(self, config_sampling:dict, config_training: dict, initial_training_dataset:str, initial_validation_dataset:str):

        #define config files
        self.config_sampling = config_sampling
        self.config_training = config_training

        #define training/validation nodes and edges
        self.training_nodes = self.get_parameter_instances_from_dataset(initial_training_dataset)
        self.validation_nodes = self.get_parameter_instances_from_dataset(initial_validation_dataset)
        self.edges = self.initialize_edges()

        #parameter-space extrema, used to scale coordinates before any distance query
        all_keys = np.asarray(list(self.training_nodes.keys()) + list(self.validation_nodes.keys()), dtype=float)
        self.param_min = all_keys.min(axis=0)
        self.param_max = all_keys.max(axis=0)
        self.param_scale = self.param_max - self.param_min
        self.param_scale[self.param_scale == 0] = 1.0
        return None
    
    def initialize_edges(self):
        return []
    
    def compute_neighbours(self, mode: str, query_nodes: dict = None,
                           reference_nodes: dict = None, include_self: bool = False,
                           radius: float = None, k: int = None):
        if query_nodes is None:
            query_nodes = self.training_nodes
        if reference_nodes is None:
            reference_nodes = query_nodes

        query_keys = list(query_nodes.keys())
        ref_keys = list(reference_nodes.keys())
        query_coords = np.asarray(query_keys, dtype=float)
        ref_coords = np.asarray(ref_keys, dtype=float)

        tree = cKDTree((ref_coords - self.param_min) / self.param_scale)
        scaled_query = (query_coords - self.param_min) / self.param_scale

        if mode == 'radius':
            if radius is None:
                raise ValueError("mode='radius' requires `radius`.")
            neighbours_idx = tree.query_ball_point(scaled_query, r=radius)
        elif mode == 'knn':
            if k is None:
                raise ValueError("mode='knn' requires `k`.")
            # ask for one extra so we can drop self when include_self=False
            k_eff = k + (0 if include_self else 1)
            k_eff = min(k_eff, len(ref_keys))
            dist, idx = tree.query(scaled_query, k=k_eff)
            if idx.ndim == 1:
                idx = idx[:, None]
                dist = dist[:, None]
            neighbours_idx = idx.tolist()
            neighbours_dist = dist.tolist()
        else:
            raise ValueError(f"mode must be 'radius' or 'knn', got '{mode}'.")

        neighbours = {}
        for i, qk in enumerate(query_keys):
            idx_list = neighbours_idx[i]
            if mode == 'knn':
                pairs = [(ref_keys[j], d) for j, d in zip(idx_list, neighbours_dist[i])
                         if include_self or ref_keys[j] != qk]
                pairs = pairs[:k]
                nbrs = [p[0] for p in pairs]
                if pairs:
                    nn_key, nn_dist_norm = pairs[0]
                    nn_dist_raw = float(np.linalg.norm(
                        np.asarray(qk, dtype=float) - np.asarray(nn_key, dtype=float)))
                    query_nodes[qk]['lenght_nearest_neighbour'] = [nn_dist_norm, nn_dist_raw] # lenght_nearest_neighbour is now [normalized_distance, unnormalized_distance], where the unnormalized one is the Euclidean distance between the original (unscaled) parameter tuples.
                else:
                    query_nodes[qk]['lenght_nearest_neighbour'] = None 
            else:
                nbrs = [ref_keys[j] for j in idx_list if include_self or ref_keys[j] != qk]
            neighbours[qk] = nbrs
        return neighbours
    
    def add_point(self, node:list, value: dict, training_or_validation:str):
        if training_or_validation == 'training':
            target = self.training_nodes
        elif training_or_validation == 'validation':
            target = self.validation_nodes
        else:
            raise ValueError(f"training_or_validation must be 'training' or 'validation', got '{training_or_validation}'.")

        if node in target:
            target[node]['count'] += value['count']
            target[node]['index'].extend(value['index'])
        else:
            target[node] = value

    def get_parameter_instances_from_dataset(self, dataset_path: str):
        dict = {}
        with h5py.File(dataset_path, 'r') as f:
            if isinstance(f['parameters'], h5py.Dataset):
                parameters = f['parameters'][()]
            else:
                n = len(f['parameters'])
                parameters = np.stack([f['parameters'][str(i)][()] for i in range(n)], axis=0)
        for index, p in enumerate(parameters):
            key = node_key(p)
            if key not in dict:
                dict[key] = {'count': 1, 'index': [index]}
            else:
                dict[key]['count']+=1
                dict[key]['index'].append(index)
        return dict


def compute_mse_per_parameter(model, dataset_path: str, nodes: dict, batch_size: int = 16,
                              num_workers: int = 4, normalization_fields: str = 'min_max',
                              normalization_parameters: str = 'min_max'):
    device = next(model.parameters()).device
    mx_f, mn_f, mx_p, mn_p = load_normalization_statistics(dataset_path)
    dict_of_normalizations = {
        'maxima_or_mean_field': mx_f, 'minima_or_std_field': mn_f,
        'maxima_or_mean_parameter': mx_p, 'minima_or_std_parameter': mn_p,
    }
    dataset = PDEDataset(dataset_path, dict_of_normalizations,
                         normalization_fields=normalization_fields,
                         normalization_parameters=normalization_parameters)
    field_names = list(dataset.fields.keys())

    def collate(batch):
        params = tc.stack([b[0] for b in batch], dim=0)
        fields = tc.stack([tc.cat([b[1][fn] for fn in field_names], dim=0) if b[1][fn].dim() > 0 else b[1][fn]
                           for b in batch], dim=0) if False else None
        # fields: [B, T, n_fields, ...spatial] built per-field then stacked along field dim
        fields = tc.stack([
            tc.stack([b[1][fn] for fn in field_names], dim=1) for b in batch
        ], dim=0)
        times = tc.stack([b[2] for b in batch], dim=0)
        return params, fields, times

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=collate)

    model.eval()
    with h5py.File(dataset_path, 'r') as f:
        if isinstance(f['parameters'], h5py.Dataset): #to avoid round -off errors
            raw_params = f['parameters'][()]
        else:
            n = len(f['parameters'])
            raw_params = np.stack([f['parameters'][str(i)][()] for i in range(n)], axis=0)

    mx_vec = tc.tensor([float(mx_f[fn]) for fn in field_names], device=device, dtype=tc.float32)
    mn_vec = tc.tensor([float(mn_f[fn]) for fn in field_names], device=device, dtype=tc.float32)

    current_iter_mse = {key: {fn: 0.0 for fn in field_names} for key in nodes}

    idx = 0
    with tc.no_grad():
        for params, fields, times in loader:
            params = params.to(device)
            fields = fields.to(device)
            times = times.to(device)
            B, T_plus_1 = fields.shape[0], fields.shape[1]
            initial_condition = fields[:, 0]
            target = fields[:, 1:]
            dts = (times[:, 1:] - times[:, :-1]).unsqueeze(-1)
            params_expanded = params.unsqueeze(1).expand(-1, T_plus_1 - 1, -1)

            pred = model.forward(initial_condition, dts, params_expanded)["fields_prediction"]
            broadcast_shape = [1] * pred.dim()
            broadcast_shape[2] = -1
            mx_b = mx_vec.view(broadcast_shape)
            mn_b = mn_vec.view(broadcast_shape)
            pred_denorm = inverse_normalize_vector(pred, mx_b, mn_b, normalization_fields)
            target_denorm = inverse_normalize_vector(target, mx_b, mn_b, normalization_fields)
            diff_squared = (pred_denorm - target_denorm) ** 2
            reduce_axes = tuple(i for i in range(diff_squared.dim()) if i not in (0, 2))
            per_sample_per_field_mse = diff_squared.mean(dim=reduce_axes).cpu().numpy()

            for j in range(B):
                key = node_key(raw_params[idx + j])
                if key in nodes:
                    for fi, fn in enumerate(field_names):
                        current_iter_mse[key][fn] += float(per_sample_per_field_mse[j, fi])
                else:
                    raise TypeError(f'Mismatch between parameters in {dataset_path} and in Parameters_graph. {key} does not exist in nodes.')
            idx += B

    for key in nodes:
        if 'MSE' not in nodes[key]:
            nodes[key]['MSE'] = {fn: [] for fn in field_names}
        for fn in field_names:
            nodes[key]['MSE'][fn].append(current_iter_mse[key][fn] / nodes[key]['count'])
    return nodes

def compute_jacobians_per_parameter(model, dataset_path: str, batch_size: int = 16,
                                      num_workers: int = 4, normalization_fields: str = 'min_max',
                                      normalization_parameters: str = 'min_max'):
    #Run forward-mode AD on every sample in dataset_path to obtain the surrogate model's
    #d field / d parameter at each (sample, parameter, time, *spatial) cell.
    #Returns (raw_params: (N, P), jacobians: {field_name: (N, P, T, *spatial)}).
    #Jacobians are kept in normalized space — chain-rule rescaling is the caller's job
    #if it needs to compare against the dataset's physical-unit jacobians.
    device = next(model.parameters()).device
    mx_f, mn_f, mx_p, mn_p = load_normalization_statistics(dataset_path)
    dict_of_normalizations = {
        'maxima_or_mean_field': mx_f, 'minima_or_std_field': mn_f,
        'maxima_or_mean_parameter': mx_p, 'minima_or_std_parameter': mn_p,
    }
    dataset = PDEDataset(dataset_path, dict_of_normalizations,
                         normalization_fields=normalization_fields,
                         normalization_parameters=normalization_parameters)
    field_names = list(dataset.fields.keys())

    def collate(batch):
        params = tc.stack([b[0] for b in batch], dim=0)
        fields = tc.stack([
            tc.stack([b[1][fn] for fn in field_names], dim=1) for b in batch
        ], dim=0)
        times = tc.stack([b[2] for b in batch], dim=0)
        return params, fields, times

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=collate)

    model.eval()
    with h5py.File(dataset_path, 'r') as f:
        if isinstance(f['parameters'], h5py.Dataset):
            raw_params = f['parameters'][()]
        else:
            n = len(f['parameters'])
            raw_params = np.stack([f['parameters'][str(i)][()] for i in range(n)], axis=0)

    per_field_jacs = {fn: [] for fn in field_names}
    for params, fields, times in loader:
        params = params.to(device)
        fields = fields.to(device)
        times = times.to(device)
        T_plus_1 = fields.shape[1]
        initial_condition = fields[:, 0]
        dts = (times[:, 1:] - times[:, :-1]).unsqueeze(-1)
        params_expanded = params.unsqueeze(1).expand(-1, T_plus_1 - 1, -1)

        out = model.forward(initial_condition, dts, params_expanded,
                            compute_parameter_jacobians=True)
        #out["jacobians"] has shape [B, P, T, C, *spatial]; split along channel axis per field.
        jacs = out["jacobians"].detach().cpu().numpy()
        for fi, fn in enumerate(field_names):
            per_field_jacs[fn].append(jacs[:, :, :, fi])

    jacobians = {fn: np.concatenate(per_field_jacs[fn], axis=0) for fn in field_names}
    return raw_params, jacobians

def compute_diversity_of_neighbours(radius_neighbour:float, parameters_graph: Parameters_Graph, dict_of_nodes:dict, path_to_dataset:str):
    #compute neighbours
    neighbours = parameters_graph.compute_neighbours('radius', dict_of_nodes, dict_of_nodes, radius=radius_neighbour)
    #for each node, compute diversity with neighbours
    for node in neighbours:
        if node not in dict_of_nodes:
            raise TypeError('Node not found in parameters_graph.')
        which_neighbours = neighbours[node]
        indeces_node = dict_of_nodes[node]['index']
        indeces_neighbours = [dict_of_nodes[neighbour]['index'] for neighbour in which_neighbours]
        diversity = dot_diversity(indeces_node,indeces_neighbours, path_to_dataset)
        if 'diversity' not in dict_of_nodes[node]:
            dict_of_nodes[node]['diversity'] = {field: [] for field in diversity}
        for field, value in diversity.items():
            if field not in dict_of_nodes[node]['diversity']:
                dict_of_nodes[node]['diversity'][field] = []
            dict_of_nodes[node]['diversity'][field].append(value)

def dot_diversity(indeces_node:list, indeces_neighbours:list, path_to_dataset:str):
    diversity = {}
    has_neighbours = len(indeces_neighbours) > 0
    if has_neighbours:
        indeces_neighbours = np.concatenate(indeces_neighbours)
    with h5py.File(path_to_dataset, 'r') as f:
        fields = f['fields']
        for field in fields:
            if not has_neighbours:
                diversity[field] = 1.0 # isolated nodes get diversity = 1.0, so they'll be prioritized for sampling.
                continue

            idx_sorted = np.sort(np.unique(indeces_node))
            node_fields = f['fields'][field][idx_sorted, :, :]

            idx_sorted = np.sort(np.unique(indeces_neighbours))
            neighbours_fields = f['fields'][field][idx_sorted, :, :]

            A_n = node_fields / np.linalg.norm(node_fields, axis=-1, keepdims=True)
            B_n = neighbours_fields / np.linalg.norm(neighbours_fields, axis=-1, keepdims=True)
            pairwise = np.einsum('ijk,lmk->ijlm', A_n, B_n)
            diversity[field] = 1 - np.sqrt((pairwise ** 2).mean())

    return diversity

def update_jacobian_scores(nodes:dict, path_true_jacobians:str, jacobians_from_surrogate_model: dict):
    #this function serves two purposes: 
    #1)gradient guided manifold discovery.
    #2)gradient mismatch model improvement.
    
    #1) cycle through the nodes and per node look for n (nearest(?)) neighbours; look at the jacobians at the cluster and compute similarity between jacobians
    # based on similarity decide to sample. where to sample? In the neighboroud (?).
    
    for node in nodes:
        return 0
    return 0