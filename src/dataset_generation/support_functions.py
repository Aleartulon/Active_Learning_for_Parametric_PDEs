import os
import yaml
import h5py
import numpy as np
import json
import torch as tc
            
def get_normalization_statistics_field(fields:dict, type_of_normalization:str):
    
    #get a dictionary as input
    if not isinstance(fields, dict):
        raise TypeError(f"fields must be a dict, got {type(fields).__name__}")

    maxima_or_mean = {}
    minima_or_std = {}
    for field in fields:
        if type_of_normalization == 'min_max':
            minimum = np.min(fields[field])
            maximum = np.max(fields[field])
            if minimum == maximum:
                minimum = 0.0
                maximum = 1.0
            minima_or_std[field] = minimum
            maxima_or_mean[field] = maximum

        elif type_of_normalization == 'mean_std':
            mean = np.mean(fields[field])
            std = np.std(field[field])
            minima_or_std[field] = std
            maxima_or_mean[field] = mean

        else:
            raise TypeError("Type of normalization not known. It can either be min_max or mean_std")

    return maxima_or_mean, minima_or_std

def get_normalization_statistics_parameters(parameters:list, type_of_normalization:str):
    if type_of_normalization == 'min_max':
        minimum = np.min(parameters, axis = (0))
        maximum = np.max(parameters, axis = (0))
        equal_mask = minimum == maximum
        minimum = np.where(equal_mask, 0.0, minimum)
        maximum = np.where(equal_mask, 1.0, maximum)
        minima_or_std = minimum
        maxima_or_mean = maximum

    elif type_of_normalization == 'mean_std':
        mean = np.mean(parameters, axis = (0))
        std = np.std(parameters, axis = (0))
        minima_or_std = std
        maxima_or_mean = mean

    else:
        raise TypeError("Type of normalization not known. It can either be min_max or mean_std")


    return maxima_or_mean, minima_or_std

def normalize_vector(x: np.array, maximum_or_mean: np.array, minimum_or_std: np.array, normalization: str):
    
    if normalization == 'min_max':
        
        x = ((x - minimum_or_std)/(maximum_or_mean - minimum_or_std))
            
    elif normalization == 'mean_std':
        
        x = ((x - maximum_or_mean)/minimum_or_std)
        
    elif normalization == 'none':
        return x

    else:
        raise ValueError(f"Missing value") 
        
    return x

def inverse_normalize_vector(x: np.array, maximum_or_mean: np.array, minimum_or_std: np.array, normalization: str):
    
    if normalization == 'min_max':
        
        x = (x*(maximum_or_mean - minimum_or_std)+minimum_or_std)
            
    elif normalization == 'mean_std':
        
        x = ((x * minimum_or_std)+maximum_or_mean)
        
    elif normalization == 'none':
        return x

    else:
        raise ValueError(f"Missing value") 
        
    return x

def inverse_normalize_fields(fields:tc.tensor, maximum_or_mean:dict, minima_or_std:dict, normalization:str):
    
    maximum_or_mean_vector = tc.tensor([maximum_or_mean[key] for key in maximum_or_mean], device=fields.device, dtype=fields.dtype)[None,:]
    minimum_or_std_vector = tc.tensor([minima_or_std[key] for key in minima_or_std], device=fields.device, dtype=fields.dtype)[None,:]
    
    if normalization == 'min_max':
        
        fields = fields * (maximum_or_mean_vector - minimum_or_std_vector) + minimum_or_std_vector
            
    elif normalization == 'mean_std':
        
        fields = fields * (minimum_or_std_vector) + minimum_or_std_vector
        
    elif normalization == 'none':
        return fields

    else:
        raise ValueError(f"Missing value") 
        
    return fields
    

def dict_to_hdf5(dictionary, h5file, path=''):
    """Recursively save dictionary to HDF5 file."""
    for key, value in dictionary.items():
        if isinstance(value, dict):
            # Create a group for nested dictionaries
            dict_to_hdf5(value, h5file, f"{path}/{key}")
        else:
            # Save the data
            h5file[f"{path}/{key}"] = value
            
def uniform_grid(info_sampling:dict):
    """
    bounds: list of (min, max) tuples, one per dimension
    n_points: int or list of ints (points per dimension)
    """
    bounds, n_points = info_sampling['uniform']['boundaries'], info_sampling['uniform']['number_of_samples']
    
    if isinstance(n_points, int):
        n_points = [n_points] * len(bounds)
    
    axes = [np.linspace(lo, hi, n) for (lo, hi), n in zip(bounds, n_points)]
    grids = np.meshgrid(*axes, indexing='ij')
    
    # Flatten to a list of points: shape (total_points, n_dims)
    points = np.column_stack([g.ravel() for g in grids])
    return points

def random_grid(info_sampling:dict):
    bounds, n_points = info_sampling['random']['boundaries'], info_sampling['random']['number_of_samples']
    points = np.random.rand(n_points,len(bounds))
    
    for i in range(len(bounds)):
        bound_i = bounds[i]
        bound_length = bound_i[1] - bound_i[0]
        minimum = bound_i[0]
        points[:,i] = points[:,i] * bound_length + minimum
        
    return points
    
    
def get_parameters_to_be_sampled(info_sampling:dict):
    
    if info_sampling['which_sampling'] == 'uniform':
        parameters_to_be_sampled = uniform_grid(info_sampling)
    elif info_sampling['which_sampling'] == 'random':
        parameters_to_be_sampled = random_grid(info_sampling)
    elif info_sampling['which_sampling'] == 'sparse':
        parameters_to_be_sampled = sparse_grid(info_sampling)
    else:
        raise TypeError('Unnoknw sampling method')
        
    return parameters_to_be_sampled
        
        
def load_normalization_statistics(path: str):
    path = path if os.path.isdir(path) else os.path.dirname(path)
    with open(f'{path}/maxima_or_mean_field.json', 'r') as f:
        maxima_or_mean_field = json.load(f)
    with open(f'{path}/minima_or_std_field.json', 'r') as f:
        minima_or_std_field = json.load(f)
    with open(f'{path}/maxima_or_mean_parameter.json', 'r') as f:
        maxima_or_mean_parameter = json.load(f)
    with open(f'{path}/minima_or_std_parameter.json', 'r') as f:
        minima_or_std_parameter = json.load(f)
    return maxima_or_mean_field, minima_or_std_field, maxima_or_mean_parameter, minima_or_std_parameter

def truncate_above_iteration(training_path: str, validation_path: str, max_iter: int):
    """Roll training and validation HDF5 datasets back to iteration max_iter.

    Promotion-aware: training rows carrying moved_from_validation_at_iteration
    > max_iter are restored to the validation file when their original
    sampling_iteration is <= max_iter; otherwise they are dropped along with
    regular solver-added rows beyond the cutoff. Uses a boolean mask rather
    than a sorted-cutoff because preserving original sampling_iteration on
    promoted rows breaks monotonicity in the training file.

    Normalization statistics are frozen at iteration 0 and deliberately left
    untouched — every checkpoint must train under the same scale.

    Returns (training_dropped, validation_dropped, restored_to_validation).
    """
    training_dropped = 0
    validation_dropped = 0
    restored = 0

    if os.path.exists(training_path):
        with h5py.File(training_path, 'r+') as ft:
            iter_dset = ft.get('sampling_iteration')
            if iter_dset is not None and iter_dset.shape[0] > 0:
                if 'restore_in_progress' in ft.attrs:
                    raise RuntimeError(
                        f"{training_path} has a 'restore_in_progress' marker from an "
                        f"interrupted truncate (training rows: "
                        f"{ft.attrs['restore_in_progress'].tolist()}). Inspect both "
                        f"files and delete the attr manually before re-running."
                    )

                iters_t = iter_dset[()]
                moved_dset = ft.get('moved_from_validation_at_iteration')
                moved_t = moved_dset[()] if moved_dset is not None else np.full_like(iters_t, -1)
                # The column is grown only by the validation→training move; solver-added training
                # rows leave it behind. Extend on-disk + in-memory to match iters_t with -1 (the
                # semantic "not moved from validation"), so the bitwise mask and the compact step
                # below can index by row position safely.
                if moved_dset is not None and moved_dset.shape[0] < iters_t.shape[0]:
                    old_len = int(moved_dset.shape[0])
                    moved_dset.resize(iters_t.shape[0], axis=0)
                    moved_dset[old_len:] = -1
                    moved_t = moved_dset[()]
                elif moved_t.shape[0] < iters_t.shape[0]:
                    pad = np.full(iters_t.shape[0] - moved_t.shape[0], -1, dtype=moved_t.dtype)
                    moved_t = np.concatenate([moved_t, pad])

                drop_solver = (iters_t > max_iter) & (moved_t == -1)
                drop_moved = moved_t > max_iter
                # Promoted rows whose original creation iter is still <= max_iter
                # belong back in validation; the rest get dropped outright.
                restore_mask = drop_moved & (iters_t <= max_iter)
                drop_mask = drop_solver | drop_moved

                if restore_mask.any():
                    if not os.path.exists(validation_path):
                        raise RuntimeError(
                            f"Cannot restore promoted rows: validation file "
                            f"{validation_path} does not exist."
                        )
                    restore_idx = np.where(restore_mask)[0]
                    ft.attrs['restore_in_progress'] = restore_idx.astype(np.int64)
                    ft.flush()

                    with h5py.File(validation_path, 'r+') as fv:
                        n_val_old = fv['parameters'].shape[0] if 'parameters' in fv else 0
                        n_restore = int(restore_idx.size)
                        idx_list = restore_idx.tolist()

                        def _append(src_dset, dst_dset):
                            dst_dset.resize(n_val_old + n_restore, axis=0)
                            dst_dset[n_val_old:] = src_dset[idx_list]

                        for name in ('parameters', 'times', 'sampling_iteration'):
                            if name in ft and name in fv:
                                _append(ft[name], fv[name])
                        if 'fields' in ft and 'fields' in fv:
                            for fname in ft['fields']:
                                if fname in fv['fields']:
                                    _append(ft['fields'][fname], fv['fields'][fname])
                        if 'jacobians' in ft and 'jacobians' in fv:
                            for jname in ft['jacobians']:
                                if jname in fv['jacobians']:
                                    _append(ft['jacobians'][jname], fv['jacobians'][jname])

                    restored = int(restore_mask.sum())

                if drop_mask.any():
                    keep_idx = np.where(~drop_mask)[0]
                    n_keep = int(keep_idx.size)
                    n_old = int(iters_t.size)
                    keep_list = keep_idx.tolist()

                    def _compact(dset):
                        if n_keep > 0:
                            dset[:n_keep] = dset[keep_list]
                        dset.resize(n_keep, axis=0)

                    for name in ('parameters', 'times', 'sampling_iteration',
                                 'moved_from_validation_at_iteration'):
                        if name in ft:
                            _compact(ft[name])
                    if 'fields' in ft:
                        for fname in ft['fields']:
                            _compact(ft['fields'][fname])
                    if 'jacobians' in ft:
                        for jname in ft['jacobians']:
                            _compact(ft['jacobians'][jname])

                    training_dropped = n_old - n_keep

                if 'restore_in_progress' in ft.attrs:
                    del ft.attrs['restore_in_progress']

        print(f"[truncate_above_iteration] Training: dropped {training_dropped} rows "
              f"(restored {restored} to validation) for max_iter={max_iter}")

    if os.path.exists(validation_path):
        with h5py.File(validation_path, 'r+') as fv:
            iter_dset = fv.get('sampling_iteration')
            if iter_dset is not None and iter_dset.shape[0] > 0:
                iters_v = iter_dset[()]
                drop_v = iters_v > max_iter
                if drop_v.any():
                    keep_idx = np.where(~drop_v)[0]
                    n_keep = int(keep_idx.size)
                    n_old = int(iters_v.size)
                    keep_list = keep_idx.tolist()

                    def _compact(dset):
                        if n_keep > 0:
                            dset[:n_keep] = dset[keep_list]
                        dset.resize(n_keep, axis=0)

                    for name in ('parameters', 'times', 'sampling_iteration'):
                        if name in fv:
                            _compact(fv[name])
                    if 'fields' in fv:
                        for fname in fv['fields']:
                            _compact(fv['fields'][fname])
                    if 'jacobians' in fv:
                        for jname in fv['jacobians']:
                            _compact(fv['jacobians'][jname])

                    validation_dropped = n_old - n_keep

        print(f"[truncate_above_iteration] Validation: dropped {validation_dropped} "
              f"rows for max_iter={max_iter}")

    return training_dropped, validation_dropped, restored


def save_normalization_statistics(path, maxima_or_mean_field, minima_or_std_field,
                                  maxima_or_mean_parameter, minima_or_std_parameter):
    with open(f'{path}/maxima_or_mean_field.json', 'w') as f:
        json.dump({k: float(np.float32(v)) for k, v in maxima_or_mean_field.items()}, f)
    with open(f'{path}/minima_or_std_field.json', 'w') as f:
        json.dump({k: float(np.float32(v)) for k, v in minima_or_std_field.items()}, f)
    with open(f'{path}/maxima_or_mean_parameter.json', 'w') as f:
        json.dump(np.float32(maxima_or_mean_parameter).tolist(), f)
    with open(f'{path}/minima_or_std_parameter.json', 'w') as f:
        json.dump(np.float32(minima_or_std_parameter).tolist(), f)

class IncrementalDatasetWriter:
    """Context manager that writes trajectories to HDF5 one at a time,
    keeping running normalization statistics without holding data in memory.

    Data is stored as stacked datasets (one per field, one for parameters,
    one for times) and grown with ``resize`` instead of creating thousands
    of small datasets.  This avoids HDF5 B-tree metadata bloat that causes
    both slowdown and increasing memory usage over long runs.
    """

    _CHUNK_GROW = 128  # grow datasets in blocks to reduce resize overhead

    def __init__(self, path_saving_dataset, dataset_name, purpose_of_data,
                 which_normalization_fields, which_normalization_parameters,
                 sampling_iteration: int = 0, overwrite: bool = False,
                 update_stats: bool = True, save_jacobians: bool = False):
        self.path_saving_dataset = path_saving_dataset
        self.purpose_of_data = purpose_of_data
        self.which_normalization_fields = which_normalization_fields
        self.which_normalization_parameters = which_normalization_parameters
        self.sampling_iteration = int(sampling_iteration)
        self.overwrite = bool(overwrite)
        # When False, the writer appends data but leaves normalization statistics
        # (HDF5 attrs + JSON) untouched. Used by adaptive sampling so every
        # checkpoint is trained under the iteration-0 normalization.
        self.update_stats = bool(update_stats)
        # When True, the writer expects every add_trajectory call to include
        # parameter-sensitivity arrays and persists them in a sibling
        # 'jacobians' group. When False, any jacobians passed are ignored.
        self.save_jacobians = bool(save_jacobians)
        self.filepath = f'{path_saving_dataset}/data_{purpose_of_data}_{dataset_name}_dataset.h5'
        self.count = 0
        self._field_stats = {}
        self._param_stats = None

    def __enter__(self):
        if os.path.exists(self.filepath):
            if self.overwrite:
                os.remove(self.filepath)
            elif not h5py.is_hdf5(self.filepath):
                raise OSError(
                    f"File '{self.filepath}' exists but is not a valid HDF5 file "
                    "(likely truncated by a previous crashed run). "
                    "Delete it manually or pass overwrite=True to recreate."
                )
        self._h5 = h5py.File(self.filepath, 'a')
        self._fields_group = self._h5.require_group('fields')
        self._field_datasets = {name: self._fields_group[name] for name in self._fields_group}
        self._jacs_group = self._h5.require_group('jacobians') if self.save_jacobians else None
        self._jac_datasets = (
            {name: self._jacs_group[name] for name in self._jacs_group}
            if self._jacs_group is not None else {}
        )
        self._params_dset = self._h5.get('parameters')
        self._times_dset = self._h5.get('times')
        self._iter_dset = self._h5.get('sampling_iteration')
        if self._params_dset is not None:
            self.count = self._params_dset.shape[0]
        if self.purpose_of_data == 'training' and self.update_stats:
            self._load_running_stats()
        return self

    def _ensure_datasets(self, fields: dict, parameters: np.ndarray, times,
                         jacobians: dict = None):
        """Lazily create resizable datasets on the first trajectory."""
        times = np.asarray(times)
        for field_name, data in fields.items():
            if field_name not in self._field_datasets:
                shape = (0, *data.shape)
                maxshape = (None, *data.shape)
                chunks = (min(self._CHUNK_GROW, 1), *data.shape)
                self._field_datasets[field_name] = self._fields_group.create_dataset(
                    field_name, shape=shape, maxshape=maxshape,
                    dtype=np.float32, chunks=chunks)
        if self.save_jacobians and jacobians is not None:
            for jac_name, data in jacobians.items():
                if jac_name not in self._jac_datasets:
                    shape = (0, *data.shape)
                    maxshape = (None, *data.shape)
                    chunks = (min(self._CHUNK_GROW, 1), *data.shape)
                    self._jac_datasets[jac_name] = self._jacs_group.create_dataset(
                        jac_name, shape=shape, maxshape=maxshape,
                        dtype=np.float32, chunks=chunks)
        if self._params_dset is None:
            params = np.atleast_1d(parameters)
            self._params_dset = self._h5.create_dataset(
                'parameters', shape=(0, *params.shape), maxshape=(None, *params.shape),
                dtype=np.float32, chunks=(min(self._CHUNK_GROW, 1), *params.shape))
        if self._times_dset is None:
            self._times_dset = self._h5.create_dataset(
                'times', shape=(0, *times.shape), maxshape=(None, *times.shape),
                dtype=np.float32, chunks=(min(self._CHUNK_GROW, 1), *times.shape))
        if self._iter_dset is None:
            self._iter_dset = self._h5.create_dataset(
                'sampling_iteration', shape=(0,), maxshape=(None,),
                dtype=np.int32, chunks=(self._CHUNK_GROW,))

    def add_trajectory(self, fields: dict, parameters: np.ndarray, times,
                       jacobians: dict = None):
        times = np.asarray(times)
        if self.save_jacobians and jacobians is None:
            raise ValueError("save_jacobians=True but no jacobians passed to add_trajectory.")
        self._ensure_datasets(fields, parameters, times, jacobians)

        track_stats = self.purpose_of_data == 'training' and self.update_stats

        n = self.count + 1
        for field_name, data in fields.items():
            dset = self._field_datasets[field_name]
            dset.resize(n, axis=0)
            dset[self.count] = np.float32(data)
            if track_stats:
                self._update_field_stats(field_name, data)

        if self.save_jacobians and jacobians is not None:
            for jac_name, data in jacobians.items():
                dset = self._jac_datasets[jac_name]
                dset.resize(n, axis=0)
                dset[self.count] = np.float32(data)

        self._params_dset.resize(n, axis=0)
        self._params_dset[self.count] = np.float32(parameters)
        self._times_dset.resize(n, axis=0)
        self._times_dset[self.count] = np.float32(times)
        self._iter_dset.resize(n, axis=0)
        self._iter_dset[self.count] = self.sampling_iteration

        if track_stats:
            self._update_param_stats(parameters)
        self.count += 1

    def _update_field_stats(self, field_name, data):
        if self.which_normalization_fields == 'min_max':
            cur_min, cur_max = np.min(data), np.max(data)
            if field_name in self._field_stats:
                prev_min, prev_max = self._field_stats[field_name]
                self._field_stats[field_name] = (min(prev_min, cur_min), max(prev_max, cur_max))
            else:
                self._field_stats[field_name] = (cur_min, cur_max)
        elif self.which_normalization_fields == 'mean_std':
            n = data.size
            mean = np.mean(data)
            m2 = np.var(data) * n
            if field_name in self._field_stats:
                n_a, mean_a, m2_a = self._field_stats[field_name]
                n_ab = n_a + n
                delta = mean - mean_a
                mean_ab = mean_a + delta * n / n_ab
                m2_ab = m2_a + m2 + delta ** 2 * n_a * n / n_ab
                self._field_stats[field_name] = (n_ab, mean_ab, m2_ab)
            else:
                self._field_stats[field_name] = (n, mean, m2)

    def _update_param_stats(self, parameters):
        parameters = np.atleast_1d(parameters)
        if self.which_normalization_parameters == 'min_max':
            if self._param_stats is None:
                self._param_stats = (parameters.copy(), parameters.copy())
            else:
                prev_min, prev_max = self._param_stats
                self._param_stats = (np.minimum(prev_min, parameters),
                                     np.maximum(prev_max, parameters))
        elif self.which_normalization_parameters == 'mean_std':
            if self._param_stats is None:
                self._param_stats = (1, parameters.astype(np.float64),
                                     np.zeros_like(parameters, dtype=np.float64))
            else:
                n_a, mean_a, m2_a = self._param_stats
                n_ab = n_a + 1
                delta = parameters - mean_a
                mean_ab = mean_a + delta / n_ab
                m2_ab = m2_a + delta * (parameters - mean_ab)
                self._param_stats = (n_ab, mean_ab, m2_ab)

    def _save_running_stats(self):
        """Persist running stats as h5 attrs so a later session can resume them."""
        self._fields_group.attrs['normalization'] = self.which_normalization_fields
        for field_name, stats in self._field_stats.items():
            dset = self._field_datasets[field_name]
            dset.attrs['stats'] = np.asarray(stats, dtype=np.float64)
        if self._param_stats is not None:
            self._params_dset.attrs['normalization'] = self.which_normalization_parameters
            if self.which_normalization_parameters == 'min_max':
                mn, mx = self._param_stats
                self._params_dset.attrs['stats_min'] = np.asarray(mn, dtype=np.float64)
                self._params_dset.attrs['stats_max'] = np.asarray(mx, dtype=np.float64)
            elif self.which_normalization_parameters == 'mean_std':
                n, mean, m2 = self._param_stats
                self._params_dset.attrs['stats_n'] = int(n)
                self._params_dset.attrs['stats_mean'] = np.asarray(mean, dtype=np.float64)
                self._params_dset.attrs['stats_m2'] = np.asarray(m2, dtype=np.float64)

    def _load_running_stats(self):
        """Reload previously-persisted running stats if the file already has them."""
        prev_field_norm = self._fields_group.attrs.get('normalization')
        if prev_field_norm is not None and prev_field_norm != self.which_normalization_fields:
            raise ValueError(
                f"Field normalization mismatch: file uses '{prev_field_norm}', "
                f"writer was given '{self.which_normalization_fields}'")
        for field_name, dset in self._field_datasets.items():
            if 'stats' in dset.attrs:
                stats = tuple(dset.attrs['stats'])
                self._field_stats[field_name] = stats

        if self._params_dset is None:
            return
        prev_param_norm = self._params_dset.attrs.get('normalization')
        if prev_param_norm is not None and prev_param_norm != self.which_normalization_parameters:
            raise ValueError(
                f"Parameter normalization mismatch: file uses '{prev_param_norm}', "
                f"writer was given '{self.which_normalization_parameters}'")
        if self.which_normalization_parameters == 'min_max':
            if 'stats_min' in self._params_dset.attrs:
                self._param_stats = (np.asarray(self._params_dset.attrs['stats_min']),
                                     np.asarray(self._params_dset.attrs['stats_max']))
        elif self.which_normalization_parameters == 'mean_std':
            if 'stats_n' in self._params_dset.attrs:
                self._param_stats = (int(self._params_dset.attrs['stats_n']),
                                     np.asarray(self._params_dset.attrs['stats_mean']),
                                     np.asarray(self._params_dset.attrs['stats_m2']))

    def __exit__(self, exc_type, exc_val, exc_tb):
        persist_stats = self.purpose_of_data == 'training' and self.update_stats
        if exc_type is None and persist_stats:
            self._save_running_stats()
        self._h5.close()
        if exc_type is not None:
            return False
        if persist_stats:
            maxima_or_mean_field, minima_or_std_field = self._finalize_field_stats()
            maxima_or_mean_param, minima_or_std_param = self._finalize_param_stats()
            save_normalization_statistics(self.path_saving_dataset,
                                          maxima_or_mean_field, minima_or_std_field,
                                          maxima_or_mean_param, minima_or_std_param)
        return False

    def _finalize_field_stats(self):
        maxima_or_mean, minima_or_std = {}, {}
        for field_name, stats in self._field_stats.items():
            if self.which_normalization_fields == 'min_max':
                mn, mx = stats
                if mn == mx:
                    mn, mx = 0.0, 1.0
                minima_or_std[field_name] = mn
                maxima_or_mean[field_name] = mx
            elif self.which_normalization_fields == 'mean_std':
                n, mean, m2 = stats
                std = np.sqrt(m2 / n)
                maxima_or_mean[field_name] = mean
                minima_or_std[field_name] = std
        return maxima_or_mean, minima_or_std

    def _finalize_param_stats(self):
        if self.which_normalization_parameters == 'min_max':
            minimum, maximum = self._param_stats
            equal_mask = minimum == maximum
            minimum = np.where(equal_mask, 0.0, minimum)
            maximum = np.where(equal_mask, 1.0, maximum)
            return maximum, minimum
        elif self.which_normalization_parameters == 'mean_std':
            n, mean, m2 = self._param_stats
            std = np.sqrt(m2 / n)
            return mean, std