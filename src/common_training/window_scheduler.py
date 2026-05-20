import os
import glob
import numpy as np
import h5py
import torch as tc
from torch.utils.data import Dataset, DataLoader
from src.common_training.common_functions import PDEDataset


def make_training_and_validation_datasets(window_scheduler, base_training_dataset, base_validation_dataset,
                                          path_to_training_data, path_to_validation_data, config_training,
                                          window_size=None):
    if window_size is None:
        window_size = window_scheduler.get_window_size(0)

    train_windowed_path = path_to_training_data.replace('.h5', f'_w{window_size}.h5')
    val_windowed_path = path_to_validation_data.replace('.h5', f'_w{window_size}.h5')

    # Sweep stale windowed datasets (from previous stages or prior runs)
    for base_path, kept in [(path_to_training_data, train_windowed_path),
                            (path_to_validation_data, val_windowed_path)]:
        base_no_ext = base_path[:-3] if base_path.endswith('.h5') else base_path
        for old in glob.glob(base_no_ext + '_w*.h5'):
            if old != kept:
                os.remove(old)
                print(f"  Deleted stale windowed dataset: {old}")

    WindowedPDEDataset(base_training_dataset, window_size, train_windowed_path)
    WindowedPDEDataset(base_validation_dataset, window_size, val_windowed_path)

    all_on_gpu = config_training.get('all_on_gpu', False)
    device = config_training.get('device', 'cpu')
    num_workers = 0 if all_on_gpu else config_training['number_of_workers']

    training_dataset = WindowedHDF5Dataset(train_windowed_path, all_on_gpu=all_on_gpu, device=device)
    validation_dataset = WindowedHDF5Dataset(val_windowed_path, all_on_gpu=all_on_gpu, device=device)

    configured_batch_size = config_training['batch_size']
    min_batches = config_training.get('min_batches_per_epoch', 1)

    training_batch_size = min(configured_batch_size, max(1, len(training_dataset) // min_batches))
    validation_batch_size = min(configured_batch_size, max(1, len(validation_dataset) // min_batches))

    if training_batch_size != configured_batch_size:
        print(f"  Training batch_size capped: {configured_batch_size} → {training_batch_size} "
              f"(dataset size {len(training_dataset)}, min_batches_per_epoch={min_batches})")
    if validation_batch_size != configured_batch_size:
        print(f"  Validation batch_size capped: {configured_batch_size} → {validation_batch_size} "
              f"(dataset size {len(validation_dataset)}, min_batches_per_epoch={min_batches})")

    training_loader = DataLoader(
        training_dataset,
        batch_size=training_batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=validation_batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return training_loader, validation_loader


class WindowScheduler:
    """Manages window stage scheduling and transitions during training."""

    def __init__(self, waiting_epochs, time_windows, batch_sizes, initial_lrs, config_training):
        """
        Initialize the window scheduler.

        Args:
            waiting_epochs: List of epochs to wait before transitioning to next stage
            time_windows: List of window sizes for each stage
            batch_sizes: List of batch sizes for each stage
            initial_lrs: List of initial learning rates for each stage
            config_training: Training configuration dict
        """
        self.waiting_epochs = waiting_epochs
        self.time_windows = time_windows
        self.batch_sizes = batch_sizes
        self.initial_lrs = initial_lrs
        self.config_training = config_training
        self.previous_stage = -1

    def get_current_stage(self, epoch: int) -> int:
        """
        Determine which window stage (0, 1, 2, ...) we're in based on epoch.
        Window transitions happen after accumulating waiting_epochs.
        """
        total_epochs = 0
        for stage, waiting in enumerate(self.waiting_epochs):
            total_epochs += waiting
            if epoch < total_epochs:
                return stage
        return len(self.waiting_epochs) - 1

    def get_window_size(self, epoch: int) -> int:
        """Get the time window size for the current epoch."""
        stage = self.get_current_stage(epoch)
        return self.time_windows[stage]

    def handle_stage_transition(self, epoch: int, optimizer, scheduler, reset_lr, reset_optimizer_state: bool):
        """
        Handle all changes needed when transitioning to a new window stage.

        Args:
            epoch: Current epoch
            optimizer: PyTorch optimizer
            scheduler: PyTorch learning rate scheduler
            reset_lr: Whether to reset learning rate on transition. Either a bool
                (applies to every transition) or a list of bools indexed by the
                destination stage (e.g. [True, False, False, ...]).
            reset_optimizer_state: Whether to clear optimizer state on transition

        Returns:
            dict with transition info: {
                'transitioned': bool,
                'new_stage': int,
                'new_batch_size': int or None,
                'new_window_size': int or None,
                'new_lr': float or None
            }
        """
        current_stage = self.get_current_stage(epoch)

        if current_stage == self.previous_stage:
            return {
                'transitioned': False,
                'new_stage': current_stage,
                'new_batch_size': None,
                'new_window_size': None,
                'new_lr': None,
            }

        # Print transition header
        print(f"[Epoch {epoch}] Window stage transition: {self.previous_stage} → {current_stage}")

        transition_info = {
            'transitioned': True,
            'new_stage': current_stage,
            'new_batch_size': None,
            'new_window_size': None,
            'new_lr': None,
        }

        # Resolve per-stage reset flag (supports bool or list[bool])
        if isinstance(reset_lr, (list, tuple)):
            should_reset_lr = current_stage < len(reset_lr) and bool(reset_lr[current_stage])
        else:
            should_reset_lr = bool(reset_lr)

        # Reset learning rate if enabled
        if should_reset_lr and current_stage < len(self.initial_lrs):
            new_lr = self.initial_lrs[current_stage]
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr
                param_group['initial_lr'] = new_lr
            optimizer.defaults['lr'] = new_lr

            # Reset optimizer state (momentum, velocity) if enabled
            if reset_optimizer_state:
                optimizer.state.clear()

            print(f"  Learning rate reset: {new_lr}")
            if reset_optimizer_state:
                print(f"  Optimizer state cleared")

            transition_info['new_lr'] = new_lr

        # Update batch size if needed
        if current_stage < len(self.batch_sizes):
            new_batch_size = self.batch_sizes[current_stage]
            current_batch_size = self.config_training['batch_size']

            if new_batch_size != current_batch_size:
                self.config_training['batch_size'] = new_batch_size
                transition_info['new_batch_size'] = new_batch_size
                print(f"  Batch size updated: {current_batch_size} → {new_batch_size}")

        # Update window size if it changed (avoid first-time init)
        if self.previous_stage >= 0:  # Skip on first transition (-1 → 0)
            new_window_size = self.time_windows[current_stage]
            old_window_size = self.time_windows[self.previous_stage]
            if new_window_size != old_window_size:
                transition_info['new_window_size'] = new_window_size
                print(f"  Window size updated: {old_window_size} → {new_window_size}")

        self.previous_stage = current_stage
        return transition_info


def slice_single_trajectory_to_windows(parameter, fields, times, window_size):
    """
    Extract sliding windows from a single trajectory for autoregressive training.
    Trajectories shorter than window_size are padded by repeating the last time step.

    Args:
        parameter: [param_dim] parameter vector for this trajectory
        fields: [time_steps, ...] or dict with values [time_steps, ...] from one trajectory
        times: [time_steps] time values for this trajectory
        window_size: number of time steps per window

    Yields:
        Tuples of (parameter, windowed_field, windowed_times, mask) where mask is
        a boolean tensor of shape [window_size] (True = real, False = padded)
    """
    if isinstance(fields, dict):
        time_steps = next(iter(fields.values())).shape[0]
    else:
        time_steps = fields.shape[0]
    if window_size is None:
        # No windowing — return full trajectory, all valid
        mask = tc.ones(time_steps, dtype=tc.bool)
        yield parameter, fields, times, mask
        return

    # Yield non-overlapping windows of size window_size
    full_mask = tc.ones(window_size, dtype=tc.bool)
    for start_idx in range(0, time_steps, window_size):
        end_idx = start_idx + window_size
        if end_idx <= time_steps:
            # Full window — no padding needed
            if isinstance(fields, dict):
                windowed_fields = {k: v[start_idx:end_idx] for k, v in fields.items()}
            else:
                windowed_fields = fields[start_idx:end_idx]
            windowed_times = times[start_idx:end_idx]
            yield parameter, windowed_fields, windowed_times, full_mask
        else:
            # Last window needs padding
            pad_length = end_idx - time_steps
            mask = tc.cat([tc.ones(window_size - pad_length, dtype=tc.bool), tc.zeros(pad_length, dtype=tc.bool)])
            padded_times = tc.cat([times[start_idx:], times[-1:].expand(pad_length)])
            if isinstance(fields, dict):
                padded_fields = {}
                for k, v in fields.items():
                    pad_shape = (pad_length,) + v.shape[1:]
                    padded_fields[k] = tc.cat([v[start_idx:], v[-1:].expand(pad_shape)])
            else:
                pad_shape = (pad_length,) + fields.shape[1:]
                padded_fields = tc.cat([fields[start_idx:], fields[-1:].expand(pad_shape)])
            yield parameter, padded_fields, padded_times, mask


class WindowedPDEDataset(Dataset):
    """
    Creates windowed dataset from trajectories and saves to HDF5.
    """

    def __init__(self, base_dataset: PDEDataset, window_size, output_filepath: str):
        """
        Args:
            base_dataset: PDEDataset with full trajectories
            window_size: number of time steps per window (None = use full trajectory)
            output_filepath: path to save windowed dataset as HDF5
        """
        print(f"Preprocessing dataset with window_size={window_size}...")

        # Collect all windows, parameters, and masks
        all_parameters = []
        all_times = []
        all_masks = []
        all_windows = {field_name: [] for field_name in base_dataset[0][1].keys()}
        window_count = 0
        padded_count = 0

        for traj_idx in range(len(base_dataset)):
            parameter, fields, times = base_dataset[traj_idx]

            # Generate windows for this trajectory
            for param_window, fields_window, times_window, mask_window in slice_single_trajectory_to_windows(parameter, fields, times, window_size):
                all_parameters.append(param_window.numpy())
                all_times.append(times_window.numpy())
                all_masks.append(mask_window.numpy())
                for field_name, field_tensor in fields_window.items():
                    all_windows[field_name].append(field_tensor.numpy())
                if not mask_window.all():
                    padded_count += 1
                window_count += 1

        print(f"Created {window_count} windows from {len(base_dataset)} trajectories ({padded_count} padded)")
        print(f"Saving to {output_filepath}...")

        # Save to HDF5
        with h5py.File(output_filepath, 'w') as f:
            # Save parameters
            params_array = np.stack(all_parameters, axis=0)
            f.create_dataset('parameters', data=params_array)
            print(f'Parameters shape: {np.shape(params_array)}')

            # Save times
            times_array = np.stack(all_times, axis=0)
            f.create_dataset('times', data=times_array)
            print(f'Times shape: {np.shape(times_array)}')

            # Save masks
            masks_array = np.stack(all_masks, axis=0)
            f.create_dataset('masks', data=masks_array)
            print(f'Masks shape: {np.shape(masks_array)}')

            # Save fields
            fields_group = f.create_group('fields')
            for field_name, field_list in all_windows.items():
                field_array = np.stack(field_list, axis=0)
                fields_group.create_dataset(field_name, data=field_array)
                print(f'{field_name} shape: {np.shape(field_array)}')

        print(f"Saved windowed dataset to {output_filepath}")


class WindowedHDF5Dataset(Dataset):
    """
    Loads windowed dataset from HDF5 file created by WindowedPDEDataset.
    """

    def __init__(self, filepath: str, all_on_gpu: bool = False, device: str = 'cpu'):
        """
        Args:
            filepath: path to HDF5 file with windowed dataset
            all_on_gpu: if True, load all data to device at init time
            device: torch device string (used only when all_on_gpu=True)
        """
        self.filepath = filepath
        self.all_on_gpu = all_on_gpu

        with h5py.File(filepath, 'r') as f:
            self.num_windows = len(f['parameters'])
            self.field_names = list(f['fields'].keys())

            if all_on_gpu:
                self.parameters = tc.from_numpy(f['parameters'][()]).float().to(device)
                self.times = tc.from_numpy(f['times'][()]).float().to(device)
                self.masks = tc.from_numpy(f['masks'][()]).bool().to(device)
                self.fields = {k: tc.from_numpy(f['fields'][k][()]).float().to(device)
                               for k in self.field_names}

        print(f"Loaded windowed dataset from {filepath}: {self.num_windows} windows"
              f"{' (all on ' + device + ')' if all_on_gpu else ''}")

    def __len__(self):
        return self.num_windows

    def __getitem__(self, idx):
        if self.all_on_gpu:
            return self.parameters[idx], {k: self.fields[k][idx] for k in self.field_names}, self.times[idx], self.masks[idx]
        with h5py.File(self.filepath, 'r') as f:
            parameter = tc.from_numpy(f['parameters'][idx]).float()
            fields = {k: tc.from_numpy(f['fields'][k][idx]).float() for k in self.field_names}
            times = tc.from_numpy(f['times'][idx]).float()
            mask = tc.from_numpy(f['masks'][idx]).bool()
        return parameter, fields, times, mask
