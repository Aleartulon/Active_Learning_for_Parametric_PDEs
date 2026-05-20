import os
import shutil
import numpy as np
import h5py
import torch as tc
from src.utils import load_config
from src.dataset_generation.main import main as build_initial_dataset
from torch.utils.data import Dataset
from src.dataset_generation.support_functions import load_normalization_statistics, normalize_vector
from src.common_training.adaptive_sampling_schemes.help_functions.jacobian_geometry import node_key

class PDEDataset(Dataset):

    def __init__(self,filepath, dict_of_normalizations,normalization_fields='min_max', normalization_parameters='min_max'):
        
        maxima_or_mean_parameter = dict_of_normalizations['maxima_or_mean_parameter']
        minima_or_std_parameter = dict_of_normalizations['minima_or_std_parameter']
        maxima_or_mean_field = dict_of_normalizations['maxima_or_mean_field']
        minima_or_std_field = dict_of_normalizations['minima_or_std_field']
        
        with h5py.File(filepath, 'r') as f:
            # Support both stacked-dataset format (new) and per-trajectory format (legacy)
            if isinstance(f['parameters'], h5py.Dataset):
                # --- new stacked format ---
                self.parameters = f['parameters'][()]
                self.fields = {}
                for field_name in f['fields']:
                    self.fields[field_name] = f['fields'][field_name][()]
                self.times = [f['times'][i] for i in range(len(f['times']))]
            else:
                # --- legacy per-trajectory format ---
                n = len(f['parameters'])
                self.parameters = np.stack([f['parameters'][str(i)][()] for i in range(n)], axis=0)
                self.fields = {}
                for field_name in f['fields']:
                    self.fields[field_name] = np.stack(
                        [f['fields'][field_name][str(i)][()] for i in range(n)], axis=0
                    )
                self.times = [f['times'][str(i)][()] for i in range(n)]

            print(f'--------------- Original sizes parameters in {filepath} ---------------')
            print(f"Parameters size: {np.shape(self.parameters)}")
            print(f'--------------- Original sizes fields in {filepath} ---------------')
            for key in self.fields:
                print(f"{key}, size: {np.shape(self.fields[key])}")

        self.parameters = normalize_vector(
            self.parameters, np.array(maxima_or_mean_parameter), np.array(minima_or_std_parameter), normalization_parameters
        ).astype(np.float32)

        for field_name in self.fields:
            self.fields[field_name] = normalize_vector(
                self.fields[field_name],
                maxima_or_mean_field[field_name],
                minima_or_std_field[field_name],
                normalization_fields,
            ).astype(np.float32)

    def __len__(self):
        return len(self.parameters)

    def __getitem__(self, idx):
        fields = {k: tc.from_numpy(v[idx]) for k, v in self.fields.items()}
        return tc.from_numpy(self.parameters[idx]), fields, tc.from_numpy(self.times[idx])

def backup_scripts(run_dir: str, model: str):
    scripts_dir = os.path.join(run_dir, 'scripts')
    os.makedirs(scripts_dir, exist_ok=True)
    project_root = os.path.abspath('.')
    configs_models_rel = os.path.join('configs', 'configs_models')
    for dirpath, dirnames, filenames in os.walk(project_root):
        # skip hidden dirs, __pycache__, and the run directory itself
        dirnames[:] = [d for d in dirnames if not d.startswith('.') and d != '__pycache__'
                       and os.path.abspath(os.path.join(dirpath, d)) != os.path.abspath(run_dir)]
        for filename in filenames:
            if filename.endswith(('.py', '.yaml')):
                src_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(src_path, project_root)
                # in configs_models, only copy the config of the current model
                if rel_path.startswith(configs_models_rel) and filename != f'config_{model}.yaml':
                    continue
                dst_path = os.path.join(scripts_dir, rel_path)
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                shutil.copy2(src_path, dst_path)

def validate_config(config_training:dict, config_dataset_general:dict):
    stage_keys = [
        'time_windows',
        'batch_sizes',
        'initial_lrs',
        'waiting_epochs_before_new_dataset_creation',
    ]
    lengths = {k: len(config_training[k]) for k in stage_keys}
    reset_lr = config_training.get('reset_lr', False)
    if isinstance(reset_lr, (list, tuple)):
        lengths['reset_lr'] = len(reset_lr)
    if len(set(lengths.values())) > 1:
        raise ValueError(
            f'Per-stage config lists must all have the same length, got: {lengths}'
        )
    
def build_dataset(config_training:dict, config_dataset_general:dict):

    if not config_training['dataset_creation']['create_initial_dataset']:
        path_to_training_data = config_training['dataset_creation']['path_to_training_dataset_to_be_used']
        path_to_validation_data = config_training['dataset_creation']['path_to_validation_dataset_to_be_used']
    else:
        config_dataset = load_config(f"configs/configs_datasets/config_{config_dataset_general['which_dataset']}.yaml")
        build_initial_dataset({**config_dataset_general, 'purpose_of_data': 'training'}, config_dataset, disable_benchmark=True)
        build_initial_dataset({**config_dataset_general, 'purpose_of_data': 'validation'}, config_dataset, disable_benchmark=True)
        path_to_training_data = f"{config_dataset_general['path_saving_dataset']}/{config_dataset_general['which_dataset']}/{config_dataset_general['saving_directory_specification']}/data_training_{config_dataset_general['which_dataset']}_dataset.h5"
        path_to_validation_data = f"{config_dataset_general['path_saving_dataset']}/{config_dataset_general['which_dataset']}/{config_dataset_general['saving_directory_specification']}/data_validation_{config_dataset_general['which_dataset']}_dataset.h5"
    return path_to_training_data, path_to_validation_data


def _resolve_checkpoint_dir(training, training_number:int):
    # All checkpoints — including iteration 0 — live under dir_adaptive_sampling/checkpoints
    # when an adaptive run is active, so that different sampling schemes cannot clobber each
    # other's baseline. Purely non-adaptive runs (no dir_adaptive_sampling set) fall back to
    # dir_no_adaptive_sampling/checkpoints.
    dir_adaptive_sampling = training.config_training.get('dir_adaptive_sampling')
    if dir_adaptive_sampling is not None:
        return os.path.join(dir_adaptive_sampling, 'checkpoints')
    return os.path.join(training.config_training['dir_no_adaptive_sampling'], 'checkpoints')


def save_checkpoint(training, training_number:int, extra_name:str=None,**extra):
    checkpoint_dir = _resolve_checkpoint_dir(training, training_number)
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        'model': training.model,
        'optimizer_state_dict': training.optimizer.state_dict(),
        'scheduler_state_dict': training.scheduler.state_dict(),
        'training_losses': training.training_losses,
        'validation_losses': training.validation_losses,
        'window_scheduler_state': {
            'previous_stage': training.window_scheduler.previous_stage,
        },
        'best_val_loss': training.model.best_val_loss,
        **extra,
    }

    if extra_name is not None:
        tc.save(checkpoint, os.path.join(checkpoint_dir,f'checkpoint_{extra_name}_{training_number}'))
        tc.save(training.model.state_dict(), os.path.join(checkpoint_dir,f'model_{extra_name}_{training_number}'))
    else:
        tc.save(checkpoint, os.path.join(checkpoint_dir,f'checkpoint_{training_number}'))
        tc.save(training.model.state_dict(), os.path.join(checkpoint_dir,f'model_{training_number}'))



def load_checkpoint(training, training_number:int, extra_name:str=None):
    checkpoint_dir = _resolve_checkpoint_dir(training, training_number)
    if extra_name is not None:
        checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_{extra_name}_{training_number}')
    else:
        checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_{training_number}')

    checkpoint = tc.load(checkpoint_path, weights_only=False)

    training.model = checkpoint['model']
    training.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    training.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    training.training_losses = checkpoint['training_losses']
    training.validation_losses = checkpoint['validation_losses']

    if 'window_scheduler_state' in checkpoint:
        training.window_scheduler.previous_stage = checkpoint['window_scheduler_state']['previous_stage']

    if 'best_val_loss' in checkpoint:
        training.model.best_val_loss = checkpoint['best_val_loss']

    epoch = checkpoint['epoch']
    verify_required_datasets_exist(training, epoch)

    return epoch


def verify_required_datasets_exist(training, epoch: int):
    # Only check the current stage's dataset (old stages are deleted on transition)
    window_size = training.window_scheduler.get_window_size(epoch)

    base_train_path = training.path_to_training_data
    base_val_path = training.path_to_validation_data

    missing_files = []
    for path in [base_train_path, base_val_path]:
        windowed_path = path.replace('.h5', f'_w{window_size}.h5')
        if not os.path.exists(windowed_path):
            missing_files.append(windowed_path)

    if missing_files:
        raise FileNotFoundError(
            f"Required dataset files missing for training restart. "
            f"Missing files:\n" + "\n".join(missing_files)
        )


def MSE_function(mse_loss, X:tc.Tensor, Y:tc.Tensor, loss_per_field: bool, mask=None):
    loss = mse_loss(X, Y)

    if mask is not None:
        # Expand mask to be broadcastable with loss shape
        while mask.dim() < loss.dim():
            mask = mask.unsqueeze(-1)
        mask = mask.expand_as(loss).float()
        n_valid = mask.sum().clamp(min=1)
        loss_mean = (loss * mask).sum() / n_valid
    else:
        loss_mean = loss.mean()

    if loss_per_field:
        if mask is not None:
            reduce_dims = tuple(i for i in range(loss.dim()) if i != 1)
            n_valid_pf = mask.sum(dim=reduce_dims).clamp(min=1)
            loss_pf = (loss * mask).sum(dim=reduce_dims) / n_valid_pf
        else:
            loss_pf = loss.mean((0,2))
        return loss_mean, loss_pf

    return loss_mean


def check_no__doubles_training_validation(dataset_1:str, dataset_2:str):

    with h5py.File(dataset_1, 'r') as f:
        p1 = f["parameters"][:]

    with h5py.File(dataset_2, 'r') as f:
        p2 = f["parameters"][:]

    # Row-level set membership via the canonical node_key encoding (float64
    # cast + 8-decimal rounding). `i in p2` on a 2-D ndarray would trigger
    # numpy's __contains__, which is `(p2 == i).any()` after broadcasting and
    # fires on per-element matches; node_key also normalizes the float32 vs
    # float64 bit-pattern mismatch that otherwise lets near-duplicates slip
    # past dict lookups.
    keys2 = {node_key(row) for row in p2}
    for i in p1:
        if node_key(i) in keys2:
            raise TypeError(f"Parameter {i} present in both datasets")
    print("No doubles present in training and validation datasets")
        