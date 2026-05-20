import os
import re
import torch as tc
from src.utils import load_config
from src.common_training.models import get_model
from src.common_testing.specific_testing.AE_NODE_testing import ae_node_testing
from src.common_testing.test import Testing

def main(config_testing:dict = None):

    tc.set_default_dtype(tc.float32)

    if config_testing is None:
        # load testing config
        config_testing = load_config('configs/config_testing.yaml')

    model_name = config_testing['model']
    path_to_model = config_testing['path_to_model']
    which_checkpoint = config_testing['which_checkpoint']

    match = re.search(r'(\d+)$', which_checkpoint)
    if match is None:
        raise ValueError(
            f"which_checkpoint ('{which_checkpoint}') must end with an integer"
        )
    checkpoint_index = int(match.group(1))

    adaptive_scheme_dir = os.path.join(
        'adaptive_sampling_schemes',
        config_testing['path_adaptive_sampling_scheme'],
    )
    checkpoint_path = os.path.join(path_to_model, adaptive_scheme_dir, which_checkpoint)
    images_folder = os.path.join(adaptive_scheme_dir, f'images_{checkpoint_index}')
    print(checkpoint_path)
    device = config_testing['device']

    print('---------- config_testing ----------')
    for key, value in config_testing.items():
        print(f'  {key} : {value}')

    # load backed-up training configs from the checkpoint directory
    adaptive_scripts_dir = os.path.join(path_to_model, 'adaptive_sampling_schemes', config_testing['path_adaptive_sampling_scheme'], 'scripts')
    fallback_scripts_dir = os.path.join(path_to_model, 'scripts')
    if os.path.isdir(adaptive_scripts_dir):
        scripts_dir = adaptive_scripts_dir
    elif os.path.isdir(fallback_scripts_dir):
        scripts_dir = fallback_scripts_dir
    else:
        raise FileNotFoundError(f"Neither {adaptive_scripts_dir} nor {fallback_scripts_dir} exists")
    config_training = load_config(os.path.join(scripts_dir, 'configs', 'config_training.yaml'))
    config_model = load_config(os.path.join(scripts_dir, 'configs', 'configs_models', f'config_{model_name}.yaml'))
    config_dataset_general = load_config(os.path.join(scripts_dir, 'configs', 'configs_datasets', 'config_dataset_general.yaml'))
    
    config_testing['images_folder'] = images_folder

    which_dataset = config_dataset_general['which_dataset']
    config_dataset = load_config(os.path.join(scripts_dir, 'configs', 'configs_datasets', f'config_{which_dataset}.yaml'))

    # Mirror the training-side CUDA fallback so testing on a CPU-only box does not crash.
    if 'cuda' in device and not tc.cuda.is_available():
        print(f"WARNING: {device} requested but CUDA not available. Falling back to CPU.")
        device = 'cpu'
        config_testing['device'] = device

    # override the snapshotted training device so the model's internal self.device
    # matches the testing device; FNO uses self.device for tc.zeros allocation in forward
    config_training['device'] = device

    # initialize model and load checkpoint weights
    model = get_model(model_name, config_training, config_model)
    checkpoint = tc.load(checkpoint_path, weights_only=False)
    state_dict = checkpoint['model'].state_dict()
    state_dict.pop('_metadata', None)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'---------- model parameter count ----------')
    print(f'  total parameters     : {total_params:,}')
    print(f'  trainable parameters : {trainable_params:,}')

    test = Testing(model, config_testing)
    test.common_testing(batch_size=config_testing.get('batch_size', 16))

    # Model-specific testing
    if model_name == 'AE_NODE':
        images_dir = os.path.join(path_to_model, images_folder, 'specific_testing')
        ae_node_testing(test, images_dir)

if __name__ == '__main__':
    main()
