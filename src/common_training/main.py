import os
import torch as tc
from src.utils import load_config
from src.common_training.common_functions import *
from src.common_training.models import get_model
from src.common_training.training_loop import Training
from src.common_training.adaptive_sampling import Adaptive_Sampling

def main():
    print(f"PID process: {os.getpid()}")

    tc.set_default_dtype(tc.float32)

    # load config files
    config_training = load_config('configs/config_training.yaml')
    config_dataset_general  = load_config('configs/configs_datasets/config_dataset_general.yaml')

    which_dataset = config_training['which_dataset']
    config_dataset = load_config(f'configs/configs_datasets/config_{which_dataset}.yaml')
    which_model = config_training['which_model']
    config_model = load_config(f'configs/configs_models/config_{which_model}.yaml')

    print('---------- config_training ----------')
    for key, value in config_training.items():
        print(f'  {key} : {value}')

    print('---------- config_dataset_general ----------')
    for key, value in config_dataset_general.items():
        print(f'  {key} : {value}')

    print(f'---------- config_dataset ({which_dataset}) ----------')
    for key, value in config_dataset.items():
        print(f'  {key} : {value}')
        
    print(f'---------- config_model ----------')
    for key, value in config_model.items():
        print(f'  {key} : {value}')
        
    if config_training['dataset_creation']['adaptive']:
        config_general_sampling = load_config(f'configs/config_general_sampling.yaml')
        for key, value in config_general_sampling.items():
            print(f'  {key} : {value}')
            
        which_sampling = config_general_sampling['which_adaptive_sampling_scheme']
        config_sampling = load_config(f'configs/configs_sampling_schemes/config_{which_sampling}.yaml')
        print(f'---------- config_sampling ----------')
        for key, value in config_sampling.items():
            print(f'  {key} : {value}')
        
    else:
        print('No adaptive sampling scheme needed')
        
    # validate config and check for mistakes
    validate_config(config_training, config_dataset_general)
    
    # initialize model and set device
    if 'cuda' in config_training['device'] and not tc.cuda.is_available():
        print(f"WARNING: {config_training['device']} requested but CUDA not available. Falling back to CPU.")
        config_training['device'] = 'cpu'
    model = get_model(which_model, config_training, config_model)
    model = model.to(config_training['device'])
    print(f"Device: {config_training['device']}")
    
    # build dataset if needed
    path_to_training_data, path_to_validation_data = build_dataset(config_training, config_dataset_general)
    
    # check no doubles present in training and validation set
    check_no__doubles_training_validation(path_to_training_data, path_to_validation_data)
    
    # start training
    
    dir_no_adaptive_sampling = os.path.join(config_training['physics_model'].strip('/'), which_dataset, which_model, config_training['description'].strip('/'))
    config_training['dir_no_adaptive_sampling'] = dir_no_adaptive_sampling
    
    perform_adaptive_sampling = config_training['dataset_creation']['adaptive']
    if not perform_adaptive_sampling:
        # create run directory and back up scripts
        os.makedirs(dir_no_adaptive_sampling, exist_ok=True)
        backup_scripts(dir_no_adaptive_sampling, which_model)
        print('----------------------- No adaptive sampling. Only one training cycle going to be performed -----------------------')
        model_trained = Training(model, config_training, config_dataset_general, path_to_training_data, path_to_validation_data)
        model_trained.training_and_validation_cycle()
        print('----------------------- Training done -----------------------')
    else:
        #make directory where to save models updated by adaptive sampling use and make up scripts
        dir_adaptive_sampling = os.path.join(config_training['dir_no_adaptive_sampling'], 'adaptive_sampling_schemes',config_general_sampling['which_adaptive_sampling_scheme'], config_general_sampling['description'])
        config_general_sampling['dir_adaptive_sampling'] = dir_adaptive_sampling
        # Expose the adaptive-sampling dir to the training loop so save_checkpoint /
        # load_checkpoint can route adaptive iterations (training_number >= 1) here
        # instead of the shared baseline dir.
        config_training['dir_adaptive_sampling'] = dir_adaptive_sampling
        os.makedirs(dir_adaptive_sampling, exist_ok=True)
        os.makedirs(dir_adaptive_sampling+'/Parameters_Graphs', exist_ok=True)
        backup_scripts(dir_adaptive_sampling, which_model)
        print('----------------------- Adaptive sampling is on. Starting cycle of trainings -----------------------')
        adaptive_sampling = Adaptive_Sampling(model, config_sampling, config_general_sampling, config_training, config_dataset, config_dataset_general, path_to_training_data, path_to_validation_data)
        adaptive_sampling.start()
        print('----------------------- Adaptive sampling is done. You can use your model for inference, good luck -----------------------')
            
            
        
if __name__ == '__main__':
    main()
