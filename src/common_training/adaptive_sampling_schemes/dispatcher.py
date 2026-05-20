
from src.common_training.adaptive_sampling_schemes.schemes.Random_Based.sampling_scheme import Random_Based
from src.common_training.adaptive_sampling_schemes.common_functions import Parameters_Graph

def get_adaptive_sampling_scheme(which_adaptive_sampling_scheme:str, config_sampling:dict, config_general_sampling:dict, config_training:dict, config_dataset:dict, config_dataset_general:dict, parameters_graph:Parameters_Graph):

    if which_adaptive_sampling_scheme == 'Random_Based':
        return Random_Based(config_sampling, config_general_sampling, config_training, config_dataset, config_dataset_general, parameters_graph)
    else:
        raise ValueError(f'Unknown model: {which_adaptive_sampling_scheme}')
