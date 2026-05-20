import copy
import numpy as np
import torch as tc
from torch import nn
import os
from src.common_training.training_loop import Training
from src.common_training.adaptive_sampling_schemes.common_functions import Parameters_Graph
from src.common_training.adaptive_sampling_schemes.dispatcher import get_adaptive_sampling_scheme
from src.dataset_generation.support_functions import truncate_above_iteration


class Adaptive_Sampling():
    def __init__(self, model, config_sampling:dict, config_general_sampling:dict, config_training: dict, config_dataset:dict, config_dataset_general:dict, initial_training_dataset:str, initial_validation_dataset:str):
        
        if not config_training['dataset_creation']['adaptive']:
            raise TypeError('Something is wrong, adaptive sampling flag should be True.')
        
        #initialize config files and datasets
        self.config_sampling = config_sampling
        self.config_general_sampling = config_general_sampling
        self.config_training = config_training
        self.config_dataset_general = config_dataset_general
        
        self.initial_training_dataset = initial_training_dataset
        self.initial_validation_dataset = initial_validation_dataset
        
        #initialize general variables
        self.which_adaptive_sampling_scheme = config_general_sampling['which_adaptive_sampling_scheme']
        self.which_model = config_training['which_model']
        self.model_trained = model
        self.initial_training_dataset = initial_training_dataset
        self.initial_validation_dataset = initial_validation_dataset
        self.first_model_trained = config_general_sampling['first_model_trained']
        self.restart_training_from_scratch = config_general_sampling.get('restart_training_from_scratch', False)

        #Contradictory combo: restarting from random init while also loading a mid-iteration
        #checkpoint would reset the model and then immediately overwrite it. Fail fast so
        #the config typo surfaces before the run wastes solver budget.
        if self.restart_training_from_scratch and config_training.get('checkpoint', False):
            raise ValueError(
                "restart_training_from_scratch=True (config_general_sampling) is incompatible "
                "with checkpoint=True (config_training): the per-iteration reset would be "
                "clobbered by load_checkpoint. Set one of them to False."
            )

        #Computing GT jacobians is expensive and only meaningful for Jacobian_Based: if the flag
        #is on but the scheme is something else, the solver pays for jacobians no one will read.
        #The converse (scheme = Jacobian_Based, flag = False) is caught inside Jacobian_Based.__init__.
        use_jac_validation = (
            config_dataset_general.get('sampling_info', {})
            .get('validation', {})
            .get('use_jacobian_information', {})
            .get('use', False)
        )
        if use_jac_validation and self.which_adaptive_sampling_scheme != 'Jacobian_Based':
            raise ValueError(
                f"config_dataset_general['sampling_info']['validation']['use_jacobian_information']['use'] "
                f"= True but which_adaptive_sampling_scheme = '{self.which_adaptive_sampling_scheme}'. "
                "Ground-truth jacobians are only consumed by 'Jacobian_Based'; set the flag to False "
                "or switch the scheme."
            )

        #Snapshot the freshly constructed model's weights so adaptive iterations can reset
        #to "as it was the first time" when restart_training_from_scratch is True. Captured
        #here (before any checkpoint load or first training cycle) so it always reflects the
        #random init produced by get_model, not the trained baseline.
        if self.restart_training_from_scratch:
            self._initial_state_dict = copy.deepcopy(model.state_dict())
            self._initial_state_dict.pop('_metadata', None)
        else:
            self._initial_state_dict = None

        #optional: roll back partially-written iterations on resume.
        #Drops all trajectories with sampling_iteration > max_iteration_to_keep
        #and resumes numbering at max_iteration_to_keep + 1.
        max_iter_to_keep = config_general_sampling.get('max_iteration_to_keep', None)
        if max_iter_to_keep is not None and max_iter_to_keep >= 0:
            truncate_above_iteration(initial_training_dataset, initial_validation_dataset, max_iter_to_keep)
            self.training_count = max_iter_to_keep
        else:
            self.training_count = 0

        #initialize Graph for parameters and save it
        self.parameters_graph = Parameters_Graph(config_sampling, config_training, initial_training_dataset, initial_validation_dataset)
        self.save_parameters_graph()
        #get adaptive sampling scheme
        self.adaptive_sampling_scheme = get_adaptive_sampling_scheme(self.which_adaptive_sampling_scheme, config_sampling, config_general_sampling, config_training, config_dataset, config_dataset_general, self.parameters_graph)
        
        #load model or do first round of training if it has not been performed yet.
        #On resume (max_iteration_to_keep set), override the checkpoint filename so the model
        #matches the truncated dataset — keeps the two from drifting out of sync.
        # All checkpoints (iter 0 included) live under dir_adaptive_sampling/checkpoints so
        # that different sampling schemes don't overwrite each other's baseline.
        if self.first_model_trained:
            checkpoint_name = f'checkpoint_{max_iter_to_keep}' if max_iter_to_keep is not None else 'checkpoint_0'
            checkpoint_base = os.path.join(config_general_sampling['dir_adaptive_sampling'], 'checkpoints')
            checkpoint = tc.load(os.path.join(checkpoint_base, checkpoint_name), weights_only=False)
            state_dict = checkpoint['model'].state_dict()
            state_dict.pop('_metadata', None)
            self.model_trained.load_state_dict(state_dict, strict=False)
        else:
            self.model_trained = self.perform_training_cycle(self.training_count)
            
        return None
    
    def start(self):
        keep_adaptive_sampling_cycle = True
        while keep_adaptive_sampling_cycle:
            keep_adaptive_sampling_cycle = self.adaptive_sampling_scheme.sample(self.model_trained, self.initial_training_dataset, self.initial_validation_dataset, self.training_count)
            self.training_count += 1
            self.save_parameters_graph()
            if keep_adaptive_sampling_cycle:
                if self.restart_training_from_scratch:
                    #Reload the init snapshot so this iteration trains from random weights
                    #rather than fine-tuning from the previous iteration's checkpoint.
                    self.model_trained.load_state_dict(self._initial_state_dict)
                self.model_trained = self.perform_training_cycle(self.training_count)
            print(f"-------------------- Adaptive sampling iteration number {self.training_count} --------------------")
                
    def perform_training_cycle(self, training_count:int):
        training = Training(self.model_trained, self.config_training, self.config_dataset_general, self.initial_training_dataset, self.initial_validation_dataset)
        training.training_number = training_count
        model_trained = training.training_and_validation_cycle()
        return model_trained
    
    def save_parameters_graph(self):
        np.save(f"{self.config_general_sampling['dir_adaptive_sampling']}/Parameters_Graphs/Parameters_Graph_{self.training_count}", {
            "training_nodes": self.parameters_graph.training_nodes,
            "validation_nodes": self.parameters_graph.validation_nodes,
            "edges": self.parameters_graph.edges,
            "param_min": self.parameters_graph.param_min,
            "param_max": self.parameters_graph.param_max,
            "param_scale": self.parameters_graph.param_scale,
        })
        
    