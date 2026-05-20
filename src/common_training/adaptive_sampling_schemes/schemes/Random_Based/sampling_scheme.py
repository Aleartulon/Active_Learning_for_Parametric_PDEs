import os
import re
import numpy as np
from src.common_training.adaptive_sampling_schemes.common_functions import AdaptiveSamplingScheme, Parameters_Graph
from src.common_training.common_functions import check_no__doubles_training_validation
from src.dataset_generation.support_functions import random_grid


class Random_Based(AdaptiveSamplingScheme):
    
    def __init__(self, config_sampling:dict, config_general_sampling:dict, config_training:dict, config_dataset:dict, config_dataset_general:dict, parameters_graph:Parameters_Graph):
        super().__init__(config_sampling, config_general_sampling, config_training, config_dataset, config_dataset_general, parameters_graph)
        self.new_points_per_sampling_iteration = config_sampling['new_points_per_sampling_iteration']
        self.ratio_validation_points = config_sampling['ratio_validation_points']
        self.sampling_info = config_dataset_general['sampling_info']
        self.which_field_to_plot = config_sampling.get('which_field_to_plot', 'solution')
        
        if self.new_points_per_sampling_iteration['compare_to_existing_method'] == False and self.new_points_per_sampling_iteration['is_the_method_jacobian_based']:
            raise TypeError("compare_to_existing_method is false and is_the_method_jacobian_based cannot be true.")
        
        if self.new_points_per_sampling_iteration['compare_to_existing_method']:
            self.path_parameters_existing_method = self.new_points_per_sampling_iteration['path_parameters_existing_method']
            self.calls_to_the_solver_per_iteration = self.get_calls_to_the_solver_per_iteration()
        else:
            self.calls_to_the_solver_per_iteration = self.new_points_per_sampling_iteration['calls_to_the_solver_per_iteration']

        print("Calls to solver per iteration: ", self.calls_to_the_solver_per_iteration)
    
    def sample(self, model_trained, initial_training_dataset:str, initial_validation_dataset:str, training_count: int):
        if training_count+1 == len(self.calls_to_the_solver_per_iteration):
            return 0
        points_to_be_sampled = self.calls_to_the_solver_per_iteration[training_count+1] - self.calls_to_the_solver_per_iteration[training_count]
        training_sampling_number_per_iteration = int(points_to_be_sampled * (1-self.ratio_validation_points))
        validation_sampling_number_per_iteration = points_to_be_sampled - training_sampling_number_per_iteration
        
        self.sampling_info['training']['random']['number_of_samples'] = training_sampling_number_per_iteration
        self.sampling_info['validation']['random']['number_of_samples'] = validation_sampling_number_per_iteration
        
        # sample new points for the PDE solver
        new_training_samples = random_grid(self.sampling_info['training'])
        new_validation_samples = random_grid(self.sampling_info['validation'])

        #snapshot file sizes before the solver appends so we can slice exactly the new rows.
        start_idx_train = self._snapshot_param_count(initial_training_dataset)
        start_idx_val = self._snapshot_param_count(initial_validation_dataset)

        #populate per-node MSE on the just-trained model so the heatmap below has data to draw.
        self.update_errors_in_parameters_graph(model_trained, self.parameters_graph.training_nodes, initial_training_dataset)
        self.update_errors_in_parameters_graph(model_trained, self.parameters_graph.validation_nodes, initial_validation_dataset)

        #plot the train/val split and per-node MSE that were actually trained on this cycle
        #(i.e. the pre-solver state), mirroring the placement of diagnostics in Jacobian_Based.
        def _emit(dims):
            dims = list(dims)
            self.plot_heat_map_on_plane(self.parameters_graph.training_nodes, dims, ['MSE', self.which_field_to_plot], 'training', training_count, self.parameters_graph.param_scale, self.parameters_graph.param_min)
            self.plot_heat_map_on_plane(self.parameters_graph.validation_nodes, dims, ['MSE', self.which_field_to_plot], 'validation', training_count, self.parameters_graph.param_scale, self.parameters_graph.param_min)
            self.plot_train_val_distribution(self.parameters_graph.training_nodes, self.parameters_graph.validation_nodes, dims, training_count, self.parameters_graph.param_scale, self.parameters_graph.param_min)

        if not self.dim_pairs:
            # 1-D fallback: no pairs to plot, emit per-single-dim diagnostics instead.
            for single in self.dim_singles:
                _emit(single)
        for pair in self.dim_pairs:
            _emit(pair)
        for triple in self.dim_triples:
            _emit(triple)

        #call the PDE solver on the new points and update self.parameters_graph
        print("Run the solver on new training parameters")
        self.run_solver_on_new_parameters(new_training_samples, initial_training_dataset, 'training', training_count)
        self._register_new_trajectories(initial_training_dataset, start_idx_train, 'training')

        print("Run the solver on new validation parameters")
        self.run_solver_on_new_parameters(new_validation_samples, initial_validation_dataset, 'validation', training_count)
        self._register_new_trajectories(initial_validation_dataset, start_idx_val, 'validation')

        #check there are not the same parameters in training and validation files
        check_no__doubles_training_validation(initial_training_dataset, initial_validation_dataset)

        return training_count < (len(self.calls_to_the_solver_per_iteration)-1)
    

    def get_calls_to_the_solver_per_iteration(self):
        pattern = re.compile(r'^Parameters_Graph_(\d+)\.npy$')
        matches = []
        for name in os.listdir(self.path_parameters_existing_method):
            m = pattern.match(name)
            if m is not None:
                matches.append((int(m.group(1)), name))
        matches.sort(key=lambda x: x[0])

        calls_to_the_solver_per_iteration = []
        for i in matches:
            total = 0
            graph = np.load(os.path.join(self.path_parameters_existing_method, i[1]),
                            allow_pickle=True).item()
            for node in graph['training_nodes'].values():
                total += node['count']
            for node in graph['validation_nodes'].values():
                total += node['count']
            if self.new_points_per_sampling_iteration['is_the_method_jacobian_based']:
                total = total * (len(self.to_sample_dims) + 1) #if JAX computes jacobian per parameter, each computation is equivalent to solving the PDE in another parameter point
            calls_to_the_solver_per_iteration.append(total)
        return calls_to_the_solver_per_iteration