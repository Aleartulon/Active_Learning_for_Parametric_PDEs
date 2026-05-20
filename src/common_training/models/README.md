# Requirements models

Each model in src.common_training.models can be trained by the functions in common_training which are agnostic of the type of model and of the loss functions needed by each model.

# How to set up a new model called {new_model} in src.common_training.models:
1) Build a directory src.common_training.models.{new_model} and the script src.common_training.models.{new_model}.model.py;

2) Build a class {new_model} which inherits from nn.Module in src.common_training.models.{new_model}.model.py which needs to have in the __init__ function (self, config_training: dict, config_model: dict).

3) Update the function src.common_training.models.__init__.py to have elif model == '{new_model}': return {new_model}(config_training, config_model);

4) add a config file in configs.config_models called config_{new_model}.yaml which is read by the class {new_model} in src.common_training.models.{new_model}.model.py.

# Requirements of the class {new_model} to function within the common training framework

1) the class {new_model} must have self.training_loss_keys and self.validation_loss_keys which are lists of strings with the names of the losses used by {new_model} to train; self.model.training_loss_keys and self.model.validation_loss_keys are called in src.common_training.training_loop.py in the init.

2) a get_losses(self, parameters: tc.tensor, fields: dict, times: tc.tensor, masks: tc.tensor, training_or_validation: str, epoch: int, maxima_or_mean_field: dict, minima_or_std_field:dict) function which is called in src.common_training.training_loop.py in the function cycle_over_data_loader; get_losses must return a tuple (losses, backward_loss_keys) where losses is a dictionary with the same keys as in self.training_loss_keys and self.validation_loss_keys, and backward_loss_keys is a set of loss key strings indicating which losses must be summed for the backward pass (e.g. {'AE', 'TF', 'regularization'}). backward_loss_keys can vary depending on epoch or training phase.

3) a forward(self, initial_condition:tc.tensor, dts:tc.tensor, conditioning_parameters:tc.tensor) function which must return a dict containing at least "fields_prediction". Models may include additional keys (e.g. AE_NODE also returns "latent_prediction"). Called in src.common_testing.test.py as result = self.model.forward(...); fields_pred = result["fields_prediction"];

4) a set_mode(self, training_or_validation: str) function which is called in src.common_training.training_loop.py before each training and validation cycle. It should switch the model sub-modules between .train() and .eval() as appropriate.

5) a function check_if_best_val_loss(self, validation_epoch_losses: dict, backward_loss_keys: set) which returns True if the model must be saved after one epoch (based on a criteria on the validation losses) or False otherwise. It is called in src.common_training.training_loop.py to call save_checkpoint or not. The backward_loss_keys are passed from the training loop (as returned by get_losses).

7) self.clipping which is a tuple or list of the form [bool, float] where clipping[0] indicates whether gradient clipping is enabled and clipping[1] is the max_norm value used by tc.nn.utils.clip_grad_norm_. It is used in src.common_training.training_loop.py during the backward pass.

8) self.best_val_loss which must be initialized to float('inf') in __init__. It is directly reset by the training loop (self.model.best_val_loss = float('inf')) when a window stage transition occurs.

6) get_losses should compute MSE-based losses via MSE_function from src.common_training.common_functions (with self.MSE = tc.nn.MSELoss(reduction='none')) rather than calling a reducing self.MSE directly, so masking and per-field reduction behave consistently across models.

# Optional hooks

- on_epoch_start(self, epoch: int): if defined, this method is called at the beginning of each epoch (checked via hasattr). It can be used for example to ramp up loss coefficients over training. See AE_NODE for an example.
