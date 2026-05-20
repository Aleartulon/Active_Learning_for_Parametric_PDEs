from torch import nn
import torch as tc
from src.common_training.models.AE_NODE.architecture import Encoder, Decoder, F_Latent
from src.common_training.models.AE_NODE.training_functions import loss_sup_mixed
from src.common_training.models.AE_NODE.training_functions import processor

class AE_NODE(nn.Module):
    def __init__(self, config_training: dict, config_model: dict):
        super().__init__()

        #define NN structure
        self.encoder = Encoder(config_training, config_model)
        self.decoder = Decoder(config_training, config_model)
        self.f_latent = F_Latent(config_training, config_model)

        #define loss keys
        self.training_loss_keys = ['AE', 'AE_per_field', 'TF', 'AR_latent', 'AR_full', 'AR_full_per_field', 'Random_DT', 'regularization', 'total']
        self.validation_loss_keys = ['AE', 'AE_per_field', 'TF', 'AR_latent', 'AR_full', 'AR_full_per_field', 'Random_DT', 'regularization', 'total', 'AE_denormalized', 'AE_per_field_denormalized', 'AR_full_denormalized', 'AR_full_per_field_denormalized']
        self.loss_coefficients = config_model['loss_coefficients'] if config_model['is_coupled'][0] else config_model['loss_coefficients_not_coupled']

        #define global variables
        self.config_training = config_training
        self.config_model = config_model
        self.device = config_training['device']
        self.is_coupled = config_model['is_coupled']
        self.is_AE_frozen = True if not self.is_coupled[0] and self.is_coupled[1] == 'NODE' else False
        self.clipping = config_model['clipping']
        config_model['time_only_AE'] = config_training['waiting_epochs_before_new_dataset_creation'][0]
        config_model['time_only_TF'] = config_training['waiting_epochs_before_new_dataset_creation'][1]
        self.AR_latent_strength = config_model['loss_coefficients']['AR_latent_strength']
        self.AR_full_strength = config_model['loss_coefficients']['AR_full_per_field_strength']
        self.all_on_gpu = config_training['all_on_gpu']
        self.substep_RK4 = config_model['substep_RK4']
        self.k = config_model['k']
        self.RK = self._parse_rk_coefficients(config_model['RK'])
        self.autoregressive_step = config_model['autoregressive_step']
        self.which_solver = config_model['which_solver']
        self.latent_dimension = config_model['auto_encoding']['latent_dimension']
        self.best_val_loss = float('inf')
        self.which_normalization_fields = config_training['which_normalization_fields']
        self.which_normalization_parameters = config_training['which_normalization_parameters']
        self.freeze_AE_after_a_while = config_model['freeze_AE_after_a_while']

        # define loss
        self.MSE = tc.nn.MSELoss(reduction='none')

    def set_mode(self, training_or_validation: str):
        if training_or_validation == 'training':
            if not self.is_AE_frozen:
                self.encoder.train()
                self.f_latent.train()
                self.decoder.train()
            else:
                self.encoder.eval()
                self.f_latent.train()
                self.decoder.eval()
        else:
            self.encoder.eval()
            self.f_latent.eval()
            self.decoder.eval()

    def get_losses(self, parameters: tc.tensor, fields: dict, times: tc.tensor, masks: tc.tensor, training_or_validation: str, epoch: int, maxima_or_mean_field: dict, minima_or_std_field:dict):
        self.maxima_or_mean_field = maxima_or_mean_field
        self.minima_or_std_field = minima_or_std_field
        #extend parameters
        parameters = parameters.unsqueeze(1).expand(-1, times.size(1)-1, -1)

        #make fields from dict to tensor and times DTs
        fields, dts, masks = self.get_fields_into_tensors_and_times_dts(fields, times, masks)
        
        is_training = training_or_validation == 'training'
        loss_config, backward_loss_keys = self.define_loss_config(self.loss_coefficients, training_or_validation, epoch, self.config_model)
  
        AE_mean_and_per_field, TF, AR_latent, Random_DT, AR_full, regularization = loss_sup_mixed(self, fields, parameters, dts, masks, is_training, loss_config)
        
        losses = {
            'AE': AE_mean_and_per_field[0],
            'AE_per_field': AE_mean_and_per_field[1],
            'TF': TF,
            'AR_latent': AR_latent,
            'AR_full': AR_full[0],
            'AR_full_per_field': AR_full[1],
            'Random_DT': Random_DT,
            'regularization': regularization,
        }
        losses['total'] = sum(losses[k] for k in backward_loss_keys)

        if not is_training:
            losses['AE_denormalized'] = AE_mean_and_per_field[2]
            losses['AE_per_field_denormalized'] = AE_mean_and_per_field[3]
            if AR_full[2] is not None:
                losses['AR_full_denormalized'] = AR_full[2]
                losses['AR_full_per_field_denormalized'] = AR_full[3]
            else:
                losses['AR_full_denormalized'] = tc.tensor(0.0)
                losses['AR_full_per_field_denormalized'] = tc.zeros(self.number_of_fields, device=self.device)

        return losses, backward_loss_keys

    def define_loss_config(self, loss_coefficients:dict, training_or_validation:str, epoch: int, config_model:dict):
        if epoch < config_model['time_only_AE']:
            if training_or_validation == 'training':
                loss_config = {'AE': loss_coefficients['AE'], 'AE_per_field': loss_coefficients['AE_per_field'], 'TF': 0.0, 'AR_latent':0.0, 'AR_full': 0.0, 'AR_full_per_field': 0.0, 'Random_DT': 0.0, 'regularization': loss_coefficients['regularization']}
            elif training_or_validation == 'validation':
                loss_config = {'AE': 1.0, 'AE_per_field': 1.0, 'TF': 0.0, 'AR_latent':0.0, 'AR_full': 0.0, 'AR_full_per_field': 0.0, 'Random_DT': 0.0, 'regularization': loss_coefficients['regularization']}
            
            else:
                raise TypeError('Wrong name of phase of training')
            
            backward_loss_keys = {'AE', 'regularization'}

        elif epoch >= config_model['time_only_AE'] and epoch < (config_model['time_only_TF'] + config_model['time_only_AE']):

            if training_or_validation == 'training':
                loss_config = {'AE': loss_coefficients['AE'], 'AE_per_field': loss_coefficients['AE_per_field'], 'TF': 1.0, 'AR_latent':0.0, 'AR_full': 0.0, 'AR_full_per_field': 0.0, 'Random_DT': 1.0, 'regularization': loss_coefficients['regularization']}
            elif training_or_validation == 'validation':
                loss_config = {'AE': 1.0, 'AE_per_field': 1.0, 'TF': 1.0, 'AR_latent':1.0, 'AR_full': 1.0, 'AR_full_per_field': 1.0, 'Random_DT': 1.0, 'regularization': loss_coefficients['regularization']}
            else:
                raise TypeError('Wrong name of phase of training')
            backward_loss_keys = {'AE', 'TF', 'Random_DT', 'regularization'}

        else:
            if training_or_validation == 'training':
                loss_config = {'AE': loss_coefficients['AE'], 'AE_per_field': loss_coefficients['AE_per_field'], 'TF': 1.0, 'AR_latent':self.AR_latent_strength, 'AR_full': self.AR_full_strength, 'AR_full_per_field': self.AR_full_strength, 'Random_DT': 1.0, 'regularization': loss_coefficients['regularization']}
            elif training_or_validation == 'validation':
                loss_config = {'AE': 1.0, 'AE_per_field': 1.0, 'TF': 1.0, 'AR_latent':1.0, 'AR_full': 1.0, 'AR_full_per_field': 1.0, 'Random_DT': 1.0, 'regularization': loss_coefficients['regularization']}
            else:
                raise TypeError('Wrong name of phase of training')
            backward_loss_keys = {'AE', 'TF', 'AR_latent', 'AR_full' ,'Random_DT', 'regularization'}
        return loss_config, backward_loss_keys
    
    def on_epoch_start(self, epoch):
        if epoch >= self.config_model['time_only_AE'] + self.config_model['time_only_TF']:
            self.update_AR_strengths()
            print(f'AR_latent_strength: {self.AR_latent_strength}, AR_full_strength: {self.AR_full_strength}')

    def get_optimizable_parameters(self):
        if self.is_AE_frozen:
            return self.f_latent.parameters()
        return self.parameters()

    def on_epoch_end(self, epoch, validation_epoch_losses, window_size):
        if self.freeze_AE_after_a_while[0] and not self.is_AE_frozen:
            ae_threshold = self.freeze_AE_after_a_while[1]
            min_window_size = self.freeze_AE_after_a_while[2]
            ae_val_loss = validation_epoch_losses['AE']
            if isinstance(ae_val_loss, tc.Tensor):
                ae_val_loss = ae_val_loss.item()
            if ae_val_loss < ae_threshold and window_size >= min_window_size:
                self.is_AE_frozen = True
                self.loss_coefficients = self.config_model['loss_coefficients_not_coupled']
                for p in self.encoder.parameters():
                    p.requires_grad = False
                for p in self.decoder.parameters():
                    p.requires_grad = False
                self._request_optimizer_rebuild = True
                print(f'  AE frozen at epoch {epoch} (AE val loss={ae_val_loss:.6f} < {ae_threshold}, window={window_size} >= {min_window_size})')
                print("Removed AE parameters from optimization.")

    def update_AR_strengths(self):
        self.AR_latent_strength += self.config_model['loss_coefficients']['AR_latent_strength']
        self.AR_full_strength += self.config_model['loss_coefficients']['AR_full_per_field_strength']
        
        if self.AR_latent_strength >= self.config_model['loss_coefficients']['AR_latent']:
            self.AR_latent_strength = self.config_model['loss_coefficients']['AR_latent']
        if self.AR_full_strength >= self.config_model['loss_coefficients']['AR_full']:
            self.AR_full_strength = self.config_model['loss_coefficients']['AR_full']
            
    def check_if_best_val_loss(self, validation_epoch_losses: dict, backward_loss_keys: set):
        val_loss = sum(
            validation_epoch_losses[k] for k in backward_loss_keys
            if k in validation_epoch_losses
        )
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            return True
        return False

    @staticmethod
    def _parse_rk_coefficients(rk_dict):
        def to_float(val):
            if isinstance(val, str) and '/' in val:
                num, den = val.split('/')
                return float(num) / float(den)
            return float(val)

        return {
            k: [[to_float(c) for c in row] for row in v]
            for k, v in rk_dict.items()
        }

    def get_fields_into_tensors_and_times_dts(self, fields:dict, times:tc.tensor, masks:tc.tensor):

        #assume fields have the same spatial dependency
        dts = times[:,1:] - times[:,0:-1]
        values = list(fields.values())
        self.number_of_fields = len(values)
        fields = tc.stack(values, dim=1).transpose(1, 2)
        return fields, dts, masks
    
    def forward(self, initial_condition:tc.tensor, dts:tc.tensor, conditioning_parameters:tc.tensor , which_solver = 'mine', is_AE_frozen = False):
        
        # initial condition has dimensions [number_of_trajectories_to_be_predicted, number_of_fields, x1,x2,...]
        # dts has dimensions [number_of_trajectories_to_be_predicted, length_time_series, 1]
        # conditioning_parameters has dimensions [number_of_trajectories_to_be_predicted, length_time_series, number_of_parameters]
        
        number_of_trajectories_to_be_predicted = dts.size(0)
        length_time_series = dts.size(1)
        latent_prediction = tc.zeros((number_of_trajectories_to_be_predicted, length_time_series+1, self.latent_dimension), device=self.device)
        fields_prediction = tc.zeros((number_of_trajectories_to_be_predicted, length_time_series, *initial_condition.size()[1:]), device=self.device)
        latent_state, _ = self.encoder(initial_condition, is_AE_frozen)
        latent_prediction[:,0,:] = latent_state

        for i in range(length_time_series):
            latent_state = processor(self, latent_state, dts[:,i,:] , conditioning_parameters[:,i,:], which_solver)
            latent_prediction[:,i+1,:] = latent_state
            fields_prediction[:,i,:] = self.decoder(latent_state, is_AE_frozen)
            
        return {"latent_prediction": latent_prediction, "fields_prediction": fields_prediction}
    
    def AE_inference(self, fields:tc.tensor, is_AE_frozen = False):
        # fields has dimension [number_of_trajectories_to_be_predicted, length_time_series, number_of_fields, x1,x2,...]
        size = fields.size()
        fields = tc.reshape(fields, (size[0]*size[1], *size[2:]))
        latent_vectors, _ = self.encoder(fields, is_AE_frozen)
        field_reconstructions = self.decoder(latent_vectors, is_AE_frozen)
        field_reconstructions = tc.reshape(field_reconstructions, (size))
        
        return latent_vectors, field_reconstructions
        