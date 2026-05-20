import time
import torch as tc
from src.dataset_generation.support_functions import inverse_normalize_fields
from src.common_training.common_functions import MSE_function
#from torchdiffeq import odeint

def loss_sup_mixed(self, fields:list, parameters:tc.tensor, dts:tc.tensor, masks:tc.tensor, train: bool, loss_dict):

    if not self.all_on_gpu:
        fields = fields.to(self.device)
        parameters = parameters.to(self.device)
        dts = dts.to(self.device)
        masks = masks.to(self.device)

    original_size = fields.size()

    if not self.is_AE_frozen:
        latent_vectors, AE_mean_and_per_field, regularization_latent = auto_encoding_loss(self, fields, masks, train, loss_dict, original_size)
    else:
        # AE is frozen - only encode, skip reconstruction
        flat_mask = masks.reshape(original_size[0] * original_size[1])
        fields_flat = fields.reshape((original_size[0]*original_size[1], *original_size[2:]))
        valid_indices = flat_mask.nonzero(as_tuple=True)[0]
        valid_fields = fields_flat[valid_indices]

        with tc.no_grad():
            latent_vectors_valid, regularization_latent = self.encoder(valid_fields, self.is_AE_frozen)

        latent_dim = latent_vectors_valid.shape[-1]
        latent_vectors = tc.zeros(original_size[0] * original_size[1], latent_dim, device=fields.device)
        latent_vectors[valid_indices] = latent_vectors_valid

        if train:
            AE_mean_and_per_field = [tc.tensor(0.0, device=self.device),
                  tc.tensor(0.0, device=self.device)]
        else:
            AE_mean_and_per_field = [tc.tensor(0.0, device=self.device),
                  tc.zeros(self.number_of_fields, device=self.device),
                  tc.tensor(0.0, device=self.device),
                  tc.zeros(self.number_of_fields, device=self.device)]

        regularization_latent = tc.tensor(0.0, device=self.device)

    if self.is_coupled[0] == True or (self.is_coupled[0] == False and self.is_coupled[1] == 'NODE'):
        TF, AR_latent, Random_DT, AR_full = latent_dynamics_loss(self, fields, latent_vectors, parameters, masks, original_size, train, dts, loss_dict)
    elif (self.is_coupled[0] == False and self.is_coupled[1] == 'AE'):
        with tc.no_grad():
            TF, AR_latent, Random_DT, AR_full = latent_dynamics_loss(self, fields, latent_vectors, parameters, masks, original_size, train, dts, loss_dict)

    return AE_mean_and_per_field, TF, AR_latent, Random_DT, AR_full, regularization_latent


def auto_encoding_loss(self, fields:tc.tensor, masks:tc.tensor, train:bool, loss_dict:dict, original_size:tc.Size):
    # masks: [batch, time_steps] bool tensor (True = valid, False = padded)
    # Flatten mask to match flattened batch*time dimension
    flat_mask = masks.reshape(original_size[0] * original_size[1])  # [batch*time_steps]

    fields = fields.reshape((original_size[0]*original_size[1], *original_size[2:]))

    # Only encode/decode valid (non-padded) snapshots
    valid_indices = flat_mask.nonzero(as_tuple=True)[0]
    valid_fields = fields[valid_indices]

    latent_vectors_valid, regularization_latent = self.encoder(valid_fields, self.is_AE_frozen)
    reconstructed_fields_valid = self.decoder(latent_vectors_valid, self.is_AE_frozen)

    # Scatter valid results back into full tensors (padded positions stay zero)
    latent_dim = latent_vectors_valid.shape[-1]
    latent_vectors = tc.zeros(original_size[0] * original_size[1], latent_dim, device=fields.device)
    latent_vectors[valid_indices] = latent_vectors_valid

    reconstructed_fields = tc.zeros_like(fields)
    reconstructed_fields[valid_indices] = reconstructed_fields_valid

    AE, AE_per_field = MSE_function(self.MSE,fields, reconstructed_fields, True, flat_mask)
    if train:
        AE_mean_and_per_field = [AE * loss_dict['AE'], AE_per_field * loss_dict['AE_per_field']]
    else:
        denormalized_fields = inverse_normalize_fields(fields, self.maxima_or_mean_field ,self.minima_or_std_field, self.which_normalization_fields)
        denormalized_reconstructed_fields = inverse_normalize_fields(reconstructed_fields,self.maxima_or_mean_field ,self.minima_or_std_field, self.which_normalization_fields)
        AE_denormalized, AE_per_field_denormalized = MSE_function(self.MSE,denormalized_fields, denormalized_reconstructed_fields, True, flat_mask)
        AE_mean_and_per_field = [AE * loss_dict['AE'], AE_per_field * loss_dict['AE_per_field'], AE_denormalized * loss_dict['AE'], AE_per_field_denormalized * loss_dict['AE_per_field']]

    return latent_vectors, AE_mean_and_per_field, regularization_latent * loss_dict['regularization']


def latent_dynamics_loss(self, fields:tc.tensor, latent_vectors:tc.tensor, parameters:tc.tensor, masks:tc.tensor, original_size:tc.Size, train:bool, dts:tc.tensor, loss_dict:dict):
    number_batches = original_size[0]
    number_of_time_steps = original_size[1]
    latent_dim = latent_vectors.size()[-1]

    latent_vectors = latent_vectors.reshape(number_batches, number_of_time_steps, latent_dim)
    input_processor = latent_vectors[:, 0:-1, :].reshape(number_batches*(number_of_time_steps-1), latent_dim)
    dts= tc.reshape(dts, (number_batches*(number_of_time_steps-1), 1))
    parameters = parameters.reshape(number_batches*(number_of_time_steps-1), -1)

    # Dynamics mask: a step t->t+1 is valid only if both t and t+1 are valid
    dynamics_mask = masks[:, :-1] & masks[:, 1:]  # [B, T-1]

    if loss_dict['TF'] <= 0:
        TF = tc.tensor(0.0)
    else:
        latent_TF = processor(self, input_processor, dts, parameters, 'mine')
        latent_TF = latent_TF.reshape(number_batches, (number_of_time_steps-1), latent_dim)
        target_TF = latent_vectors[:, 1:, :]
        TF = MSE_function(self.MSE,latent_TF, target_TF, False, dynamics_mask) * loss_dict['TF']

    if loss_dict['Random_DT'] <= 0:
        Random_DT = tc.tensor(0.0)
    else:
        random_dt = tc.rand(number_batches*(number_of_time_steps-1), 1, device=self.device) * dts
        e2_middle_latent = processor(self, input_processor, random_dt, parameters, 'mine')
        e2_final = processor(self, e2_middle_latent, dts-random_dt, parameters, 'mine')
        e2_final = e2_final.reshape(number_batches, (number_of_time_steps-1), latent_dim)
        target_random = latent_vectors[:, 1:, :]
        Random_DT = MSE_function(self.MSE,e2_final, target_random, False, dynamics_mask) * loss_dict['Random_DT']

    if (loss_dict['AR_latent'] <= 0.0 and loss_dict['AR_full'] <= 0.0) or (not (self.is_coupled[0]) and (self.is_coupled[1] == 'AE')):
        AR_latent = tc.tensor(0.0)
        AR_full = (tc.tensor(0.0, device=self.device), tc.zeros(self.number_of_fields, device=self.device), None, None)
    else:
        AR_latent, AR_full = advance_from_ic(self, fields, latent_vectors, tc.reshape(dts, (number_batches, number_of_time_steps-1)).unsqueeze(-1), parameters.reshape(number_batches, (number_of_time_steps-1), parameters.size(-1)), masks, train, loss_dict)

    return TF, AR_latent, Random_DT, AR_full 


def advance_from_ic(self, fields:tc.tensor, true_latent:tc.tensor, dt:tc.tensor, conditioning_parameters:tc.tensor, masks:tc.tensor, train:bool, loss_dict:dict):
    which_technique = self.autoregressive_step['which_technique']
    number_of_time_steps = fields.size(1)
    initial_condition = fields[:, 0, ...]
    B = true_latent.size(0)
    T = number_of_time_steps - 1
    latent_dim = true_latent.size(-1)

    # Dynamics mask: step t->t+1 valid only if both t and t+1 are valid
    dynamics_mask = masks[:, :-1] & masks[:, 1:]  # [B, T]

    if which_technique == 'fully_autoregressive' or (not train):
        fields = fields[:,1:,...]

        with tc.no_grad():
            next_latent, _ = self.encoder(initial_condition, self.is_AE_frozen)

        reconstructed_latent = tc.zeros_like(true_latent)[:, 1:, :]
        for count in range(number_of_time_steps-1):
            next_latent = processor(self, next_latent, dt[:, count, :], conditioning_parameters[:, count, :], self.which_solver[0])
            reconstructed_latent[:, count, :] = next_latent

        target_AR = true_latent[:, 1:, :]
        AR_latent = MSE_function(self.MSE,reconstructed_latent, target_AR, False, dynamics_mask)

        if loss_dict['AR_full'] != 0:
            AR_full_mean, AR_full_per_field, AR_full_denorm, AR_full_denorm_per_field = compute_full_reconstruction(self, reconstructed_latent, B, T, latent_dim, fields, dynamics_mask, train)
            return AR_latent * loss_dict['AR_latent'], (AR_full_mean, AR_full_per_field, AR_full_denorm, AR_full_denorm_per_field)
        elif loss_dict['AR_full'] == 0:
            return AR_latent * loss_dict['AR_latent'], (tc.tensor(0.0), tc.zeros(self.number_of_fields, device=self.device), None, None)
        else:
            raise TypeError("Something wrong")


def compute_full_reconstruction(self, reconstructed_latent:tc.tensor, B:int, T:int, latent_dim:int, fields:tc.tensor, dynamics_mask:tc.tensor, train:bool):
    reconstructed_latent = reconstructed_latent.reshape(B * T, latent_dim)
    output_decoder = self.decoder(reconstructed_latent, self.is_AE_frozen)

    output_decoder = output_decoder.reshape((B, T) + output_decoder.size()[1:])

    # Merge B and T dims so MSE_function sees (B*T, num_fields, spatial...)
    output_decoder = output_decoder.reshape((B * T,) + output_decoder.shape[2:])
    fields = fields.reshape((B * T,) + fields.shape[2:])

    flat_dynamics_mask = dynamics_mask.reshape(B * T)
    l_full_reconstruction, l_full_reconstruction_per_variable = MSE_function(self.MSE,output_decoder, fields, True, flat_dynamics_mask)

    if not train:
        denormalized_output = inverse_normalize_fields(output_decoder, self.maxima_or_mean_field, self.minima_or_std_field, self.which_normalization_fields)
        denormalized_fields = inverse_normalize_fields(fields, self.maxima_or_mean_field, self.minima_or_std_field, self.which_normalization_fields)
        l_full_denorm, l_full_denorm_per_variable = MSE_function(self.MSE, denormalized_output, denormalized_fields, True, flat_dynamics_mask)
        return l_full_reconstruction, l_full_reconstruction_per_variable, l_full_denorm, l_full_denorm_per_variable

    return l_full_reconstruction, l_full_reconstruction_per_variable, None, None


def processor(self, definitive_latent:tc.tensor, dt:tc.tensor, conditioning_parameters:tc.tensor, which_solver:str):
    def f_with_boundaries(t, x):
        out = self.f_latent(t, x, conditioning_parameters)
        return out

    if which_solver == 'mine':
        return my_solver(self, definitive_latent, conditioning_parameters, dt)

    # common to all odeint-based solvers
    if dt.squeeze().item() == 0.0:
        return definitive_latent
    T = from_dt_to_T(self, dt)

    if which_solver == 'dopri5':
        T = from_dt_to_T(self, dt)
        predicted_latent = odeint(
            lambda t, x: f_with_boundaries(t, x.float()).half(),
            definitive_latent.float(),
            T.float(),
            method='dopri5'
        )
        return predicted_latent[1:].squeeze(0).half()

    elif which_solver == 'rk4':
        predicted_latent = odeint(f_with_boundaries, definitive_latent, T, method='rk4')
    else:
        raise TypeError('Wrong solver name')

    return predicted_latent[1:].squeeze(0)

def my_solver(self, state_vector:tc.tensor, conditioning_parameters:tc.tensor, dt:tc.tensor):
    sub_dt = dt / self.substep_RK4
    predicted_latent = state_vector
    for i in range(self.substep_RK4):
        predicted_latent = my_RK4(self, predicted_latent, conditioning_parameters, sub_dt)

    return predicted_latent


def my_RK4(self, state_vector:tc.tensor, conditioning_parameters:tc.tensor, dt:tc.tensor):
    b = tc.zeros((self.k, state_vector.size(0), state_vector.size(1)), device=self.device)
    b[0, :, :] = self.f_latent(None, state_vector, conditioning_parameters)
    final_sum = b[0, :, :] * self.RK[str(self.k)][-1][1]

    for i in range(self.k-1):
        s = tc.zeros_like(state_vector, device=self.device)

        for j in range(i+1):
            s += b[j] * self.RK[str(self.k)][i+1][j+1]

        b_new = self.f_latent(None, state_vector + dt * s, conditioning_parameters).unsqueeze(0).to(self.device)
        b[i+1, :, :] = b_new

        final_sum += b_new.squeeze(0) * self.RK[str(self.k)][-1][i+2]
    predicted_latent = state_vector + final_sum * dt

    return predicted_latent

