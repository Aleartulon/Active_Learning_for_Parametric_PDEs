import torch as tc
from torch import nn
from neuralop.models import FNO as NeuralOpFNO
from src.common_training.common_functions import MSE_function


class FNO(nn.Module):
    def __init__(self, config_training: dict, config_model: dict):
        super().__init__()

        self.config_training = config_training
        self.config_model = config_model
        self.device = config_training['device']
        self.clipping = config_model['clipping']
        self.best_val_loss = float('inf')
        self.all_on_gpu = config_training['all_on_gpu']
        self.n_layers = config_model['n_layers']

        in_channels = config_model['out_channels'] + config_training['number_of_parameters']
        self.operator = NeuralOpFNO(
            n_modes=tuple(config_model['n_modes']),
            hidden_channels=config_model['hidden_channels'],
            in_channels=in_channels,
            out_channels=config_model['out_channels'],
            positional_embedding=None,
            n_layers = self.n_layers
        )

        self.loss_coefficients = config_model['loss_coefficients']
        self.AR_strength = self.loss_coefficients['AR_strength']
        self.time_only_TF = config_training['waiting_epochs_before_new_dataset_creation'][0]

        self.training_loss_keys = ['TF', 'AR', 'total']
        self.validation_loss_keys = ['TF', 'AR', 'total']

        self.MSE = tc.nn.MSELoss(reduction='none')

    def set_mode(self, training_or_validation: str):
        if training_or_validation == 'training':
            self.operator.train()
        else:
            self.operator.eval()

    def _step(self, field: tc.tensor, parameters: tc.tensor):
        spatial = field.shape[2:]
        params_map = parameters.view(parameters.size(0), parameters.size(1), *([1] * len(spatial)))
        params_map = params_map.expand(-1, -1, *spatial)
        x = tc.cat([field, params_map], dim=1)
        return self.operator(x)

    def get_losses(self, parameters: tc.tensor, fields: dict, times: tc.tensor, masks: tc.tensor,
                   training_or_validation: str, epoch: int, maxima_or_mean_field: dict, minima_or_std_field: dict):
        values = list(fields.values())
        self.number_of_fields = len(values)
        fields_tensor = tc.stack(values, dim=1).transpose(1, 2)  # [N, T, C, *spatial]

        if not self.all_on_gpu:
            fields_tensor = fields_tensor.to(self.device)
            parameters = parameters.to(self.device)
            masks = masks.to(self.device)

        N, T = fields_tensor.size(0), fields_tensor.size(1)
        params_expanded = parameters.unsqueeze(1).expand(-1, T - 1, -1)
        target_mask = masks[:, 1:]

        # Teacher-forcing one-step loss
        inputs = fields_tensor[:, :-1].reshape(N * (T - 1), *fields_tensor.shape[2:])
        targets = fields_tensor[:, 1:].reshape(N * (T - 1), *fields_tensor.shape[2:])
        params_flat = params_expanded.reshape(N * (T - 1), -1)
        flat_mask = target_mask.reshape(N * (T - 1))
        prediction = self._step(inputs, params_flat)
        TF = MSE_function(self.MSE, prediction, targets, False, flat_mask)

        # Autoregressive rollout loss
        is_training = training_or_validation == 'training'
        do_AR = epoch >= self.time_only_TF
        ar_coeff = self.AR_strength if is_training else 1.0

        if do_AR:
            state = fields_tensor[:, 0]
            ar_preds = []
            for i in range(T - 1):
                state = self._step(state, params_expanded[:, i, :])
                ar_preds.append(state)
            ar_preds = tc.stack(ar_preds, dim=1)
            AR = MSE_function(self.MSE, ar_preds, fields_tensor[:, 1:], False, target_mask)
        else:
            AR = tc.tensor(0.0, device=self.device)

        losses = {'TF': TF, 'AR': AR}
        if is_training:
            losses['total'] = TF + ar_coeff * AR if do_AR else TF
            backward_loss_keys = {'TF', 'AR'} if do_AR else {'TF'}
        else:
            losses['total'] = TF + AR
            backward_loss_keys = {'TF', 'AR'} if do_AR else {'TF'}

        return losses, backward_loss_keys

    def on_epoch_start(self, epoch: int):
        if epoch >= self.time_only_TF:
            self.AR_strength += self.loss_coefficients['AR_strength']
            if self.AR_strength >= self.loss_coefficients['AR']:
                self.AR_strength = self.loss_coefficients['AR']
            print(f'AR_strength: {self.AR_strength}')

    def forward(self, initial_condition: tc.tensor, dts: tc.tensor, conditioning_parameters: tc.tensor,
                compute_parameter_jacobians: bool = False):
        N, T = dts.size(0), dts.size(1)

        if not compute_parameter_jacobians:
            fields_prediction = tc.zeros((N, T, *initial_condition.shape[1:]), device=self.device)
            state = initial_condition
            for i in range(T):
                state = self._step(state, conditioning_parameters[:, i, :])
                fields_prediction[:, i] = state
            return {"fields_prediction": fields_prediction}

        #Forward-mode AD: differentiate the rollout w.r.t. the per-trajectory parameter vector.
        #Callers always pass conditioning_parameters constant along the time axis.
        base_params = conditioning_parameters[:, 0, :].detach()

        def rollout(params_vec: tc.tensor) -> tc.tensor:
            cond = params_vec.unsqueeze(1).expand(-1, T, -1)
            state = initial_condition
            fields = []
            for i in range(T):
                state = self._step(state, cond[:, i, :])
                fields.append(state)
            return tc.stack(fields, dim=1)

        P = base_params.size(-1)
        fields_prediction = None
        jacobians = []
        with tc.enable_grad():
            for p in range(P):
                tangent = tc.zeros_like(base_params)
                tangent[:, p] = 1.0
                out, jvp_p = tc.autograd.functional.jvp(
                    rollout, (base_params,), (tangent,), create_graph=False, strict=False
                )
                if fields_prediction is None:
                    fields_prediction = out.detach()
                jacobians.append(jvp_p.detach())
        return {
            "fields_prediction": fields_prediction,
            "jacobians": tc.stack(jacobians, dim=1),
        }

    def check_if_best_val_loss(self, validation_epoch_losses: dict, backward_loss_keys: set):
        val_loss = sum(validation_epoch_losses[k] for k in backward_loss_keys if k in validation_epoch_losses)
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            return True
        return False
