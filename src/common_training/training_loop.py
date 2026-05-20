import os
import time
import numpy as np
from contextlib import nullcontext
from torch import nn
from torch.utils.data import DataLoader
import torch as tc
from src.common_training.common_functions import PDEDataset, save_checkpoint, load_checkpoint
from src.common_training.window_scheduler import WindowScheduler, make_training_and_validation_datasets
from src.dataset_generation.support_functions import load_normalization_statistics

class Training():

    def __init__(self, model: nn.Module(), config_training: dict, config_dataset_general: dict, path_to_training_data: str, path_to_validation_data: str):

        # define general variables
        self.model = model
        self.checkpoint = config_training['checkpoint']
        self.config_training = config_training
        self.config_dataset_general = config_dataset_general
        self.path_to_training_data = path_to_training_data
        self.path_to_validation_data = path_to_validation_data

        # define training variables
        self.maximum_epochs = config_training['epochs']
        self.training_number = 0
        self.extra_name_checkpoint = None

        # window schedule configuration (must be before dataloaders)
        waiting_epochs = config_training.get('waiting_epochs_before_new_dataset_creation', [self.maximum_epochs])
        num_stages = len(waiting_epochs)

        time_windows = config_training.get('time_windows', [None] * num_stages)

        # Handle batch sizes: use batch_sizes list if provided, otherwise use single batch_size
        if 'batch_sizes' in config_training:
            batch_sizes_list = config_training['batch_sizes']
            # Ensure batch_size is set (use first batch_size value for initialization)
            if 'batch_size' not in config_training:
                config_training['batch_size'] = batch_sizes_list[0]
            batch_sizes_windows = batch_sizes_list
        else:
            batch_sizes_windows = [config_training['batch_size']] * num_stages

        # Initialize window scheduler
        initial_lrs_windows = config_training.get('initial_lrs', [config_training['initial_lrs'][0]] * num_stages)
        self.window_scheduler = WindowScheduler(
            waiting_epochs=waiting_epochs,
            time_windows=time_windows,
            batch_sizes=batch_sizes_windows,
            initial_lrs=initial_lrs_windows,
            config_training=config_training,
        )

        # define optimizer and scheduler with linear warm-up
        self.optimizer = tc.optim.Adam(self.model.parameters(), lr=self.config_training['initial_lrs'][0])
        self.warm_up_epochs = config_training.get('time_of_lr_warm_up', 0)
        self.scheduler = self._build_scheduler(self.optimizer, self.warm_up_epochs, self.config_training['gamma_lr'])
        self.scaler = None  # set to tc.amp.GradScaler('cuda') to enable mixed precision
        
        #extract normalization statistics
        self.maxima_or_mean_field, self.minima_or_std_field, self.maxima_or_mean_parameter, self.minima_or_std_parameter = load_normalization_statistics(self.path_to_training_data)

        # Print normalization statistics
        print("\n--- Normalization Statistics ---")
        print("Fields (maxima or mean):", self.maxima_or_mean_field)
        print("Fields (minima or std): ", self.minima_or_std_field)
        print("Parameters (maxima or mean):", self.maxima_or_mean_parameter)
        print("Parameters (minima or std): ", self.minima_or_std_parameter)
        print("--------------------------------\n")
        
        self.dict_of_normalizations = {'maxima_or_mean_field' : self.maxima_or_mean_field, 'minima_or_std_field' : self.minima_or_std_field, 'maxima_or_mean_parameter' : self.maxima_or_mean_parameter, 'minima_or_std_parameter': self.minima_or_std_parameter}
        # Load base datasets (unwindowed trajectories) once
        normalization_fields = self.config_training['which_normalization_fields']
        normalization_parameters = self.config_training['which_normalization_parameters']
        self.base_training_dataset = PDEDataset(self.path_to_training_data,self.dict_of_normalizations,
                                               normalization_fields=normalization_fields,
                                               normalization_parameters=normalization_parameters)
        self.base_validation_dataset = PDEDataset(self.path_to_validation_data,self.dict_of_normalizations,
                                                 normalization_fields=normalization_fields,
                                                 normalization_parameters=normalization_parameters)

        # training/validation loaders are built in training_and_validation_cycle,
        # after any checkpoint load, so the window size matches the resumed stage.
        self.training_loader = None
        self.validation_loader = None

        # define empty losses based on the model
        self.training_losses = {key: [] for key in self.model.training_loss_keys}
        self.validation_losses = {key: [] for key in self.model.validation_loss_keys}

        # learning rate schedule and optimizer configuration
        self.reset_lr = config_training.get('reset_lr', False)
        self.reset_optimizer_state = config_training.get('reset_optimizer_state', False)
        self.early_stopping = config_training.get('early_stopping', None)

    @staticmethod
    def _build_scheduler(optimizer, warm_up_epochs, gamma_lr):
        if warm_up_epochs > 0:
            lambda1 = lambda i : (i + 1) / (warm_up_epochs + 1)
            warmup = tc.optim.lr_scheduler.LambdaLR(optimizer,lambda1)
            decay = tc.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma_lr)
            return tc.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[warm_up_epochs])
        return tc.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma_lr)

    def training_and_validation_cycle(self):
        print('----------------------- Start training and validation -----------------------')

        if self.checkpoint:
            start_epoch = load_checkpoint(self, self.training_number, self.extra_name_checkpoint) + 1
        else:
            start_epoch = 0

        self.training_loader, self.validation_loader = make_training_and_validation_datasets(
            self.window_scheduler, self.base_training_dataset, self.base_validation_dataset,
            self.path_to_training_data, self.path_to_validation_data, self.config_training,
            self.window_scheduler.get_window_size(start_epoch),
        )

        count_not_saved = 0
        for epoch in range(start_epoch, self.maximum_epochs):
            transition_info = self.window_scheduler.handle_stage_transition(
                epoch, self.optimizer, self.scheduler, self.reset_lr, self.reset_optimizer_state
            )
            if transition_info['transitioned']:
                self.model.best_val_loss = float('inf')
                print(f"  Best validation loss reset")
            if transition_info['new_lr'] is not None:
                self.scheduler = self._build_scheduler(self.optimizer, self.warm_up_epochs, self.config_training['gamma_lr'])
            if transition_info['new_window_size'] is not None:
                self.training_loader, self.validation_loader = make_training_and_validation_datasets(
                    self.window_scheduler, self.base_training_dataset, self.base_validation_dataset,
                    self.path_to_training_data, self.path_to_validation_data, self.config_training,
                    transition_info['new_window_size']
                )

            # Print window stage info at each epoch
            stage = self.window_scheduler.get_current_stage(epoch)
            window_size = self.window_scheduler.get_window_size(epoch)
            batch_size = self.config_training['batch_size']
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"\n[Epoch {epoch:4d}] Stage {stage}: window_size={window_size}, batch_size={batch_size}, lr={current_lr:.6f}")

            if hasattr(self.model, 'on_epoch_start'):
                self.model.on_epoch_start(epoch)

            t0 = time.time()
            training_epoch_losses, _ = self.cycle_over_data_loader(self.training_loader, 'training', epoch)
            t_train = time.time() - t0
            t0 = time.time()
            validation_epoch_losses, validation_backward_loss_keys = self.cycle_over_data_loader(self.validation_loader, 'validation', epoch)
            t_val = time.time() - t0
            print(f"  Time: train={t_train:.2f}s, val={t_val:.2f}s")
            for loss in self.training_losses:
                self.training_losses[loss].append(training_epoch_losses[loss])
            for loss in self.validation_losses:
                self.validation_losses[loss].append(validation_epoch_losses[loss])

            self._print_epoch_losses(epoch, training_epoch_losses, validation_epoch_losses)

            if hasattr(self.model, 'on_epoch_end'):
                window_size = self.window_scheduler.get_window_size(epoch)
                self.model.on_epoch_end(epoch, validation_epoch_losses, window_size)

            if getattr(self.model, '_request_optimizer_rebuild', False):
                self.model._request_optimizer_rebuild = False
                current_lr = self.optimizer.param_groups[0]['lr']
                params = self.model.get_optimizable_parameters() if hasattr(self.model, 'get_optimizable_parameters') else self.model.parameters()
                self.optimizer = tc.optim.Adam(params, lr=current_lr)
                self.scheduler = self._build_scheduler(self.optimizer, self.warm_up_epochs, self.config_training['gamma_lr'])

            self.scheduler.step()
            if self.model.check_if_best_val_loss(validation_epoch_losses, validation_backward_loss_keys):
                save_checkpoint(self, self.training_number, self.extra_name_checkpoint, epoch=epoch)
                print("Model saved!")
                count_not_saved = 0
            else:
                count_not_saved +=1
                print(f"Validation loss not decreased for {count_not_saved} epochs.")
                if self.early_stopping is not None and count_not_saved >= self.early_stopping:
                    print(f"Early stopping triggered after {count_not_saved} epochs without improvement.")
                    return self._load_best_model()
        return self._load_best_model()

    def _load_best_model(self):
        """Load and return the best model from the checkpoint."""
        load_checkpoint(self, self.training_number, self.extra_name_checkpoint)
        return self.model

    def cycle_over_data_loader(self, dataloader: DataLoader, training_or_validation: str, epoch: int):
        losses_dict = self.training_losses if training_or_validation == 'training' else self.validation_losses
        epoch_losses = {key: 0.0 for key in losses_dict}

        batch_count = 0
        backward_loss_keys = set()
        is_training = training_or_validation == 'training'

        self.model.set_mode(training_or_validation)
        context_manager = tc.no_grad() if not is_training else nullcontext()

        with context_manager:
            for parameters, fields_batch, times, masks in dataloader:
                if is_training:
                    self.optimizer.zero_grad()

                with tc.amp.autocast('cuda', enabled=(self.scaler is not None)):
                    losses, backward_loss_keys = self.model.get_losses(parameters, fields_batch, times, masks, training_or_validation, epoch, self.maxima_or_mean_field, self.minima_or_std_field)

                if is_training:
                    backward_loss = sum(losses[k] for k in backward_loss_keys)

                    if backward_loss.requires_grad:
                        if self.scaler is not None:
                            self.scaler.scale(backward_loss).backward()
                            if self.model.clipping[0]:
                                self.scaler.unscale_(self.optimizer)
                                trainable_params = [p for p in self.model.parameters() if p.requires_grad]
                                if trainable_params:
                                    tc.nn.utils.clip_grad_norm_(trainable_params, max_norm=self.model.clipping[1])
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            backward_loss.backward()
                            if self.model.clipping[0]:
                                trainable_params = [p for p in self.model.parameters() if p.requires_grad]
                                if trainable_params:
                                    tc.nn.utils.clip_grad_norm_(trainable_params, max_norm=self.model.clipping[1])
                            self.optimizer.step()

                for key in epoch_losses:
                    detached = losses[key].detach()
                    if detached.dim() == 0:
                        epoch_losses[key] += detached.item()
                    else:
                        epoch_losses[key] += detached.cpu().numpy()
                batch_count += 1

        if batch_count > 0:
            for key in epoch_losses:
                epoch_losses[key] /= batch_count

        window_size = self.window_scheduler.get_window_size(epoch)
        if is_training and batch_count > 0:
            print(f"  {training_or_validation.capitalize()}: {batch_count} batches, window_size={window_size}")

        return epoch_losses, backward_loss_keys

    def _print_epoch_losses(self, epoch, training_losses, validation_losses):
        all_keys = list(dict.fromkeys(list(training_losses.keys()) + list(validation_losses.keys())))
        header = f"{'Loss':<26} {'Train':>12} {'Val':>12}"
        print(f"  {header}")
        print(f"  {'-' * len(header)}")
        for key in all_keys:
            t_val = training_losses.get(key, None)
            v_val = validation_losses.get(key, None)
            t_str = self._format_loss_value(t_val)
            v_str = self._format_loss_value(v_val)
            print(f"  {key:<26} {t_str:>12}  {v_str:>12}")

    @staticmethod
    def _format_loss_value(val):
        if val is None:
            return '-'
        if np.isscalar(val):
            v = float(val)
            if v == 0.0:
                return "0"
            if abs(v) < 1e-6:
                return f"{v:.3e}"
            return f"{v:.6f}"
        arr = np.array(val)
        fmt = lambda x: Training._format_loss_value(x)
        return '[' + ', '.join(fmt(x) for x in arr.flat) + ']'
    
