import numpy as np
import torch as tc
import torch.nn.functional as F
from torch import nn

class Encoder(nn.Module):
    def __init__(self, config_training:dict, model_information:dict):
        super().__init__()
        
        self.device = config_training['device']
        self.convolutional_encoder = Convolutional_Encoder(config_training, model_information['auto_encoding'])
    def forward(self, fields:list, is_AE_frozen: bool):

        latent_vector = self.convolutional_encoder(fields)
        regularization_latent = self.l1_latent_regularization(latent_vector)
        
        if is_AE_frozen:
            latent_vector = latent_vector.detach()
            
        return latent_vector, regularization_latent
    
    def l1_latent_regularization(self, latent_vector: tc.tensor):
        return tc.mean(tc.abs(latent_vector))

class Convolutional_Encoder(nn.Module):
    def __init__(self, config_training:dict, convolutional_information:dict):
      
        super().__init__()
        self.number_of_spatial_dimensions = len(convolutional_information['input_dimension_encoder']) - 1
        self.filters = convolutional_information['filters_encoder']
        self.kernel = convolutional_information['kernel_encoder']
        self.dim_input = convolutional_information['input_dimension_encoder']
        self.strides = tuple(convolutional_information['strides_encoder'])
        self.channels = np.concatenate(([self.dim_input[0]], self.filters))
        self.size_kernel = [(np.array(k) - 1) // 2 for k in self.kernel]  # Adjust padding based on kernel size
        self.output_dfnn = convolutional_information['latent_dimension']
        self.group_norm_encoder = convolutional_information['group_norm_encoder']
        self.max_number_group_norm = len(self.kernel) + 1 #last one is dense layer
        self.validate_config_file(convolutional_information)

        self.input_dfnn = self.dim_input.copy()
        spatial_shapes = [[int(s) for s in self.dim_input[1:]]]

        # Select convolution class based on spatial dimensions
        conv_class = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}[self.number_of_spatial_dimensions]

        # Activation function
        self.ELU = nn.ELU()
        self.activation = self.ELU

        # Convolutional layers and BatchNorm layers
        self.convolutionals = nn.ModuleList()
        self.group_norm_layers = nn.ModuleList()
        self.len_kernel = len(self.kernel)
        self.last_activation = convolutional_information['last_activation_encoder']

        for i in range(self.len_kernel):
            self.convolutionals.append(conv_class(self.channels[i], self.filters[i], self.kernel[i], stride=self.strides[i], padding=self.size_kernel[i], padding_mode='replicate', bias=True))
            if self.group_norm_encoder[i]:
                self.group_norm_layers.append(tc.nn.GroupNorm(self.filters[i]//2, self.filters[i]))
            else:
                self.group_norm_layers.append(None)
            nn.init.xavier_uniform_(self.convolutionals[i].weight)

            self.input_dfnn[0] = self.filters[i]
            for d in range(self.number_of_spatial_dimensions):
                self.input_dfnn[d + 1] = np.ceil(self.input_dfnn[d + 1] / 2) if self.strides[i][d] == 2 else self.input_dfnn[d + 1]
            spatial_shapes.append([int(s) for s in self.input_dfnn[1:]])

        self.shape_before_mlp_encoder = self.input_dfnn
        convolutional_information['shape_before_mlp_encoder'] = self.shape_before_mlp_encoder
        convolutional_information['encoder_spatial_shapes'] = spatial_shapes
        self.input_dfnn = int(np.prod(self.input_dfnn))
        
        # Dense fully-connected layer
        self.dfnn = nn.Linear(self.input_dfnn, self.output_dfnn, bias=True)
        nn.init.xavier_uniform_(self.dfnn.weight)
        if self.group_norm_encoder[-1]:
            self.group_norm_layers.append(tc.nn.LayerNorm(self.output_dfnn))
        else:
            self.group_norm_layers.append(None)
            
    def validate_config_file(self, convolutional_information:dict):
        if self.max_number_group_norm != len(convolutional_information['group_norm_encoder']):
            raise TypeError(f'Length group_norm_encoder is wrong. It is {len(convolutional_information["group_norm_encoder"])}, should be {self.max_number_group_norm}.')
        for i in self.kernel:
            if len(i)!= self.number_of_spatial_dimensions:
                raise TypeError('Lenght kernel not equal to number_of_spatial_dimensions.')
        for i in self.strides:
            if len(i)!= self.number_of_spatial_dimensions:
                raise TypeError('Lenght strides not equal to number_of_spatial_dimensions.')
        
        
    def forward(self, x:tc.tensor):
        for i, conv_layer in enumerate(self.convolutionals):
            x = conv_layer(x)
            if self.group_norm_encoder[i]:
                x = self.group_norm_layers[i](x)
            x = self.activation(x)
        x = tc.flatten(x, 1)  # Flatten across the batch dimension
        x = self.dfnn(x)
        if self.group_norm_encoder[-1]:
            x = self.group_norm_layers[-1](x)
        if self.last_activation:
            x = self.activation(x)
        return x
    
class Decoder(nn.Module):
    def __init__(self, config_training:dict, model_information:dict):
        super().__init__()
        self.device = config_training['device']
        self.convolutional_decoder = Convolutional_Decoder(config_training, model_information['auto_encoding'])
 
    def forward(self, latent_vector:tc.tensor, is_AE_frozen: bool):
        reconstructed_fields = self.convolutional_decoder(latent_vector)
        if is_AE_frozen:
            reconstructed_fields = reconstructed_fields.detach()
        return reconstructed_fields
    
class Convolutional_Decoder(nn.Module):
    def __init__(self, config_training:dict, convolutional_information:dict):
      
        super().__init__()
        self.number_of_spatial_dimensions = len(convolutional_information['input_dimension_encoder']) - 1
        self.first_channel = convolutional_information['filters_encoder'][-1]
        self.filters = np.concatenate([np.array([self.first_channel]), np.array(convolutional_information['filters_decoder']),np.array([int(convolutional_information['input_dimension_encoder'][0])])])
        self.kernel = convolutional_information['kernel_decoder']
        if len(self.kernel) != len(self.filters):
            raise TypeError("Length kernel of " + str(convolutional_information['input_dimension_encoder'])+ " is not lenght of filters - 2")
        self.strides = tuple(convolutional_information['strides_decoder'])
        self.size_kernel = [(np.array(k) - 1) // 2 for k in self.kernel]  # Adjust padding based on kernel size
        self.input_dfnn = convolutional_information['latent_dimension']
        self.shape_before_mlp_encoder = convolutional_information['shape_before_mlp_encoder']
        self.output_dfnn = int(np.prod(self.shape_before_mlp_encoder))
        self.convolutional_information = convolutional_information["group_norm_decoder"]

        # Select transposed convolution class based on spatial dimensions
        conv_transpose_class = {1: nn.ConvTranspose1d, 2: nn.ConvTranspose2d, 3: nn.ConvTranspose3d}[self.number_of_spatial_dimensions]

        # Activation function (use only one for now)
        self.ELU = nn.ELU()
        self.activation = self.ELU

        # Convolutional layers and BatchNorm layers
        self.transposed_convolutionals = nn.ModuleList()
        self.group_norm_layers = nn.ModuleList()
        self.len_filters = len(self.filters)
        self.last_activation = convolutional_information['last_activation_decoder']
        max_number_layer_norm = len(self.kernel) + 1
        if max_number_layer_norm != len(convolutional_information['group_norm_decoder']):
            raise TypeError(f'Length group_norm_decoder is wrong. It is {len(convolutional_information["group_norm_decoder"])}, should be {max_number_layer_norm}.')

        # Dense fully-connected layer
        self.dfnn = nn.Linear(self.input_dfnn, self.output_dfnn, bias=True)
        if convolutional_information["group_norm_decoder"][0]:
            self.group_norm_layers.append(tc.nn.LayerNorm(self.output_dfnn))
        else:
            self.group_norm_layers.append(None)
        nn.init.xavier_uniform_(self.dfnn.weight)
        # convolutional layers

        for i in range(self.len_filters-1):
            stride_i = self.strides[i]
            kernel_i = self.kernel[i]
            output_padding_i = tuple(
                1 if (int(stride_i[d]) == 2 and int(kernel_i[d]) % 2 == 1) else 0
                for d in range(self.number_of_spatial_dimensions)
            )
            self.transposed_convolutionals.extend([conv_transpose_class(self.filters[i],self.filters[i+1],self.kernel[i],self.strides[i],padding=self.size_kernel[i], output_padding=output_padding_i)])
            if convolutional_information["group_norm_decoder"][i+1]:
                self.group_norm_layers.append(tc.nn.GroupNorm(self.filters[i+1]//2, self.filters[i+1]))
            else:
                self.group_norm_layers.append(None)
            nn.init.xavier_uniform_(self.transposed_convolutionals[i].weight)

    def forward(self, x:tc.tensor):
        x = self.dfnn(x)
        if self.convolutional_information[0]:
            x = self.group_norm_layers[0](x)
            
        if self.last_activation:
            x = self.activation(x) 
        reshape_dims = (x.size()[0],) + tuple(int(s) for s in self.shape_before_mlp_encoder)
        x = tc.reshape(x, reshape_dims)
        
        length = len(self.transposed_convolutionals)
        for i in range(length-1):
            x = self.transposed_convolutionals[i](x)
            if self.convolutional_information[i+1]:
                x = self.group_norm_layers[i+1](x)
            x = self.activation(x)
        x = self.transposed_convolutionals[-1](x)
        return x
    
class F_Latent(nn.Module): 
    def __init__(self, config_training:dict, model_information:dict):
        super().__init__()
        self.param_dim = config_training['number_of_parameters']
        self.relu = nn.ReLU()
        self.ELU = nn.ELU()
        self.tanh = nn.Tanh()
        self.elu = nn.ELU()
        self.leaky = nn.LeakyReLU()
        self.activation = self.ELU
        self.number_of_layers = model_information['number_of_layers_f']
        self.parameter_information = model_information['parameter_information']
        self.n_FiLM_conditioning = model_information['n_FiLM_conditioning']
        self.scaling_output_factor = model_information['scaling_output_factor']
        n_neurons = model_information['n_neurons_f']
        self.final_latent_dim = model_information['auto_encoding']['latent_dimension']
        self.layer_norm_node = model_information['layer_norm_node']
        self.layers_norm = tc.nn.ModuleList()
        max_number_layer_norm = self.number_of_layers + 2 if self.number_of_layers > 0 else 1
        
        if max_number_layer_norm != len(model_information['layer_norm_node']):
            raise TypeError(f'Length layer_norm_f is wrong. It is {len(model_information["layer_norm_node"])}, should be {max_number_layer_norm}.')
        
        #get dimensions of the output of each layer
        dimension_outputs_layers = []
        if self.number_of_layers > 0:
            dimension_outputs_layers.append(n_neurons)
        for i in range(self.number_of_layers):
            dimension_outputs_layers.append(n_neurons)
        dimension_outputs_layers.append(self.final_latent_dim)
        
        #build list of layers norm where needed
        for count, l in enumerate(model_information['layer_norm_node']):
            if l:
                self.layers_norm.append(tc.nn.LayerNorm(dimension_outputs_layers[count]))
            else:
                self.layers_norm.append(None)
                
        if self.parameter_information == 'concatenation':
            if self.number_of_layers !=0:

                if self.param_dim > 0:
                    self.linears = nn.ModuleList([nn.Linear(self.final_latent_dim + self.param_dim, n_neurons, bias = True)])
                    self.layers_norm.append(tc.nn.LayerNorm(n_neurons))
                else:
                    self.linears = nn.ModuleList([nn.Linear(self.final_latent_dim, n_neurons, bias = True)])
                    self.layers_norm.append(tc.nn.LayerNorm(n_neurons))

                self.linears.extend([nn.Linear(n_neurons, n_neurons, bias = True) for i in range(self.number_of_layers)])
                self.layers_norm.extend([ tc.nn.LayerNorm(n_neurons) for i in range(self.number_of_layers)])
                self.linears.append(nn.Linear(n_neurons, self.final_latent_dim, bias = True))
                self.layers_norm.append(tc.nn.LayerNorm(self.final_latent_dim))

                for i in self.linears:
                    nn.init.xavier_uniform_(i.weight)
                
                nn.init.xavier_uniform_(self.linears[-1].weight)
                
            else:
                
                if self.param_dim > 0:
                    self.dfnn = nn.Linear(self.final_latent_dim + self.param_dim, self.final_latent_dim, bias = True)
                    self.layers_norm.append(tc.nn.LayerNorm(self.final_latent_dim))
                    nn.init.xavier_uniform_(self.dfnn.weight)
                else:
                    self.dfnn = nn.Linear(self.final_latent_dim, self.final_latent_dim, bias = True)
                    self.layers_norm.append(tc.nn.LayerNorm(self.final_latent_dim))
                    nn.init.xavier_uniform_(self.dfnn.weight)


        elif self.parameter_information == 'FiLM':

            if self.param_dim > 0:
                self.param_FiLM_gamma = nn.ModuleList([nn.Linear(self.param_dim, self.final_latent_dim, bias = True)])
                self.param_FiLM_beta = nn.ModuleList([nn.Linear(self.param_dim, self.final_latent_dim, bias = True)])
                self.param_FiLM_gamma.extend([nn.Linear(self.param_dim, n_neurons, bias = True) for i in range(self.n_FiLM_conditioning)])
                self.param_FiLM_beta.extend([nn.Linear(self.param_dim, n_neurons, bias = True) for i in range(self.n_FiLM_conditioning)])

            self.linears = nn.ModuleList([nn.Linear(self.final_latent_dim, n_neurons, bias = True)])
            self.layers_norm.append(tc.nn.LayerNorm(n_neurons))
            self.linears.extend([nn.Linear(n_neurons, n_neurons, bias = True) for i in range(self.number_of_layers )])
            self.layers_norm.extend([tc.nn.LayerNorm(n_neurons) for i in range(self.number_of_layers )])
            self.linears.append(nn.Linear(n_neurons, self.final_latent_dim, bias = True))   
            self.layers_norm.append(tc.nn.LayerNorm(self.final_latent_dim))     

            for i in self.linears:
                nn.init.xavier_uniform_(i.weight)
                
            nn.init.xavier_uniform_(self.linears[-1].weight)
            
        else:
            raise ValueError("Wrong name of the type of parameter information")
    
        #define scale of output
        if self.scaling_output_factor[0]:
            self.output_scale = nn.Parameter(tc.tensor(float(self.scaling_output_factor[1])))
        else:
            self.register_buffer('output_scale', tc.tensor(float(self.scaling_output_factor[1])))
            
    def forward(self, t:tc.tensor, x:tc.tensor, parameter:tc.tensor):
        
        if self.parameter_information == 'concatenation':
            if self.param_dim > 0:
                x = tc.cat((x, parameter), dim=1)
                
            if self.number_of_layers !=0:
            # First layer
                x = self.linears[0](x)
                if self.layer_norm_node[0]:
                    x = self.layers_norm[0](x)
                x = self.activation(x)
                
                # Middle layers with residual connections
                for count, i in enumerate(self.linears[1:-1]):
                    x = i(x)
                    if self.layer_norm_node[count+1]:
                        x = self.layers_norm[count+1](x)
                    x = self.activation(x)
                
                # Final layer
                x = self.linears[-1](x)
                if self.layer_norm_node[-1]:
                    x = self.layers_norm[-1](x)
            else:
                x = self.dfnn(x)
            return x * self.output_scale
            

        elif self.parameter_information == 'FiLM':
            if self.param_dim > 0:
                parameter_vector_gamma = self.param_FiLM_gamma[0](parameter)
                parameter_vector_beta = self.param_FiLM_beta[0](parameter)
                x = parameter_vector_gamma * x + parameter_vector_beta

            # First layer
            x = self.linears[0](x)
            if 0 < self.n_FiLM_conditioning:
                parameter_vector_gamma = self.param_FiLM_gamma[1](parameter)
                parameter_vector_beta = self.param_FiLM_beta[1](parameter)
                x = parameter_vector_gamma * x + parameter_vector_beta
            if self.layer_norm_node[0]:
                x = self.layers_norm[0](x)
            x = self.activation(x)
            
            # Middle layers with residual connections
            for count, i in enumerate(self.linears[1:-1], start=1):
                x = i(x)
                if (count+1) < self.n_FiLM_conditioning:
                    parameter_vector_gamma = self.param_FiLM_gamma[count+1](parameter)
                    parameter_vector_beta = self.param_FiLM_beta[count+1](parameter)
                    x = parameter_vector_gamma * x + parameter_vector_beta
                if self.layer_norm_node[count+1]:
                    x = self.layers_norm[count+1](x)
                x = self.activation(x)
                
            # Final layer
            x = self.linears[-1](x)
            if self.layer_norm_node[-1]:
                x = self.layers_norm[-1](x)

            return x * self.output_scale
