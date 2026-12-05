# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from pathlib import Path
import itertools
#
import util
from bridge_game import Calls

def linear_with_init(input_dim, output_dim, activation, reproducible_test):
    lin = nn.Linear(input_dim, output_dim)
    if reproducible_test:
        nn.init.constant_(lin.weight, 0.5)
        nn.init.constant_(lin.bias, 0.1)
    else:
        nn.init.kaiming_uniform_(lin.weight, nonlinearity=activation)
        nn.init.zeros_(lin.bias)
    return lin

class ParameterizedModel(nn.Module):
    def __init__(self, name:Optional[str]=None, param_file:Optional[str]=None):
        # super(ParameterizedModel, self).__init__()
        super().__init__()  # Required for nn.Module
        # for identification purposes
        self._name = name
        self._param_file = param_file
        self._version = int(0)

    @property
    def name(self) -> Optional[str]:
        return self._name

    def set_name(self, name):
        self._name = name
        self._param_file = None

    @property
    def version(self) -> int:
        return self._version

    def increment_version(self) -> int:
        self._version += 1
        return self._version

    @property
    def name_version(self) -> str:
        n = "" if self._name is None else self._name
        return f"{n}.{self._version}"
    
    @property
    def param_file(self) -> Optional[str]:
        return self._param_file

    def set_param_file(self, param_file):
        """
        param_file  can be full_file_path with directory
        """
        self._param_file = param_file
        file_path = Path(param_file)
        self._name = file_path.name

    def copy_from_another(self, model):
        self.load_state_dict(model.state_dict())
        self.set_param_file(model.param_file)

    def device(self):
        try:
            return next(itertools.chain(self.parameters(), self.buffers())).device
        except StopIteration:
            return torch.device("cpu")

    def load_weights_from_file(self, model_file_path:str):
        """
        return True if success
        """
        try:
            if not model_file_path or not model_file_path.strip():
                print(f"Model {self.name} ignore empty model_file_path", model_file_path)
                return False
            else:
                print(f"Model {self.name} load_weights_from_file", model_file_path)
                full_file_path = Path(model_file_path)
                ext = full_file_path.suffix
                if (ext != ".pt"):
                    raise ValueError(f"Model file {model_file_path} is not Pytorch")
                device = self.device()
                state_dict = torch.load(model_file_path, weights_only=True, map_location=device)
                self.load_state_dict(state_dict)
                self.set_param_file(full_file_path)
        except Exception as err:
            print(f"Model {self.name} load_weights_from_file error", model_file_path, err)
            raise err

    def freeze_weights(self):
        # Freeze all parameters in the model
        for param in self.parameters():
            param.requires_grad = False

        # (Optional) Set model to eval mode to freeze layers like Dropout or BatchNorm
        self.eval()

    def compute_gradient_norms(self):
        """
        Returns the L2 gradient norm, number of active named param gradients, total number of named params
        """
        grad_sq = 0.0
        active_named_param_grads = 0
        named_param_count = 0

        for name, param in self.named_parameters():
            named_param_count += 1
            if param.grad is not None:
                active_named_param_grads += 1
                grad_sq += param.grad.data.norm(2).item() ** 2

        named_grad_norm = grad_sq ** 0.5
        return named_grad_norm, active_named_param_grads, named_param_count

    def has_gradient(self):
        for name, param in self.named_parameters():
            if param.requires_grad and param.grad is not None:
                grad_mean = param.grad.abs().mean().item()
                if grad_mean > 0:
                    # print(f"Gradient flowing in {name}: Mean Abs = {grad_mean:.6f}")
                    return True
        return False

    def get_activation_function(self, a):
        if a == "relu":
            return F.relu
        elif a == "tanh":
            return F.tanh
        else:
            return None

    def get_activation_layer(self, a):
        if a == "relu":
            return nn.ReLU()
        elif a == "tanh":
            return nn.Tanh()
        else:
            return nn.Identity()

    def model_parameter_count(self):
        """
        Returns trainable_params, total_params
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable_params, total_params

    def print_model_details(self, label:str):
        trainable_params, total_params = self.model_parameter_count()
        print(label, "model", self.name, "param_file", self.param_file,
              "trainable_params", trainable_params, "total_params", total_params, str(self))

class ActorCritic(ParameterizedModel):

    def __init__(self, input_dim:int=480, hidden_dim:int=1024, action_dim:int=38, fc_count:int=4,
                 activation:str="relu", reproducible_test:bool=False, 
                 name:Optional[str]=None, param_file:Optional[str]=None):
        """
        fixed_params: Parameters are initialized to constants
        For the ENN+PNN, hidden_dim:int=768
        """
        def linear(input_dim, output_dim):
            return linear_with_init(input_dim, output_dim, activation, reproducible_test)

        super(ActorCritic, self).__init__(name=name, param_file=param_file)
        
        self.activation = activation
        # self.model = model
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 4-layer MLP foundation [1, 3]
        fc_layers = []
        dim = input_dim
        for i in range(fc_count):
            fc_layers.append(linear(dim, hidden_dim))
            dim = hidden_dim

        self.fc = nn.ModuleList(fc_layers)

        # Policy Head: 35 bids + Pass, Double, Redouble [1, 4]
        self.policy_head = linear(hidden_dim, action_dim)
        
        # Value Head: Predicts expected game outcome [1, 5]
        self.value_head = linear(hidden_dim, 1)

    def forward(self, x, mask=None):
 
        activation = self.get_activation_function(self.activation)

        x = x.float()
        for i, layer in enumerate(self.fc):
            x = layer(x)
            if activation is not None:
                x = activation(x)

        logits = self.policy_head(x)
        
        # Invalid Action Masking [6, 7]
        if mask is not None:
            logits = logits.masked_fill(mask == 0, float('-inf'))
            
        value = self.value_head(x)
        # Returns action logits and predicted value
        # Do NOT call softmax
        return logits, value.squeeze(), None

class ENNResidualBlock(nn.Module):
    """
    A 2-layer Fully Connected Residual Block.
    Contains skip connections: Output = ReLU(Linear2(ReLU(Linear1(X))) + X)
    """
    def __init__(self, hidden_dim: int = 768, dropout: float = 0.0, reproducible_test: bool = False):
        super().__init__()
        activation = "relu"
        self.fc1 = linear_with_init(hidden_dim, hidden_dim, activation, reproducible_test)
        self.relu1 = nn.ReLU()
        self.fc2 = linear_with_init(hidden_dim, hidden_dim, activation, reproducible_test)
        self.relu2 = nn.ReLU()
        self.cleanse = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu1(self.fc1(x))
        out = self.cleanse(out)
        out = self.fc2(out)
        out = self.cleanse(out)
        # Skip Connection
        return self.relu2(out + residual)

class EstimationNetwork(ParameterizedModel):
    def __init__(self, input_dim:int=480, hidden_dim:int=768, action_dim:int=52, residual_block_count:int=1,
                activation:str=None, dropout: float = 0.0, reproducible_test:bool=False, return_logits: bool=True,
                name:Optional[str]=None, param_file:Optional[str]=None):
        """
        fixed_params: Parameters are initialized to constants
        """

        super(EstimationNetwork, self).__init__(name=name, param_file=param_file)

        self.return_logits = return_logits
        self.activation = activation
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        activation_layer = self.get_activation_layer(self.activation)
        self.input_layer = nn.Sequential(
                    linear_with_init(input_dim, hidden_dim, activation, reproducible_test),
                    activation_layer
                )

        # 4-layer MLP foundation [1, 3]
        fc_layers = []
        for i in range(residual_block_count):
            fc_layers.append(ENNResidualBlock(hidden_dim, dropout=dropout, reproducible_test=reproducible_test))
        self.fc = nn.ModuleList(fc_layers)

        # last layer
        self.output_head = nn.Linear(hidden_dim, action_dim)

        # Belief Head: probability of 52 cards from 52 sigmoid neurons
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mask=None):
        """
        Accepts mask to be compatible with the PNN model
        """
        # Rong et al did not mention activation so it will be an ablation
        # activation = self.get_activation_function(self.activation)
    
        x = self.input_layer(x.float())
        for i in range(len(self.fc)):
            x = self.fc[i](x)
            # if activation is not None:
            #     x = activation(x)

        logits = self.output_head(x)  

        # return two values to be compatible with the ENN model
        if self.return_logits:
            return logits, None, None  # For use with nn.BCEWithLogitsLoss()
        else:
            return self.sigmoid(logits), None, None # for use with nn.BCELoss()


class EnnPnn(ParameterizedModel):
    def __init__(self, input_dim:int=480, enn_hidden_dim:int=768, enn_action_dim:int=52, enn_block_count:int=1,
                 enn_activation:str=None, enn_dropout:float=0.0, enn_model_file:str=None, enn_freeze_weights:bool=True,
                 pnn_activation:str="relu", pnn_hidden_dim:int=768, pnn_action_dim:int=38,
                 pnn_fc_count:int=4, reproducible_test:bool=False, return_logits: bool = True,
                 name:Optional[str]=None, param_file:Optional[str]=None,
                ):
        super(EnnPnn, self).__init__(name=name, param_file=param_file)


        # ENN
        self.enn = EstimationNetwork(input_dim=input_dim, hidden_dim=enn_hidden_dim, action_dim=enn_action_dim, 
                        residual_block_count=enn_block_count, activation=enn_activation, dropout=enn_dropout,
                        reproducible_test=reproducible_test, return_logits=return_logits)
        if enn_model_file is not None:
            self.enn.load_weights_from_file(enn_model_file)
        if enn_freeze_weights:
            self.enn.freeze_weights()

        # If the ENN returns logits then we need to apply sigmoid
        self.sandwich_layer = nn.Sigmoid() if return_logits else nn.Identity()

        # PNN
        self.pnn = ActorCritic(input_dim=input_dim+enn_action_dim, hidden_dim=pnn_hidden_dim, 
                        action_dim=pnn_action_dim, fc_count=pnn_fc_count,
                        activation=pnn_activation, reproducible_test=reproducible_test)


    def forward(self, x, mask=None):
        """
        mask    legal_bid mask for PNN
        """
        p, _, _ = self.enn(x.float())
        q = self.sandwich_layer(p)
        x, value, _ = self.pnn(torch.cat((x, q), dim=1), mask)
        return x, value, p

    def compute_submodule_norms(self):
        enn_norm, enn_active_grads, enn_param_count = self.enn.compute_gradient_norms()
        pnn_norm, pnn_active_grads, pnn_param_count = self.pnn.compute_gradient_norms()
        # print(f"[Grad Check] ENN Norm: {enn_norm:.6f} ({enn_active_grads}/{enn_param_count} active grads)")
        # print(f"[Grad Check] PNN Norm: {pnn_norm:.6f} ({pnn_active_grads}/{pnn_param_count} active grads)")
        return {"enn_norm": enn_norm, "pnn_norm": pnn_norm}

class AlwaysPass(ParameterizedModel):
    def __init__(self, input_dim:int=480, action_dim:int=38,
                 name:Optional[str]=None, param_file:Optional[str]=None,):
        super(AlwaysPass, self).__init__(name=name, param_file=param_file)
        target_output = torch.zeros((action_dim), dtype=torch.float64)
        target_output[Calls.PASS] = 1.0
        self.linear = nn.Linear(input_dim, action_dim, bias=True)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.bias.copy_(target_output)

    def forward(self, x, mask=None):
        return self.linear(x.float()), None, None


def load_model_from_file(model_file_path):
    try:
        model = torch.load(model_file_path, weights_only=False)
        return model
    except Exception as err:
        print(f"clone_model error: {type(err).__name__} - {err}")