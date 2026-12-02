# load_sl.py
import torch
import pickle
import numpy as np
from collections import OrderedDict
from pathlib import Path
#
from config import initialize_epnn_rl_config, initialize_kita_pnn_rl_config, KITA_RL_BEST
import models
import util


def load_pnn_model_from_file(config, initial_model_path, model=None, confirm_param_changed=False):

    """
    actor_critic/linear.b       fc1.bias
    actor_critic/linear.w       fc1.weight
    actor_critic/linear_1.b     fc2.bias
    actor_critic/linear_1.w     fc2.weight
    actor_critic/linear_2.b     fc3.bias
    actor_critic/linear_2.w     fc3.weight
    actor_critic/linear_3.b     fc4.bias
    actor_critic/linear_3.w     fc4.weight
    actor_critic/linear_4.b     policy_head.bias
    actor_critic/linear_4.w     policy_head.weight
    actor_critic/linear_5.b     value_head.bias
    actor_critic/linear_5.w     value_head.weight
    """
    def pickle_to_pytorch(params):
        """
        params  pickle params
        Returns PyTorch state dictionary
        """
        # order is important
        LAYERS = {
            "actor_critic/linear":   "fc.0",
            "actor_critic/linear_1": "fc.1",
            "actor_critic/linear_2": "fc.2",
            "actor_critic/linear_3": "fc.3",
            "actor_critic/linear_4": "policy_head",
            "actor_critic/linear_5": "value_head",
        }
        # order is important
        ATTRS = {
            "w":    "weight",
            "b":    "bias",
        }
        pt_params = OrderedDict()
        for src, tgt in LAYERS.items():
            for srck, tgtk in ATTRS.items():
                tk = f"{tgt}.{tgtk}"
                t = torch.from_numpy(np.array(params[src][srck])).clone()
                pt_params[tk] = t.permute(1, 0) if t.ndim == 2 else t
                
        return pt_params


    def print_pickle_params(params):
        print("\n==== pickle params ====", util.get_var_type_name(params))
        for layer in params:
            for k in params[layer]:
                t = params[layer][k]
                print(layer, k, util.get_var_type_name(t), t.shape)

    def print_pytorch_params(params):
        print("\n==== pytorch params ====", util.get_var_type_name(params))
        for k in params:
            t = params[k]
            print(k, util.get_var_type_name(t), t.shape)

    def load_pickle(initial_model_path):
        params = pickle.load(open(initial_model_path, "rb"))
        return pickle_to_pytorch(params)

    # load_model_from_file MAIN
    if not initial_model_path or not initial_model_path.strip():
        if model is None:
            model = models.ActorCritic().to(config["device"])
        print("Loaded ActorCritic model with random initial parameters")
    else:
        full_file_path = Path(initial_model_path)
        ext = full_file_path.suffix
        # param_file = full_file_path.name

        if (ext == ".pkl"):
            if model is None:
                kita_config = initialize_kita_pnn_rl_config()
                model = models.ActorCritic(
                    input_dim=kita_config["pnn_input_dim"],
                    hidden_dim=kita_config["pnn_hidden_dim"],
                    action_dim=kita_config["pnn_action_dim"], 
                    fc_count=kita_config["pnn_fc_count"], 
                    activation=kita_config["pnn_activation"],
                ).to(config["device"])
            print(f"Load ActorCritic Pickle model from {initial_model_path}")
            state_dict = load_pickle(initial_model_path)
        else:
            if model is None:
                model = models.ActorCritic().to(config["device"])
            print(f"Load ActorCritic PyTorch model from {initial_model_path}")
            state_dict = torch.load(initial_model_path, weights_only=True, map_location=config["device"])

        if confirm_param_changed:
            print("\n=== BEFORE LOAD ===")
            print("Weight:", model.fc1.weight.data)
            print("Bias:  ", model.fc1.bias.data)
            initial_weight = model.fc1.weight.clone()
            initial_bias = model.fc1.bias.clone()

        model.load_state_dict(state_dict)
        model.set_param_file(full_file_path)

        if confirm_param_changed:
            print("\n=== AFTER LOAD ===")
            print("Weight:", model.fc1.weight.data)
            print("Bias:  ", model.fc1.bias.data)
            weight_changed = not torch.equal(initial_weight, model.fc1.weight)
            bias_changed = not torch.equal(initial_bias, model.fc1.bias)
            print("\n=== VERIFICATION ===")
            print(f"Did weights change? {weight_changed}")
            print(f"Did bias change?    {bias_changed}")

    return model


def main():
    config = initialize_epnn_rl_config()

    print("==== PICKLE model-sl.pkl ====")
    pickle_model = load_pnn_model_from_file(config, KITA_RL_BEST, confirm_param_changed=True)
    print("\n=== LOADED MODEL ===")
    print("pickle_model", "model-sl.pkl", pickle_model)

    print("\n\n==== PyTorch initial_model_path ====")
    pytorch_model = load_pnn_model_from_file(config, config["initial_model_path"], confirm_param_changed=True)
    print("\n=== LOADED MODEL ===")
    print("initial_model_path", config["initial_model_path"], pytorch_model)

    print("\n\n==== PyTorch eval_opp_model_path ====")
    pytorch_model = load_pnn_model_from_file(config, config["eval_opp_model_path"], confirm_param_changed=True)
    print("\n=== LOADED MODEL ===")
    print("eval_opp_model_path", config["eval_opp_model_path"], pytorch_model)
#
# MAIN
#
# Usage: python sl.py arg1=val1 arg2=val2
#
if __name__ == "__main__":
    main()
