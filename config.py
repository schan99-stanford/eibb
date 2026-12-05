from pydantic import BaseModel
from typing import Literal, Optional
from omegaconf import OmegaConf
import random
import math
#
import util

# From Kita BRL open source
KITA_RL_BEST = "./_kita_models/bridge_models/model-pretrained-rl-with-fsp.pkl"
KITA_SL_MODEL = "./_kita_models/bridge_models/model-sl.pkl"
# Our model immediately after SL before PPO training
BEST_SL_EPNN = "./_sl_epnn_log/epnn_0000_202611222035/epnn_sl_params/model-epnn-sl-00399999.pt"

DATASET_DIR = "../../dataset"
PGX_TRAIN_FILE = f"{DATASET_DIR}/dds_binary/dds_results_3M_R3000000.npy"
PGX_TEST_FILE = f"{DATASET_DIR}/dds_binary/dds_results_500K_R500000.npy"

class CommonConfig(BaseModel):
    """        
    log_path                        Path to the directory where training settings and trained models are saved.
    exp_name                        Name of the experiment.
    save_model_path                 Path to the directory where the trained model is saved.
    save_model                      Whether to save the trained model.
    random_seed                        Seed for the random number generator. Used to ensure reproducibility of the results.
    """
    exp_name: str = "exp_0000"
    save_model: bool = True
    config_file: str = "config.json"        # file name
    hash_random_seed: int = 38              # used to generate random weights for observation hashing

    # training history graphs
    graph_first_data_index: Optional[int] = None
    graph_last_data_index: Optional[int] = None
    resume_from_last_run: bool = False
    reproducible_test: bool = False     # exact same model and same data
    shuffle_data: bool = False          # We shuffle to "sample with replacement"
    double_check_state: bool = False                    # verify VectorizedBridgeBiddingState
    random_seed: int = 0
    data_path: str = f"{DATASET_DIR}/openspiel-data/bridge"    # full data set
    max_all_in_one_batch: int = 10000
    min_bid_length: int = 0 # or 1

    test_iterations: int = None
    eval_iterations: int = None

    # SL data
    data_file_name_train: str = "train.txt"
    data_file_name_test: str = "test.txt"
    data_file_name_valid: str = "valid.txt"

    # may override in SL subclass
    enn_hidden_dim: int = 1500              # neurons per layer
    enn_residual_block_count: int = 0 # 3         # number of blocks (each has 2 layers)
    enn_pos_weight: float = 3.0
    enn_pair_loss_margin: float = 1.0
    enn_lambda_rank: float = 0.5
    enn_activation: str = "relu"
    enn_dropout: float = 0.0
    enn_model_file: str = None               # must be None here
    enn_freeze_weights:bool = True           # Set to True and override in child class

    pnn_activation:str = "relu"
    pnn_hidden_dim:int = 1024
    pnn_fc_count:int = 3


# child class can override parent class
class RLConfig(CommonConfig):
    """
    Configuration settings for PPO (Proximal Policy Optimization) training, evaluation, and logging.

    Attributes:
        seed                            Seed for random number generation.
        lr                              Learning rate for Adam optimizer.
        num_envs                        Number of parallel environments for actor rollout.
        num_steps                       Number of steps per actor rollout.
        total_timesteps                 Total number of steps by the end of training.
        update_epochs                   Number of epochs for PPO update.
        minibatch_size                  Minibatch size.
        num_minibatches                 Number of minibatches per epoch.
        num_updates                     Number of parameter updates until training concludes.

        # dataset config
        dds_results_dir                 Path to the directory where dds_results are located.
        hash_size                       Hash size for dds_results.

        # eval config
        num_eval_envs                   Number of parallel environments for evaluation.
        eval_opp_activation             Activation function of the opponent during evaluation.
        eval_opp_model_type             Model type of the opponent during evaluation.
        eval_opp_model_path             Path to the baseline model prepared for evaluation.
        num_eval_step                   Interval for evaluation.

        # log config
        save_model                      Whether to save the trained model.
        save_model_interval             Interval for saving the trained model.
        log_path                        Path to the directory where training settings and trained models are saved.
        exp_name                        Name of the experiment.
        save_model_path                 Path to the directory where the trained model is saved.
        track                           Whether to track training with wandb.

        # actor config
        initial_model_path              Path to the initial model for the neural network.
        actor_activation                Activation function of the model being trained.
        actor_model_type                Model type being trained.

        # opposite config
        game_mode                       Game mode for bridge, "competitive" or "free-run".
        self_play                       Whether to engage in self-play.
        opp_activation                  Activation function of the opponent during training, same as actor_activation if self-play is used.
        opp_model_type                  Model type of the opponent during training, same as actor_model_type if self-play is used.
        opp_model_path                  Model path of the opponent during training, not needed if self-play is used.
        ratio_model_zoo                 Ratio from 0 to 1 for how often FSP is used in self-play.
        num_model_zoo                   Maximum number of past models used for FSP.
        threshold_model_zoo             Threshold for using a trained model in FSP, set to -24 to use all trained models.
        prioritized_fictitious          Whether to use the improved method PFSP.
        prior_t                         Softmax temperature parameter for sampling probability in PFSP.
        num_prioritized_envs            Number of boards to play for calculating priority in PFSP.

        # GAE config
        gamma                           Discount factor gamma.
        gae_lambda                      GAE lambda for advantage estimation.

        # loss config
        clip_eps                        Clipping epsilon for PPO.
        ent_coef                        Entropy coefficient for exploration.
        vf_coef                         Coefficient for value loss.

        # PPO code optimization
        value_clipping                  Whether to apply value clipping.
        global_gradient_clipping        Whether to apply global gradient clipping.
        anneal_lr                       Whether to anneal the learning rate.
        reward_scaling                  Whether to scale rewards.
        max_grad_norm                   Maximum norm for gradients.
        reward_scale                    Hyperparameter for normalizing rewards.

        # illegal action config
        illegal_action_l2norm_coef      Coefficient for L2 norm to suppress output for illegal actions.
    """

    seed: int = 0
    lr: float = 0.000001    # 1e-6
    num_envs: int = 8192
    num_steps: int = 32
    # total_timesteps: int = 2_621_440_000          # may be computed
    update_epochs: int = 10
    minibatch_size: int = 1024
    # num_minibatches: int = 128    # may be computed
    num_updates: int = 10000        # may be computed
    # dataset config
    # dds_results_dir: str = "dds_results"
    hash_size: int = 100_000
    # eval config
    num_eval_envs: int = 25000
    max_eval_boards: int = None                 # None to use every board
    eval_opp_activation: str = "relu"
    eval_opp_model_type: Literal["DeepMind", "FAIR"] = "DeepMind"
    eval_opp_model_path: str = KITA_RL_BEST                              # Pickle RL model from Kita (1.24 IMPs/b)
    num_eval_step: int = 10
    # log config
    save_model: bool = True
    save_model_interval: int = 1
    track: bool = True

    #
    actor_activation: str = "relu"
    actor_model_type: Literal["DeepMind", "FAIR"] = "DeepMind"
    # opposite config
    game_mode: Literal["competitive", "free-run"] = "competitive"
    self_play: bool = True
    opp_activation: str = "relu"
    opp_model_type: Literal["DeepMind", "FAIR"] = "DeepMind"
    opp_model_path: Optional[str] = None
    #
    ratio_model_zoo: float = 1.0    # 1.0 is FSP, 0.5 is PFSP
    num_model_zoo: int = 100_000
    threshold_model_zoo: float = -24
    prioritized_fictitious: bool = False
    prior_t: float = 0.1
    num_prioritized_envs: int = 100

    # GAE config
    gamma: float = 1                            # Kita: 1
    gae_lambda: float = 0.95                    # Kita: 0.95
    # loss config
    clip_eps: float = 0.2                       # Kita: 0.2
    ent_coef: float = 0.2                      # Kita: 0.001 * entropy
    vf_coef: float = 0.2                        # Kita: 0.5 * value_loss
    max_all_bid_pass_pct: float = None # 0.1           # aggressive bidding experiment
    bid_pass_coef: float = 0.0 # 0.5                  # kicks in only if limit is exceeded
    # these are new experiments
    illegal_action_l2norm_coef: float = 0       # illegal_action_l2norm_coef * illegal_action_loss
    estimation_coef: float = 0.2                # estimation_coef * estimation_loss

    # PPO code optimaization
    value_clipping: bool = True
    global_gradient_clipping: bool = True
    anneal_lr: bool = False
    reward_scaling: bool = False
    max_grad_norm: float = 0.5
    reward_scale: float = 7600


    # NEW

    # these files can be anywhere
    dds_train_file: str = PGX_TRAIN_FILE
    dds_eval_file: str = PGX_TEST_FILE
    #
    # training loop
    others_always_pass: bool = False                    # other 3 players always bid pass in roll_out
    save_loss_info_history_interval: int = 1            # save loss_info_history to file
    min_update_epochs: int = 1
    max_update_epochs: int = 10
    # new model stability
    stability_window_size: int = 10                     # check the last N iterations for model stability
    # stability_index range -> ratio_model_zoo range
    min_stability_index: float = 0.3
    max_stability_index: float = 0.8
    min_ratio_model_zoo: float = 0.2
    max_ratio_model_zoo: float = 0.5
    # new model quality for the zoo
    max_value_loss: float = 9.
    max_actor_loss: float = 5.0
    max_approx_kl: float = 3.0 # 2.0
    max_clipflacs: float = 0.5
    max_illegal_action_loss: float = 8.
    target_entropy: float = 0.5                        # None means no target entropy regularization
    min_reward_avg: Optional[float] = None              # do not check
    model_quality_fraction: Optional[float] = None
    max_instability_causes:  Optional[float] = 0.5      # out of 6: higher -> looser
    min_validation_score: Optional[float] = 0.1        # a model will be marked as bad if below this
    check_stability_index: bool = False
    eval_every: int = 100                               # training loop progress monitoring frequency
    num_monitor_envs: int = None                        # number of game boards for monitoring during training

    scheduler_step_size: int = 20
    scheduler_gamma: float = 0.5

    rl_training_graph_file_name: str = "rl_training.png"
    rl_accuracy_graph_file_name: str = "rl_accuracy.png"

class RLPnnConfig(RLConfig):
    log_path: str = "rl_pnn_log"
    exp_name: str = "pnn_0000"
    save_model_path: str = "pnn_rl_params"      # override parent class
    initial_model_path: str = None
    model_file_prefix: str = "model-pnn-rl-"
    rl_training_history_file: str = "rl_pnn_training_history_file.json"        # file name
    duplicate_rewards_file: str = "rl_pnn_duplicate_rewards.json"              # file name

class RLPnnKitaConfig(RLPnnConfig):
    pnn_activation:str = "relu"
    pnn_hidden_dim:int = 1024
    pnn_fc_count:int = 4
    pnn_input_dim:int=480
    pnn_action_dim:int=38
    pnn_activation:str="relu"

class RLEpnnConfig(RLConfig):
    log_path: str = "_rl_epnn_log"
    save_model_path: str = "epnn_rl_params"              # override parent class
    model_file_prefix: str = "model-epnn-rl-"
    rl_training_history_file: str = "rl_epnn_training_history_file.json"
    duplicate_rewards_file: str = "rl_epnn_duplicate_rewards.json"
    initial_model_path: str = BEST_SL_EPNN

def set_eval_every(config, steps):
    MIN_ITERATIONS = 4
    n = steps / MIN_ITERATIONS
    if n < 1:
        config["eval_every"] = 1
    elif n < config["eval_every"]:
        config["eval_every"] = n

def _initialize_rl_config(args):
    RL_CONFIG_LEVEL = 250        # None means use default
    print("RL configuration level", RL_CONFIG_LEVEL)

    config = vars(args).copy()
    random.seed(config["random_seed"])
    device = util.select_device()
    config["device"] = device
    print(f"Run on device {device}")

    match RL_CONFIG_LEVEL:
        case 1:
            config["data_path"] = f"{DATASET}/testcase_328138" 
            config["num_updates"] = 1
            config["num_envs"] = 8
            config["log_every"] = 1
            config["eval_every"] = 1
            config["test_iterations"] = 1
            config["eval_iterations"] = 1
            config["data_file_name_test"] = config["data_file_name_train"]
            config["data_file_name_valid"] = config["data_file_name_train"]
        case 2:
            config["data_path"] = f"{DATASET}/openspiel-100/bridge" 
            config["num_updates"] = 10
            config["num_envs"] = 32
            config["log_every"] = 1
            config["eval_every"] = 1
            config["test_iterations"] = 2
            config["eval_iterations"] = 2
            config["data_file_name_test"] = config["data_file_name_train"]
            config["data_file_name_valid"] = config["data_file_name_train"]
        case 3:
            # 3140 samples
            config["data_path"] = f"{DATASET}/openspiel-256/bridge"
            config["num_updates"] = 100
            config["num_envs"] = 128
            config["log_every"] = 1
            config["eval_every"] = 5
            config["test_iterations"] = 10
            config["eval_iterations"] = 10
        case 4:
            config["data_path"] = f"{DATASET}/openspiel-data/bridge" 
            config["num_updates"] = 1000
            config["num_envs"] = 512
            config["log_every"] = 10
            config["eval_every"] = 100
            config["test_iterations"] = 100
            config["eval_iterations"] = 100
        case 5:
            config["data_path"] = f"{DATASET}/openspiel-data/bridge"
            config["num_updates"] = 5000
            config["num_envs"] = 2048
            config["log_every"] = 100
            config["eval_every"] = 100
            config["test_iterations"] = 1000
            config["eval_iterations"] = 1000
        case "one":
            config["num_updates"] = 1
            config["log_every"] = 1
            config["eval_every"] = 1
        case "ten":
            config["num_updates"] = 10
            config["log_every"] = 1
            config["eval_every"] = 1
        case 250:
            config["num_updates"] = 250
            config["log_every"] = 10
            config["eval_every"] = 10
        case 500:
            config["num_updates"] = 500
            config["log_every"] = 10
            config["eval_every"] = 10
        case _:
            print("ignore RL_CONFIG_LEVEL", RL_CONFIG_LEVEL)

    if "iterations" in config:
        config["epoch_count"] = math.ceil(config["iterations"] / config["eval_every"])
        config["num_updates"] = config["epoch_count"]
    elif "num_updates" in config:
        config["iterations"] = config["num_updates"] * config["eval_every"]
        config["epoch_count"] = config["num_updates"]
    else:
        raise ValueError("Both iterations and num_updates are missing")

    config["batch_size"] = config["num_envs"]
    set_eval_every(config, config["num_updates"])

    if ("num_updates" not in config) or (config["num_updates"] is None):
        config["num_updates"] = (
            config["total_timesteps"] // config["num_steps"] // config["num_envs"]
        )
        print("calculated config num_updates", config["num_updates"])
    elif ("total_timesteps" not in config) or (config["total_timesteps"] is None):
        config["total_timesteps"] = config["num_updates"] * config["num_steps"] * config["num_envs"]
        print("calculated config total_timesteps", config["total_timesteps"])

    config["num_minibatches"] = max(1,
        config["num_envs"] * config["num_steps"] // config["minibatch_size"]
    )
    print("calculated config num_minibatches", config["num_minibatches"])

    # num_monitor_envs can be less than num_envs for performance reasons
    if config["num_monitor_envs"] is None:
        config["num_monitor_envs"] = config["num_envs"]
        print("calculated config num_monitor_envs", config["num_monitor_envs"])

    if config["enn_freeze_weights"]:
        config["estimation_coef"] = 0.0

    return config

def initialize_pnn_rl_config():
    args = RLPnnConfig(**OmegaConf.to_object(OmegaConf.from_cli()))
    return _initialize_rl_config(args)

def initialize_epnn_rl_config():
    args = RLEpnnConfig(**OmegaConf.to_object(OmegaConf.from_cli()))
    return _initialize_rl_config(args)

def initialize_kita_pnn_rl_config():
    args = RLPnnKitaConfig(**OmegaConf.to_object(OmegaConf.from_cli()))
    return _initialize_rl_config(args)

class SLConfig(CommonConfig):
    """Configuration settings for supervised learning processes.

    Attributes:
        iterations     Number of epochs, indicating how many times the model should learn from the entire training dataset.
        eval_every     Interval for evaluation and model saving.
        epoch_count    Number of epochs
        # epoch_count = math.ceil(iterations / eval_every)

        learning_rate  Learning rate for the Adam optimizer.
        batch_size     how many data each time it retrieves from data_loader

        entropy_coef   Coefficient for entropy regularization in the loss function.
        
        data_path      Path to the directory where the training dataset is located. Used to load the dataset for training.
        save_path      Path to the directory where the trained model will be saved. Specifies where the model checkpoints should be stored.

    """

    # epoch_count = math.ceil(iterations / eval_every)
    iterations: int = 400000    # total number of iterations
    eval_every: int = 10000     # how many iterations per epoch
    epoch_count: int = 40       # every epoch reset and reshuffle dataset
    log_every: int = 100
    learning_rate: float = 3e-4
    batch_size: int = 256  
    entropy_coef: float = 0.0
    save_path: str = "./models"
    sl_training_graph_file_name: str = "sl_training.png"
    sl_accuracy_graph_file_name: str = "sl_accuracy.png"


# child class can override parent class
class SLPnnConfig(SLConfig):
    """
    Configuration settings for PNN supervised learning processes.
    """
    model_file_prefix: str = "model-pnn-sl-"
    log_path: str = "sl_pnn_log"            # override parent class
    exp_name: str = "pnn_0000"
    save_model_path: str = "pnn_sl_params"  # override parent class
    sl_training_history_file: str = "pnn_sl_history.json"                   # file name
    sl_model_file: str = None               # Pickle SL model from Kita
    pnn_activation:str = "relu"
    pnn_hidden_dim:int = 1024
    pnn_validation_model_file:str = KITA_SL_MODEL


# child class can override parent class
class SLEnnConfig(SLConfig):
    """Configuration settings for ENN supervised learning processes.
    Attributes:
    """

    # These are new
    model_file_prefix: str = "model-enn-sl-"
    log_path: str = "_sl_enn_log"            # override parent class
    exp_name: str = "enn_0000"
    save_model_path: str = "enn_sl_params"  # override parent class
    sl_training_history_file: str = "enn_sl_history.json"                   # file name

    enn_hidden_dim: int = 1500              # neurons per layer
    enn_residual_block_count: int = 0 # 3         # number of blocks (each has 2 layers)
    enn_pos_weight: float = 3.0
    enn_pair_loss_margin: float = 1.0
    enn_lambda_rank: float = 0.5
    enn_activation: str = "relu"
    enn_dropout: float = 0.0

    # this has 1500 hidden:
    """
    trainable_params 799552 
    total_params 799552 
    EstimationNetwork(
        (input_layer): Sequential(
            (0): Linear(in_features=480, out_features=1500, bias=True)
            (1): ReLU()
        )
        (fc): ModuleList()
        (output_head): Linear(in_features=1500, out_features=52, bias=True)
        (sigmoid): Sigmoid()
    )
    """
    enn_model_file: str = "./sl_enn_log/enn_0000_202611092100_1500/enn_sl_params/model-enn-sl-00399999.pt"
    enn_validation_model_file:str = None

class SLEpnnConfig(SLConfig):
    """Configuration settings for EPNN supervised learning processes.
    Attributes:
    """

    # These are new
    model_file_prefix: str = "model-epnn-sl-"
    log_path: str = "_sl_epnn_log"            # override parent class
    exp_name: str = "epnn_0000"
    save_model_path: str = "epnn_sl_params"  # override parent class
    sl_training_history_file: str = "epnn_sl_history.json"                   # file name
    pnn_fc_count:int = 3                    # override the PNN default of 4
    enn_freeze_weights:bool = True
    epnn_validation_model_file:str = BEST_SL_EPNN

def initialize_sl_config(arg1, arg2:SLConfig=None, arg3:SLConfig=None):
    SL_CONFIG_LEVEL = None # None means use default
    print("SL configuration level", SL_CONFIG_LEVEL)

    if arg2 is None:
        config = vars(arg1).copy()
    elif arg3 is None:
        config = (vars(arg1) | vars(arg2)).copy()
    else:
        config = (vars(arg1) | vars(arg2) | vars(arg3)).copy()

    random.seed(config["random_seed"])
    device = util.select_device()
    config["device"] = device
    print(f"Run on device {device}")
    set_eval_every(config, config["iterations"])

    match SL_CONFIG_LEVEL:
        case 1:
            # config["data_path"] = f"{DATASET}/openspiel-1/bridge" 
            # config["data_path"] = f"{DATASET}/testcase_211" 
            # config["data_path"] = f"{DATASET}/testcase_9331" 
            config["data_path"] = f"{DATASET}/testcase_328138" 
            config["iterations"] = 1
            config["batch_size"] = 1
            config["log_every"] = 1
            config["eval_every"] = 1
            config["test_iterations"] = 1
            config["eval_iterations"] = 1
            config["data_file_name_test"] = config["data_file_name_train"]
            config["data_file_name_valid"] = config["data_file_name_train"]
        case 2:
            config["data_path"] = f"{DATASET}/openspiel-2/bridge" 
            config["iterations"] = 4
            config["batch_size"] = 2
            config["log_every"] = 1
            config["eval_every"] = 1
            config["test_iterations"] = 2
            config["eval_iterations"] = 2
            config["data_file_name_test"] = config["data_file_name_train"]
            config["data_file_name_valid"] = config["data_file_name_train"]
        case 3:
            # 3140 samples
            config["data_path"] = f"{DATASET}/openspiel-256/bridge"
            config["iterations"] = 256
            config["batch_size"] = 8
            config["log_every"] = 1
            config["eval_every"] = 5
            config["test_iterations"] = 64
            config["eval_iterations"] = 64
            config["data_file_name_test"] = config["data_file_name_train"]
            config["data_file_name_valid"] = config["data_file_name_train"]
        case 4:
            config["data_path"] = f"{DATASET}/openspiel-data/bridge" 
            config["iterations"] = 1000
            config["log_every"] = 10
            config["eval_every"] = 100
            config["test_iterations"] = 100
            config["eval_iterations"] = 100
        case 5:
            config["data_path"] = f"{DATASET}/openspiel-data/bridge"
            config["iterations"] = 10000
            config["log_every"] = 20
            config["eval_every"] = 100
        case 6:
            config["epoch_count"] = config["epoch_count"]//2            
        case _:
            print("ignore SL_CONFIG_LEVEL", SL_CONFIG_LEVEL)

    config["epoch_count"] = math.ceil(config["iterations"] / config["eval_every"])
    return config

def initialize_pnn_sl_config():
    return initialize_sl_config(
        SLPnnConfig(**OmegaConf.to_object(OmegaConf.from_cli()))
    )

def initialize_enn_sl_config():
    return initialize_sl_config(
        SLEnnConfig(**OmegaConf.to_object(OmegaConf.from_cli()))
    )

def initialize_epnn_sl_config():
    # PNN overwrites ENN config of same name
    return initialize_sl_config(
        SLEnnConfig(**OmegaConf.to_object(OmegaConf.from_cli())),
        SLPnnConfig(**OmegaConf.to_object(OmegaConf.from_cli())),
        SLEpnnConfig(**OmegaConf.to_object(OmegaConf.from_cli())),
    )
