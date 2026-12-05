# graph.py
#
import matplotlib.pyplot as plt
import os
import pandas as pd
from pathlib import Path
#
from config import initialize_epnn_rl_config, initialize_enn_sl_config
import run
import util

def graph_file_name(config, file_name):
    fpath = os.path.join(config["log_path"], config["exp_name"], file_name)
    file_path = Path(fpath)
    # Create all missing parent directories safely
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return fpath

def sparse_data_to_continuous(original_data):
    """
    original_data is a list
    """
    full_data = pd.Series(original_data)
    df = pd.DataFrame({
        'continuous': full_data,
        'sparse': full_data.dropna()
    })
    df['sparse_connected'] = df['sparse'].interpolate(method='linear')
    return df['sparse_connected']

def plot_rl_training_history(config, loss_info, model_name="", file_name:str=None):
    epochs = range(1, len(loss_info) + 1)
    print("plot_rl_training_history", epochs)
    
    # Create the 1x3 grid. axs is now a numpy array: [ax0, ax1, ax2]
    # total plot area is 18 inch by 5 inch
    now = util.now_without_msec()

    fig, axs = plt.subplots(1, 4, figsize=(18, 5))
    exp_name = config["exp_name"]
    fig.suptitle(f"RL Training Metrics {model_name} {exp_name} {now}", fontsize=16)

    # Panel 1: Main Losses (Using index 0)
    axs[0].plot(epochs, [d['total_loss'] for d in loss_info], label='Total Loss', color='black')
    axs[0].plot(epochs, [d['value_loss'] for d in loss_info], label='Value Loss', color='orange')
    axs[0].plot(epochs, [d['actor_loss'] for d in loss_info], label='Actor Loss', color='green')
    axs[0].plot(epochs, [d['estimation_loss']/10. for d in loss_info], label='Estimation Loss/10', color='magenta')
    axs[0].plot(epochs, [d['entropy'] for d in loss_info], label='Entropy', color='blue')
    axs[0].set_title('Loss Components')
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    # Panel 2: Quality Metrics (Using index 1)
    if config["min_validation_score"] is not None:
        axs[1].plot(epochs, [d['validation_accuracy'] for d in loss_info], label='PNN Bid Accuracy', color='blue')
    axs[1].plot(epochs, [d['estimation_loss']/10. for d in loss_info], label='ENN Estimation Loss/10', color='magenta')
    axs[1].set_title('Accuracy')
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    # Panel 3: Stability (Using index 2)
    axs[2].plot(epochs, [d['approx_kl'] for d in loss_info], label='Approx KL', color='orange')
    axs[2].plot(epochs, [d['clipflacs'] for d in loss_info], label='Clip Flacs', color='magenta')
    axs[2].plot(epochs, [d['illegal_action_loss'] for d in loss_info], label='Illegal Action', color='red')
    axs[2].plot(epochs, [d['bid_pass_pct'] for d in loss_info], label='Bid Pass %', color='blue')
    # minibatch_acceptance is always 1
    # axs[2].plot(epochs, [d['minibatch_acceptance'] for d in loss_info], label='Minibatch Acceptance', color='magenta')
    # good_model_ratio is always 1
    # axs[2].plot(epochs, [d['good_model_ratio'] for d in loss_info], label='Good Model Ratio', color='Cyan')
    axs[2].set_title('Stability')
    axs[2].legend()
    axs[2].grid(True, alpha=0.3)


    # Panel 4: IMP changes
    axs[3].plot(epochs, [d['imp_opp_before_avg'] for d in loss_info], label='IMP Before Update', color='red')
    axs[3].plot(epochs, [d['imp_opp_after_avg'] for d in loss_info], label='IMP After Update', color='green')
    axs[3].plot(epochs, [d['imp_opp_delta'] for d in loss_info], label='IMP Change', color='blue')
    axs[3].plot(epochs, sparse_data_to_continuous([d['imp_fixed_opp_avg'] for d in loss_info]), 
                label='IMP Fixed Opponent', color='black')
    axs[3].set_title('IMP changes')
    axs[3].legend()
    axs[3].grid(True, alpha=0.3)

    plt.tight_layout()

    if file_name is None:
        plt.show(block=True)
    else:
        print("plot_rl_training_history save to file", file_name)
        plt.savefig(graph_file_name(config, file_name), bbox_inches="tight", dpi=300)
        plt.close() # Frees up memory


def plot_sl_training_history(config, loss_info, model_name="", file_name:str=None):
    epochs = range(1, len(loss_info) + 1)
    print("plot_sl_training_history", epochs)
    
    # Create the 1x2 grid. axs is now a numpy array: [ax0, ax1]
    # total plot area is 18 inch by 5 inch
    now = util.now_without_msec()

    fig, axs = plt.subplots(1, 2, figsize=(18, 5))
    exp_name = config["exp_name"]
    fig.suptitle(f"SL Training Metrics {model_name} {exp_name} {now}", fontsize=16)

    # Panel 1: Losses (Using index 0)
    axs[0].plot(epochs, [d['TargetLoss'] for d in loss_info], label='Target Loss', linestyle='--', color='blue')
    axs[0].plot(epochs, [d['TotalLoss'] for d in loss_info], label='Total Loss', marker='o', color='purple')
    axs[0].set_title('Loss')
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    # Panel 2: Accuracy (Using index 1)
    axs[1].plot(epochs, [d['Entropy'] for d in loss_info], label='Entropy', color='red')
    axs[1].plot(epochs, [d['Accuracy'] for d in loss_info], label='Accuracy', color='green')
    axs[1].plot(epochs, [d['H-Score'] for d in loss_info], label='H-Score', color='black')
    axs[1].set_title('Accuracy & Exploration')
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if file_name is None:
        plt.show(block=True)
    else:
        print("plot_sl_training_history save to file", file_name)
        plt.savefig(graph_file_name(config, file_name), bbox_inches="tight", dpi=300)
        plt.close() # Frees up memory
    
def plot_sl_accuracy(config, correct_cards_per_length, model_name="", title="", file_name:str=None):
    max_length = range(1, len(correct_cards_per_length) + 1)
    now = util.now_without_msec()

    fig, axs = plt.subplots(1, 2, figsize=(18, 5))
    exp_name = config["exp_name"]
    fig.suptitle(f"SL {title} Accuracy {model_name} {exp_name} {now}", fontsize=16)

    # Panel 1: Losses (Using index 0)
    axs[0].plot(max_length, correct_cards_per_length, label='# Correct Cards', linestyle='--', color='green')
    axs[0].set_title('Correct Cards')
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)
    axs[0].set_ylim(bottom=0)

    plt.tight_layout()

    if file_name is None:
        plt.show(block=True)
    else:
        print("plot_sl_accuracy save to file", file_name)
        plt.savefig(graph_file_name(config, file_name), bbox_inches="tight", dpi=300)
        plt.close() # Frees up memory

# unit test
if __name__ == "__main__":
    try:
        # RL
        if True:
            config = initialize_epnn_rl_config()
            trun = run.TrainingRun(config)
            history = trun.load_rl_training_history()
            if history is not None:
                print("graph_first_data_index", config["graph_first_data_index"])
                print("graph_last_data_index", config["graph_last_data_index"])
                # graph_start_data_index can be negative
                if config["graph_first_data_index"] is not None:
                    if config["graph_last_data_index"] is not None:
                        plot_rl_training_history(config, history["loss_info"][config["graph_first_data_index"]:config["graph_last_data_index"]])
                    else:
                        plot_rl_training_history(config, history["loss_info"][config["graph_first_data_index"]:])
                else:
                    if config["graph_last_data_index"] is not None:
                        plot_rl_training_history(config, history["loss_info"][:config["graph_last_data_index"]])
                    else:
                        plot_rl_training_history(config, history["loss_info"])
        # SL
        if False:
            config = initialize_enn_sl_config()
            trun = run.TrainingRun(config)
            history = trun.load_sl_training_history()
            if history is not None:
                print("graph_first_data_index", config["graph_first_data_index"])
                print("graph_last_data_index", config["graph_last_data_index"])
                # graph_start_data_index can be negative
                if config["graph_first_data_index"] is not None:
                    if config["graph_last_data_index"] is not None:
                        plot_sl_training_history(config, history["loss_info"][config["graph_first_data_index"]:config["graph_last_data_index"]])
                    else:
                        plot_sl_training_history(config, history["loss_info"][config["graph_first_data_index"]:])
                else:
                    if config["graph_last_data_index"] is not None:
                        plot_sl_training_history(config, history["loss_info"][:config["graph_last_data_index"]])
                    else:
                        plot_sl_training_history(config, history["loss_info"])

    except Exception as e:
        print("An exception occurred", e)
