# sl.py
# See https://github.com/harukaki/brl/blob/main/sl.py
#
"""
Key Analysis of the Logic:

    Delimiter Logic: 
        The script explicitly looks for the 52 52 52 sequence to identify the end of the auction. 
        It processes only the integers between the 52nd index (start of auction) and this terminator,
          effectively ignoring the trailing 52-integer result block.
    Feature Mapping:
        It uses the 480-bit standard where card information is placed at the end of the vector (indices 428–479) 
        and bidding history is encoded in 4-bit blocks representing the four players.
    Action Space: 
        It maps the text-file actions (which are Action + 52) back to the 0–37 range 
        used by the PolicyNet output layer and Pgx environment.
    SAYC Context: 
        While it trains on WBridge5 logs, the sources note that these logs follow the SAYC system, 
        meaning this script produces a model that imitates SAYC conventions
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import signal
import math
#
from config import initialize_pnn_sl_config, initialize_enn_sl_config, initialize_epnn_sl_config
import game
import models
import data_loader
import run
import graph
import util

# global variable
running = True

def handle_shutdown_signal(signum, frame):
    global running
    running = False
    print(f"\n[!] Received signal {signum}. Set running to {running}.  Stopping after this iteration.")

# Register both SIGTERM (kill command) and SIGINT (Ctrl+C)
signal.signal(signal.SIGTERM, handle_shutdown_signal)       # kill 12345 or Ctrl + C
signal.signal(signal.SIGINT, handle_shutdown_signal)        # kill -2 12345 or Ctrl + \

def format_row_of_floats(row):
    return " ".join("-inf" if val < -100 else f"{val:.3f}" for val in row.tolist())

def next_from_iterator(data_iter, device):
    # items should be a tuple of tensors
    items = next(data_iter)
    return_items = []
    for index, t in enumerate(items):
        if (torch.is_tensor(t)):
            return_items.append(t.to(device))
        else:
            print('cannot move to device', index, t)
            return_items.append(t)
    return tuple(return_items)

def save_model(model, trun, step=None):
    if step is None:
        return trun.save_model(model, util.now_mdHM())
    else:
        return trun.save_model(model, step)

def set_up_training(config, trun, learner_model) -> tuple[int, list]:
    """
    Returns the first iteration number, loss_info_history, reward_avg_list
    learner_model   May be loaded wih the latest model from the previous run
    """
    loss_info_history = []

    if config["resume_from_last_run"]:
        print("!!!! resume_from_last_run")
        latest_model_index, latest_model_file = trun.get_last_model_index()
        print("latest_model_index", latest_model_index)
        print("latest_model_file", latest_model_file)
        if (latest_model_index is not None) and (latest_model_file is not None):
            # load last model from zoo to learner
            trun.load_model(latest_model_file, learner_model)
            history = trun.load_sl_training_history()
            if history is not None:
                loss_info_history = history["loss_info"]
                print("restored training history length", len(loss_info_history))
            return latest_model_index, loss_info_history

    # not resume from last run: delete old model zoo files
    count = trun.clear_model_zoo()
    print("model zoo cleared count", count)
    return 0, loss_info_history

def new_model_pnn(config):
    return models.ActorCritic(reproducible_test=config["reproducible_test"]).to(config["device"])

def new_model_enn(config):
    print("new_model_enn", config["enn_hidden_dim"], config["enn_residual_block_count"])
    return models.EstimationNetwork(
        hidden_dim=config["enn_hidden_dim"],
        residual_block_count=config["enn_residual_block_count"],
        activation=config["enn_activation"],
        dropout=config["enn_dropout"],
        reproducible_test=config["reproducible_test"],
    ).to(config["device"])

def new_model_epnn(config):
    print("new_model_epnn", config["enn_hidden_dim"], config["enn_residual_block_count"], 
          config["pnn_fc_count"], config["enn_model_file"])
    return models.EnnPnn(
        enn_activation=config["enn_activation"],
        enn_block_count=config["enn_residual_block_count"],
        enn_dropout=config["enn_dropout"],
        enn_hidden_dim=config["enn_hidden_dim"],
        enn_model_file=config["enn_model_file"],
        enn_freeze_weights=config["enn_freeze_weights"],
        pnn_activation=config["pnn_activation"],
        pnn_fc_count=config["pnn_fc_count"],
        pnn_hidden_dim=config["pnn_hidden_dim"],
        reproducible_test=config["reproducible_test"],
    ).to(config["device"])

def enn_post_validation(config, model_file_list):
    """
    This is for ENN
    """

    def diagnose_negative_class_optimization(model, val_loader, model_file_path, config):
        device = config["device"]
        model.eval()
        bce_none = nn.BCEWithLogitsLoss(reduction='none')

        total_pos_loss = 0.0
        total_neg_loss = 0.0
        total_pos_prob = 0.0
        total_neg_prob = 0.0
        total_batch_size = 0
        total_iterations = 0
        max_iter = config["eval_iterations"]
        with torch.no_grad():
            while True:
                try:
                    obs, act, legal_actions, target_cards, history_len = next_from_iterator(val_loader, device)
                    # logits, value, partner-card-probabilities
                    logits, _, _ = model(obs)
                    probs = torch.sigmoid(logits)

                    # Compute elementwise loss matrix (batch_size, 52)
                    loss_matrix = bce_none(logits, target_cards.float())

                    pos_mask = target_cards.bool()
                    neg_mask = ~pos_mask

                    # Separate positive and negative losses
                    pos_loss = (loss_matrix * pos_mask.float()).sum(dim=-1).mean().item()
                    neg_loss = (loss_matrix * neg_mask.float()).sum(dim=-1).mean().item()

                    # Separate predicted probabilities
                    mean_pos_p = probs[pos_mask].mean().item()
                    mean_neg_p = probs[neg_mask].mean().item()

                    batch_size = obs.size(0)
                    # print("batch_size", batch_size)

                    total_pos_loss += pos_loss * batch_size
                    total_neg_loss += neg_loss * batch_size
                    total_pos_prob += mean_pos_p * batch_size
                    total_neg_prob += mean_neg_p * batch_size
                    total_batch_size += batch_size
                    total_iterations += obs.shape[0]

                    if (max_iter is not None) and (total_iterations > max_iter):
                        break
                except StopIteration:
                    # Loop automatically ends when the dataset runs out of data
                    print(f"diagnose_negative_class_optimization: Dataset is exhausted after {total_iterations}")
                    break

        avg_pos_loss = total_pos_loss / total_batch_size
        avg_neg_loss = total_neg_loss / total_batch_size
        avg_pos_p = total_pos_prob / total_batch_size
        avg_neg_p = total_neg_prob / total_batch_size

        print(f"==== ENN Loss Breakdown {model_file_path} ====")
        print(f"Total BCE Loss: {avg_pos_loss + avg_neg_loss:.4f} | " \
            f"Pos BCE Loss: {avg_pos_loss:.4f} | " \
            f"Neg BCE Loss: {avg_neg_loss:.4f} | " \
            f"Mean Pos Prob: {avg_pos_p:.4f} | " \
            f"Mean Neg Prob:  {avg_neg_p:.4f} | " \
            f"Loss Ratio (Neg/Pos): {avg_neg_loss / avg_pos_loss:.2f}")

    # enn_post_validation MAIN
    #
    # compare_negative_class_optimization
    #
    model = new_model_enn(config)
    for model_file_path in model_file_list:
        if model_file_path is not None:
            print("model_file_path", model_file_path)
            state_dict = torch.load(model_file_path, weights_only=True, map_location=config["device"])
            model.load_state_dict(state_dict)
            model.set_param_file(model_file_path)
            model.to(config["device"])
            valid_data_iter, valid_data = data_loader.load_data_iterator(config["data_file_name_valid"], config, is_training=False)
            diagnose_negative_class_optimization(model, valid_data_iter, model_file_path, config)

def epnn_post_validation(config, model_file_list):
    print("epnn_post_validation is empty")

def check_gradient(step, model, logits):
    # Check if gradients are actually flowing to your weights
    has_gradients = model.has_gradient()
    if not has_gradients:
        print("ERROR: No gradients are flowing! Your model parameters are not being updated.")
        print(f"logits Min/Max: {logits.min().item():.4f} / {logits.max().item():.4f}")

def check_gradient_and_active(step, model, logits):
    check_gradient(step, model, logits)
    norms = model.compute_submodule_norms()
    if norms["enn_norm"] > 0:
        print("check_gradient_and_active: enn_norm", norms["enn_norm"], "pnn_norm", norms["pnn_norm"])

def train(config, model, loss_func, eval_func, validate_func=None, post_validation_func=None, gradient_check_func=check_gradient):
    def to_float(t):
        if (torch.is_tensor(t)):
            return t.item()
        else:
            return t

    # train MAIN
    model.print_model_details("train")
    trun = run.TrainingRun(config)
    # save config to file for debugging
    trun.save_config()
    device = config["device"]

    # Load OpenSpiel datasets
    train_data_iter, train_data_loader = data_loader.load_data_iterator(config["data_file_name_train"], config, is_training=True)
    test_data_iter, test_data_loader = data_loader.load_data_iterator(config["data_file_name_test"], config, is_training=False)

    # create model and optimizer
    model = model.to(device)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config["learning_rate"])

    # continue or start from scratch
    first_iteration, loss_info_history = set_up_training(config, trun, model)
    if len(loss_info_history) > 0:
        last_record = loss_info_history[-1]
        epoch = last_record["Epoch"]
        running_total_loss = sum(item['TotalLoss'] for item in loss_info_history)
        running_target_loss = sum(item['TargetLoss'] for item in loss_info_history)
        running_entropy = sum(item['Entropy'] for item in loss_info_history)
        train_data_count = last_record["TrainData"]
        num_batches = last_record["Batches"]
    else:
        epoch = 0
        # reset statistics
        running_total_loss = 0.
        running_target_loss = 0.
        running_entropy = 0.
        train_data_count = 0
        num_batches = 0

    first_model_file = None
    last_model_file = None
    last_iteration = first_iteration + config["iterations"]
    abort_step = None
    model_file_path = None
    iteration_time_1 = util.get_perf_time()
    log_every_time_1 = iteration_time_1
    epoch_time_1 = iteration_time_1
    print("first_iteration", first_iteration, "last_iteration", last_iteration)
    for step in range(first_iteration, last_iteration):
        # load next batch of data: obs = [batch_size, 480]
        obs, act, legal_actions, partner_hand, _ = next_from_iterator(train_data_iter, device)

        # train on batch of data
        optimizer.zero_grad()
        model.train()
        # logits, value, partner-card-probabilities
        logits, value, pcp = model(obs, None)
        total_loss, target_loss, entropy = loss_func(config, logits, legal_actions, act, partner_hand, config["entropy_coef"])
        total_loss.backward()
        gradient_check_func(step, model, logits)
        optimizer.step()

        # collect training metrics
        running_total_loss += to_float(total_loss)
        running_target_loss += to_float(target_loss)
        running_entropy += to_float(entropy)
        num_batches += 1
        train_data_count += obs.shape[0]
        if (1 + step) % config["log_every"] == 0:
            log_time_2 = util.get_perf_time()
            time_per_step = (log_time_2 - log_every_time_1)/(1 + step)
            print("log_every", util.now_without_msec(), "step", 1+step, "epoch", epoch, "Batches", num_batches, 
                  "TrainData", train_data_count, "total_loss", f"{to_float(total_loss):.4f}", 
                  "target_loss", f"{to_float(target_loss):.4f}", 
                  "entropy", f"{to_float(entropy):.4f}", "time/step", f"{time_per_step:.4f}")

        # Periodically evaluate classification accuracy on the test set
        if (1 + step) % config["eval_every"] == 0:
            epoch += 1
            log_time_1 = epoch_time_1
            test_data_iter = data_loader.reload_data_iterator(test_data_loader)
            log_time_1 = util.log_time("load test data", epoch, log_time_1)
            test_accuracy, h_score, test_data_count, accuracy_per_hand, history_len = eval_func(
                config, model, test_data_iter, max_iter=config["test_iterations"])
            log_time_1 = util.log_time("eval test data", epoch, log_time_1)
            accuracy_per_length = util.scatter_count(history_len, accuracy_per_hand, config)

            # epoch averages
            avg_total_loss = running_total_loss / num_batches
            avg_target_loss = running_target_loss / num_batches
            avg_entropy = running_entropy / num_batches
            loss_info = {
                "Epoch": epoch,
                "Batches": num_batches,
                "TrainData": train_data_count,
                "TestData": test_data_count,
                "Accuracy": test_accuracy,
                "TotalLoss": avg_total_loss,
                "TargetLoss": avg_target_loss,
                "Entropy": avg_entropy,
                "H-Score": h_score,
            }
            loss_info_history.append(loss_info)
            epoch_count = config["epoch_count"]
            epoch_time_2 = util.log_time("Epoch", epoch, epoch_time_1)
            epoch_time = epoch_time_2 - epoch_time_1
            epoch_time_1 = epoch_time_2
            now = util.now_without_msec()
            t = now.strftime("%Y-%m-%d %H:%M:%S")
            print(f"Epoch {epoch}/{epoch_count} | "
                f"Batches: {num_batches} | "
                f"TrainData: {train_data_count} | "
                f"TestData: {test_data_count} | "
                f"Accuracy: {test_accuracy*100:.2f}% | "
                f"TotalLoss: {avg_total_loss:.4f} | "
                f"TargetLoss: {avg_target_loss:.4f} | "
                f"Entropy: {avg_entropy:.4f} | "
                f"H-Score: {h_score:.4f} | "
                f"Epoch Time: {epoch_time:.4f} | "
                f"Time: {t} | "
            )
            mean_accuracy_per_length = accuracy_per_length.mean().item()
            print(f"accuracy_per_length ({mean_accuracy_per_length:.4f})", ", ".join(f"{x:.4f}" for x in accuracy_per_length))

            # save loss_info_history snapshot to file so we can view progress before the end
            print("loss_info_history", len(loss_info_history))
            trun.save_sl_training_history(loss_info_history)

            # Save the SL-pretrained baseline every time we eval
            log_time_1 = epoch_time_1
            model_file_path = save_model(model, trun, step)
            print(f"SL model file saved after {step} steps", model_file_path)
            log_time_1 = util.log_time("save model", epoch, log_time_1)

            if first_model_file is None:
                first_model_file = model_file_path
            last_model_file = model_file_path

            # reset statistics after every eval
            running_total_loss = 0.
            running_target_loss = 0.
            running_entropy = 0.
            train_data_count = 0
            num_batches = 0
            # reset the dataset
            train_data_iter = data_loader.reload_data_iterator(train_data_loader)
            log_time_1 = util.log_time("load train data iterator", epoch, log_time_1)

        # print after every iteration
        # iteration_time_1 = util.log_time("iteration", step, iteration_time_1)

        # check if the user has killed the process
        if not running:
            print("!!!! Caught termination signal", step)
            abort_step = step
            break
        # end-of-iteration loop

    # Save the SL-pretrained baseline
    # Note that it may be aborted so step is not always last_iteration
    epoch_time_1 = util.log_time("end of training loop", epoch, epoch_time_1)
    if abort_step is not None:
        model_file_path = save_model(model, trun, abort_step)
        trun.save_sl_training_history(loss_info_history)
        print(f"Final SL model file saved after {step} steps", model_file_path)
        epoch_time_1 = util.log_time("final model saved", epoch, epoch_time_1)

    if validate_func is not None:
        validate_func(config, trun=trun, model=model, model_file=model_file_path)
        epoch_time_1 = util.log_time("final validation", epoch, epoch_time_1)

    if post_validation_func is not None:
        post_validation_func(config, [first_model_file, last_model_file])
        epoch_time_1 = util.log_time("final post-validation", epoch, epoch_time_1)
        
    print("loss_info_history", len(loss_info_history))
    graph.plot_sl_training_history(config, loss_info_history, file_name=config["sl_training_graph_file_name"])

def eval_model_pnn(config, model, data_iter, max_iter=None):
    """
    Run model inference on the data
    return test_accuracy, test_data_count
    """
    device = config["device"]
    model.eval()
    total_correct_count, total_data_count = 0, 0
    cum_correct_per_hand = torch.empty(0, dtype=torch.int64, device=config["device"])
    cum_history_len = torch.empty(0, dtype=torch.int64, device=config["device"])
    cum_iterations = 0
    with torch.no_grad():
        while True:
            try:
                obs, act, legal_actions, partner_hand, history_len = next_from_iterator(data_iter, device)
                # logits, value, partner-card-probabilities
                masked_logits, value, pcp = model(obs, legal_actions)
                predicted = torch.argmax(masked_logits, dim=1)
                correct_per_hand = (predicted == act)
                total_correct_count += correct_per_hand.sum().item()
                total_data_count += act.size(0)
                if (max_iter is not None) and (cum_iterations > max_iter):
                    print(f"eval_model_pnn: stop after max_iter {max_iter}")
                    break
                cum_iterations += 1
                cum_correct_per_hand = torch.cat((cum_correct_per_hand, correct_per_hand), dim=0)
                cum_history_len = torch.cat((cum_history_len, history_len), dim=0)
            except StopIteration:
                # Loop automatically ends when the dataset runs out of data
                print(f"eval_model_pnn: Dataset is exhausted after {cum_iterations}")
                break

        # epoch averages
        test_accuracy = total_correct_count / total_data_count
        h_score = 0. # not useful metric
        return test_accuracy, h_score, total_data_count, cum_correct_per_hand, cum_history_len

def eval_model_enn(config, model, data_iter, max_iter=None):
    """
    Run model inference on the data
    return test_accuracy, test_data_count
    """

    device = config["device"]
    model.eval()
    cum_correct_count = 0
    cum_exact_matches = torch.empty(0, device=device)
    cum_precision_per_hand = torch.empty(0, device=device)
    cum_hamming_score_per_hand = torch.empty(0, device=device) 
    cum_history_len = torch.empty(0, dtype=torch.long, device=device)
    cum_iterations = 0
    with torch.no_grad():
        while True:
            try:
                obs, act, legal_actions, partner_hand, history_len = next_from_iterator(data_iter, device)
                # obs: [batch_size, 480]
                # act: [batch_size]
                # legal_actions: [batch_size, 38]
                # partner_hand: [batch_size, 52]
                # history_len: [batch_size]

                # logits, value, partner-card-probabilities
                logits, value, pcp = model(obs, legal_actions)   # [batch_size, 52]
                # batch_size = logits.size(0)     # scalar

                # Get indices of the top 13 highest predicted probabilities per sample
                own_hand = obs[:, 428:480].bool()
                logits_masked = logits.clone()
                logits_masked.masked_fill_(own_hand, -1e9)
                _, top13_indices = torch.topk(logits_masked, k=13, dim=-1)  # [batch_size, 13]

                # Create a binary mask for the top 13 predicted cards
                predicted = torch.zeros_like(logits)
                predicted.scatter_(dim=1, index=top13_indices, src=torch.ones_like(predicted))  # [batch_size, 52]

                # check equal as integer, not as float
                match = (predicted.long() == partner_hand)      # [batch_size, 52]
            
                # set to 1 only for the 13 partner's cards
                partner_match = match * partner_hand            # [batch_size, 52]
                # match_per_hand = torch.sum(partner_match, dim=0)
                correct_count = partner_match.sum().item()          # scalar

                correct_cards_per_hand = (predicted * partner_hand).sum(dim=1)  # [batch_size]
                precision_per_hand = correct_cards_per_hand / 13.0              # [batch_size]
                exact_matches = (correct_cards_per_hand == 13).float()          # [batch_size]

                hamming_score_per_hand = util.calculate_hamming_score_per_hand(logits, partner_hand, threshold=0.0) # [batch_size]

                # accumulate
                cum_correct_count = cum_correct_count + correct_count
                cum_exact_matches = torch.cat((cum_exact_matches, exact_matches), dim=0)
                cum_precision_per_hand = torch.cat((cum_precision_per_hand, precision_per_hand), dim=0)
                cum_hamming_score_per_hand = torch.cat((cum_hamming_score_per_hand, hamming_score_per_hand), dim=0)
                cum_history_len = torch.cat((cum_history_len, history_len), dim=0)
                cum_iterations += obs.shape[0]
                if (max_iter is not None) and (cum_iterations >= max_iter):
                    print(f"eval_model_enn: stop after max_iter {max_iter}")
                    break
            except StopIteration:
                # Loop automatically ends when the dataset runs out of data
                print(f"eval_model_enn: Dataset is exhausted after {cum_iterations}")
                break

    # averages
    avg_top13_precision = cum_precision_per_hand.mean().item()
    avg_exact_match = cum_exact_matches.mean().item()
    test_accuracy = cum_correct_count / (cum_iterations*13)
    avg_hamming_score = cum_hamming_score_per_hand.mean().item()

    return avg_top13_precision, avg_hamming_score, cum_iterations, cum_precision_per_hand, cum_history_len

def eval_model_epnn(config, model, data_iter, max_iter=None):
    """
    Run model inference on the data
    return test_accuracy, test_data_count
    """
    return eval_model_pnn(config, model, data_iter, max_iter=max_iter)

def loss_pnn(config, logits, legal_actions, act, partner_hand, entropy_coef):
    """
    Refined PyTorch port of Kita's JAX loss function using F.cross_entropy.
    
    inputs: (batch_size, 480) binary observation tensors [1, 2]
    targets: (batch_size,) integer indices of expert actions (0-37) [3]
    legal_actions: (batch_size, 38) mask where 1=legal, 0=illegal
    partner_hand: ignore
    """

    def check_inf_target_loss(logits, targets, target_loss):
        if not torch.isinf(target_loss):
            return
        
        print("check_culprit")
        print("target_loss value:", target_loss.item(), math.isinf(target_loss.item()))
        print("Max logit value:", logits.max().item())
        print("Min logit value:", logits.min().item())

        try:
            loss_f32 = F.cross_entropy(logits.float(), targets.long()) / game.NUM_ACTIONS
            print(f"masked_logits Loss forced to Float32: {loss_f32.item()}")
        except Exception as e:
            print(f"Float32 masked_logits calculation failed with: {e}")

        # Find which specific row in the batch is causing 'inf'
        found = False
        for i in range(logits.size(0)):
            single_loss = F.cross_entropy(logits[i:i+1], targets[i:i+1].long())
            if torch.isinf(single_loss):
                found = True
                print(f"\nRow {i} caused inf loss!")
                print(f"Target index: {targets[i].item()}")
                print(f"Logit at target index: {logits[i, targets[i]].item()}")
                print(f"Max logit in this row: {logits[i].max().item()}")

        if not found:
            # Get the individual loss vector without averaging
            losses = F.cross_entropy(logits, targets.long(), reduction='none')

            print("--- BATCH LOSS METRICS ---")
            print(f"Batch mean loss: {losses.mean().item()}")
            print(f"Max individual loss value: {losses.max().item()}")
            print(f"Min individual loss value: {losses.min().item()}")

            # Check for hidden infinity or extreme spikes in logits
            print("\n--- LOGIT ANOMALIES ---")
            print(f"Are there any NaNs in logits?: {torch.isnan(logits).any().item()}")
            print(f"Are there any +Infs in logits?: {(logits == float('inf')).any().item()}")
            print(f"Are there any -Infs in logits?: {(logits == float('-inf')).any().item()}")

            # Find the exact row with the largest exploding value
            max_loss_idx = torch.argmax(losses).item()
            print(f"\n--- HIGHEST LOSS ROW DETAIL (Row {max_loss_idx}) ---")
            print(f"Target index: {targets[max_loss_idx].item()}")
            print(f"Loss value for this row: {losses[max_loss_idx].item()}")
            print("Logits for this row:", format_row_of_floats(logits[max_loss_idx]))

            # Check if any row in the batch has been entirely filled with -inf
            fully_masked_rows = (logits == float('-inf')).all(dim=1)
            if fully_masked_rows.any():
                invalid_indices = torch.where(fully_masked_rows)[0].tolist()
                print(f"Found {len(invalid_indices)} row(s) completely filled with -inf at indices: {invalid_indices}")

    # loss_pnn MAIN

    # Categorical handles the -inf values internally to ensure entropy is only calculated over legal actions.
    # This replaces:
    # masked_logits = logits + jnp.finfo(np.float64).min * (~legal_actions) 
    INVALID_MASK = torch.finfo(logits.dtype).min
    masked_logits = logits.masked_fill(legal_actions == False, INVALID_MASK)

    # Target Loss is computed from logits (unmasked)
    # This replaces: 
    # log_probs = jax.nn.log_softmax(logits)
    # target_loss = -jnp.mean(one_hot(targets, NUM_ACTIONS) * log_probs)
    #
    # NOTE: this is changed to calculate target_loss from masked_logits instead of logits
    targets = act.long()
    if targets.min() < 0:
        print("before cross_entropy target", targets.min(), targets.max(), targets)
        print("before cross_entropy masked_logits", masked_logits.shape)
        for row in masked_logits:
            print(" ".join("-inf" if val < -100 else f"{val:.4f}" for val in row.tolist()))
    target_loss = F.cross_entropy(masked_logits, targets) / game.NUM_ACTIONS
    # print("loss_pnn.target_loss", target_loss)
    check_inf_target_loss(masked_logits, act, target_loss)

    # This replaces:
    # masked_pi = distrax.Categorical(masked_logits)
    # entropy = masked_pi.entropy().mean()
    #
    masked_pi = Categorical(logits=masked_logits)
    entropy = masked_pi.entropy().mean()

    # Standard baseline logic: total_loss = target_loss - coef * entropy
    total_loss = target_loss - (entropy_coef * entropy)
    return total_loss, target_loss, entropy

def loss_enn(config, logits, legal_actions, act, partner_hand, entropy_coef):
    """
    logits: (batch_size, 52) raw un-sigmoid'd linear outputs
    targets: (batch_size, 52) binary tensor (1 for partner's 13 cards, 0 otherwise)
    """

    def calc_bce_loss():
        # masked_logits = logits * partner_hand 
        # bce_loss_matrix = bce_criterion(masked_logits, partner_hand.float())
        pos_weight = torch.tensor([config["enn_pos_weight"]] * logits.shape[1], device=config["device"])
        bce_criterion = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight)
        bce_loss_matrix = bce_criterion(logits, partner_hand.float())
        # Sum across 52 cards, average over batch -> shape: scalar
        bce_loss = bce_loss_matrix.sum(dim=-1).mean()
        return bce_loss

    def calc_target_loss(bce_loss):
        return bce_loss

    # Vectorized Pairwise Ranking Loss
    def calc_ranking_loss():
        # pair_loss_margin = 1.0
        # lambda_rank = 0.5

        # logits.unsqueeze(1) is (batch_size, 1, 52)
        # logits.unsqueeze(2) is (batch_size, 52, 1)
        # Pairwise logit differences: diffs[b, i, j] = logits[b, i] - logits[b, j]
        diffs = logits.unsqueeze(2) - logits.unsqueeze(1)  # shape: (batch_size, 52, 52)

        # Mask for valid pairs: i must be positive (1), j must be negative (0)
        pos_mask = partner_hand.bool()                        
        # pos_mask: (batch_size, 52) with 13 True per batch
        neg_mask = ~pos_mask                                  
        # neg_mask: (batch_size, 52) with 39 True per batch
        pair_mask = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)  
        # pair_mask: (batch_size, 52, 52) with 507(=13*39) True

        # Compute hinge loss for pairs: max(0, margin - (s_i - s_j))
        margin_violations = torch.clamp(config["enn_pair_loss_margin"] - diffs, min=0.0)

        # Mean loss across active positive-negative pairs
        ranking_loss = (margin_violations * pair_mask.float()).sum() / pair_mask.sum().clamp(min=1)
        return ranking_loss

    def calc_bits_per_card(target_loss):
        return target_loss / 0.693147 

    def calc_info_gained(bits_per_card):
        prior_loss = 0.562335  # Constant prior loss for 13/52 = 0.25
        info_gained_pct = max(0.0, (1.0 - (bits_per_card / prior_loss)) * 100.0)
        return info_gained_pct

    # loss_enn MAIN
    bce_loss = calc_bce_loss()
    target_loss = calc_target_loss(bce_loss)
    ranking_loss = calc_ranking_loss()
    # bits_per_card = calc_bits_per_card(target_loss) 

    # Combined Loss
    total_loss = bce_loss + config["enn_lambda_rank"] * ranking_loss # - (entropy_coef * bits_per_card)
    return total_loss, target_loss, entropy_coef

def train_pnn(config):
    return train(config, new_model_pnn(config), loss_pnn, eval_model_pnn, validate_pnn)

def train_epnn(config):
    return train(config, new_model_epnn(config), loss_pnn, eval_model_pnn, validate_func=validate_pnn, 
                 gradient_check_func=check_gradient_and_active)

def train_enn(config):

    def check_no_progress(logits, targets):
        # Check if the model is just outputting the exact same values for everything
        print(f"Logits variance: {logits.var().item():.4f}")

        # Force-verify your indexing mapping manually for 1 sample
        sample_idx = 0
        true_card_indices = torch.where(targets[sample_idx] == 1)[0].tolist()
        true_card_indices.sort()

        # Look at the model's top 13 confident slots
        _, pred_card_indices = torch.topk(logits[sample_idx], k=13)
        pred_card_indices = pred_card_indices.tolist()
        pred_card_indices.sort()

        print(f"Sample 0 True Card Indices: {true_card_indices}")
        print(f"Sample 0 Pred Card Indices: {pred_card_indices}")

    # train_enn MAIN
    return train(config, new_model_enn(config), loss_enn, eval_model_enn, validate_enn, enn_post_validation)

def validate(config, default_model, eval_function, trun=None, model=None, model_file=None, plot_accuracy=False, title=""):
    """
    If model is not None, it will be run as is
    If model is None, then it will be loaded
        If model_file is None, then it will load the latest model file
    """

    if trun is None:
        trun = run.TrainingRun(config)
    if model is None:
        model = default_model.to(config["device"])
        if model_file is None:
            latest_model_index, model_file = trun.get_last_model_index()
            print("latest_model_index", latest_model_index)
            print("latest_model_file", model_file)
            if (model_file is None):
                raise ValueError("No model file for validate")
        trun.load_model(model_file, model)

    model.print_model_details("validate")

    valid_data_iter, valid_data = data_loader.load_data_iterator(config["data_file_name_valid"], config, is_training=False)
    test_accuracy, h_score, test_data_count, accuracy_per_hand, history_len = eval_function(
        config, model, valid_data_iter, max_iter=config["eval_iterations"])
    print(f"Validate | "
        f"ModelFile: {model_file} | "
        f"TestData: {test_data_count} | "
        f"Accuracy: {test_accuracy*100:.2f}% | "
        f"H-Score: {h_score:.4f}"
    )
    if plot_accuracy:
        if torch.is_tensor(accuracy_per_hand) and torch.is_tensor(history_len):
            accuracy_per_length = util.scatter_count(history_len, accuracy_per_hand, config)[:30]
            print(f"accuracy_per_length", ", ".join(f"{x:.4f}" for x in accuracy_per_length))
            graph.plot_sl_accuracy(config, accuracy_per_length.detach().cpu().numpy(), model_name=model_file,
                title=title, file_name=config["sl_accuracy_graph_file_name"])

    return test_accuracy, h_score, test_data_count

def validate_pnn(config, trun=None, model=None, model_file=None, plot_accuracy=True):
    print("Calling validate_pnn")
    return validate(config, new_model_pnn(config), eval_model_pnn, trun, model, model_file, plot_accuracy=plot_accuracy, title="SL_PNN")

def validate_enn(config, trun=None, model=None, model_file=None, plot_accuracy=True):
    print("Calling validate_enn")
    return validate(config, new_model_enn(config), eval_model_enn, trun, model, model_file, plot_accuracy=plot_accuracy, title="SL_ENN")

def validate_epnn(config, trun=None, model=None, model_file=None, plot_accuracy=True):
    print("Calling validate_epnn")
    return validate(config, new_model_epnn(config), eval_model_epnn, trun, model, model_file, plot_accuracy=plot_accuracy, title="SL_EPNN")

def load_epnn_from_file(config, model_file=None):
    model = new_model_epnn(config)
    model.print_model_details("make_epnn_model")
    if model_file:
        model.load_weights_from_file(model_file)
    return model

#
# MAIN
#
# Usage: python sl.py arg1=val1 arg2=val2
#    
if __name__ == "__main__":
    sl_mode = "EPNN"                 # [ "ENN", "PNN", "EPNN" ]
    execute_training = False          # False for Eval, True for Train

    mode_str = "train" if execute_training else "validate"
    print("Supervised Learning:", mode_str, sl_mode)

    now = util.now_without_msec()
    formatted_dt = now.strftime("%Y-%m-%d %H:%M:%S")
    print("SL start time", formatted_dt)
    sl_time_1 = util.get_perf_time()
    match sl_mode:
        case "PNN":
            try:
                config = initialize_pnn_sl_config()
                print("SL PNN config", config)
                if execute_training:
                    train_pnn(config)
                else:
                    validate_pnn(config, model=None, model_file=config["pnn_validation_model_file"])
            except Exception as e:
                print(f"Exception: {e}")

        case "ENN":
            try:
                config = initialize_enn_sl_config()
                if not execute_training:
                    config["eval_iterations"] = None
                print("SL ENN config", config)
                if execute_training:
                    train_enn(config)
                else:
                    validate_enn(config, model=None, model_file=config["enn_validation_model_file"])
            except Exception as e:
                print(f"Exception: {e}")

        case "EPNN":
            try:
                config = initialize_epnn_sl_config()
                if not execute_training:
                    config["eval_iterations"] = None
                print("SL EPNN config", config)
                if execute_training:
                    train_epnn(config)
                else:
                    validate_epnn(config, model=None, model_file=config["epnn_validation_model_file"])
            except Exception as e:
                print(f"Exception: {e}")
        case _:
            print("Unknow mode", sl_mode)
    util.log_time("SL stop time", 0, sl_time_1)
