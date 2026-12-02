# ppo.py
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, LambdaLR
import time
import math
import numpy as np
from pprint import pprint
import signal
#
from config import initialize_epnn_rl_config
import bridge_bidding
import data_loader
import evaluation
import graph
import load_sl
import update
import run
import util
import sl

# global variable
running = True

def main():

    def handle_shutdown_signal(signum, frame):
        global running
        running = False
        print(f"\n[!] Received signal {signum}. Set running to {running}.  Stopping after this iteration.")

    # Register both SIGTERM (kill command) and SIGINT (Ctrl+C)
    signal.signal(signal.SIGTERM, handle_shutdown_signal)       # kill 12345 or Ctrl + C
    signal.signal(signal.SIGINT, handle_shutdown_signal)        # kill -2 12345 or Ctrl + \

    def log_time(tag, i, time_1, time_2=None):
        return util.log_time(tag, i, time_1, time_2)

    def make_epnn_model(config, trun, model_file=None):
        return sl.load_epnn_from_file(config, model_file=model_file)

    def make_pnn_model(config):
        model = load_sl.load_pnn_model_from_file(config, config["initial_model_path"]).to(config["device"])
        return model

    def make_fixed_opponent_model(config):
        model = load_sl.load_pnn_model_from_file(config, config["eval_opp_model_path"])
        print("make_fixed_opponent_model", config["eval_opp_model_path"])
        return model

    def run_roll_out(env_state, runner_state, learner_model, opponent_model, config):
        learner_model.eval()
        opponent_model.eval()
        env_state.restart_auction(reset_everything=True)
        traj_batch = []
        for i in range(config["num_steps"]):
            runner_state, transition = evaluation.roll_out_step(
                runner_state, learner_model, opponent_model, config, always_pass=config["others_always_pass"]
            )
            traj_batch.append(transition)
            if (not config["others_always_pass"]) and (env_state.all_terminated) and (i <= 1):
                print(f"!!!! others_always_pass is False but run_roll_out stops after {i} rounds")
            if env_state.all_terminated:
                break
        return runner_state, traj_batch

    def calc_gae(runner_state, traj_batch, learner_model, config):
        """
        Returns advantage, target
        traj_batch: tensor [num_steps], each is [num_envs]
        """
        gamma = config["gamma"]
        gae_lambda = config["gae_lambda"]
        last_traj = traj_batch[-1]
        learner_model.eval()
        # logits, value, partner card probabilities
        next_logits, next_value, pcp = learner_model(last_traj.obs)
        batch_len = len(traj_batch)
        advantages = torch.zeros((batch_len, last_traj.value.shape[0]), dtype=torch.float32, device=config["device"])
        gae = 0.
        index = batch_len - 1
        for traj in reversed(traj_batch):   # loop backward
            not_done = 1 - traj.done.float()
            delta = traj.reward + gamma * next_value * not_done - traj.value
            gae = delta + gamma * gae_lambda * not_done * gae
            advantages[index] = gae
            index -= 1
            next_value = traj.value

        return advantages

    def check_model_quality(quality_statistics, loss_info_history, config, ignore_window_size=False, simple_model=True):
        """
        Analyzes the most recent window of loss_info_history to detect
        Discovery-Net stability based on Kita training criteria.
        """
        def get_stability_flags(window, window_size, cnfg_to_attr):
            """
            Returns stability_flags, metrics
            cnfg_to_attr    dictionary {configuration_name: attribute_name}
            """
            def get_lowest_fraction(vect, new_value):
                if (new_value < vect[0]):
                    vect[0] = new_value
                if (new_value > vect[1]):
                    vect[1] = new_value
                if config["model_quality_fraction"] is None:
                    return None
                else:
                    low = vect[0]
                    high = vect[1]
                    return (high - low) * config["model_quality_fraction"] + low
            
            # get_stability_flags MAIN
            stability_flags = {}
            metrics = {}
            for cnfg_name, attr in cnfg_to_attr.items():
                try:
                    cnfg = config[cnfg_name]
                    if cnfg is not None:
                        v = sum(d[attr] for d in window) / window_size
                        metrics[attr] = v
                        if (v > cnfg):
                            # do not remember it
                            qt = cnfg
                        elif attr in quality_statistics:
                            # add to existing statistics
                            qt = get_lowest_fraction(quality_statistics[attr], v)
                        else:
                            # first statistics
                            quality_statistics[attr] = [v, v]
                            qt = v
                        #
                        threshold = cnfg if qt is None else min(cnfg, qt)
                        if cnfg_name.startswith("max"):
                            stability_flags[attr] = v <= threshold
                        elif cnfg_name.startswith("min"):
                            stability_flags[attr] = v >= threshold
                except Exception as e:
                    print("get_stability_flags exception", cnfg_name, attr, e)

            return stability_flags, metrics

        # check_model_quality MAIN
        if not ignore_window_size:
            window_size = config["stability_window_size"] * config["update_epochs"]
            if len(loss_info_history) < window_size:
                return {"stable": False, "reason": "Insufficient history for window analysis"}

            # Extract most recent metrics
            window = loss_info_history[-window_size:]
        else:
            # full history
            window = loss_info_history
            window_size = len(window)

        if simple_model:
            quality_model = {
                "min_reward_avg": "reward_avg",
            }
        else:
            quality_model = {
                "min_reward_avg": "reward_avg",
                "max_actor_loss": 'actor_loss',
                "max_value_loss": 'value_loss',
                "max_illegal_action_loss": 'illegal_action_loss',
                "max_approx_kl": 'approx_kl',
                "max_clipflacs": 'clipflacs',
            }
        stability_flags, metrics = get_stability_flags(window, window_size, quality_model)
        is_stable = all(stability_flags.values())

        # Identify primary source of instability for logging
        reasons = [k for k, v in stability_flags.items() if not v]
        instability_causes = reasons if not is_stable else []
        if config["max_instability_causes"] is not None:
            is_good_model = len(instability_causes) <= int(config["max_instability_causes"] * len(quality_model))
        else:
            is_good_model = True

        return {
            "good_model": is_good_model,
            "stable": is_stable,
            "metrics": metrics,
            "flags": stability_flags,
            "instability_causes": instability_causes
        }

    def calculate_stability_index(config, loss_info_history, ignore_window_size=False):
        """
        Returns a stability metric between 0 (totally unstable) and 1 (extremely stable)
        This accounts for KL, Clipping, Rule Adherence, and Value Loss plateaus
        0.2 is considered 'Minimally stable' and 0.8+ is considered 'Mature' for Model Zoo entry
        """
        if not ignore_window_size:
            window_size = config["stability_window_size"] * config["update_epochs"]
            if len(loss_info_history) < window_size:
                return 0.0
            # Extract most recent metrics
            window = loss_info_history[-window_size:]
        else:
            # full history
            window = loss_info_history

        avg_kl = np.mean([d['approx_kl'] for d in window])
        avg_clip = np.mean([d['clipflacs'] for d in window])
        avg_illegal = np.mean([d['illegal_action_loss'] for d in window])

        # KL Stability (Threshold: < 0.025 is stable, > 0.10 is failing)
        # Uses a linear decay between ideal and failure thresholds
        kl_score = np.clip(1.0 - (avg_kl / 0.10), 0, 1)
        if avg_kl < 0.025: kl_score = 1.0 # Bonus for staying in ideal trust region

        # Clipping Stability (Threshold: 0.0 is ideal, > 0.30 is failing)
        # High clipping (clipflacs) indicates the model is hitting PPO walls
        clip_score = np.clip(1.0 - (avg_clip / 0.30), 0, 1)

        # Rule Stability (Threshold: 0.0 is ideal, > 2.0 is failing)
        # Values like 2.92 - 3.7 indicate total rule regression
        rule_score = np.clip(1.0 - (avg_illegal / 2.0), 0, 1)

        # Critic/Value Stability (Standard Deviation / Mean)
        # A plateau in value loss indicates memorization/generalization of the deal pool
        v_losses = [d['value_loss'] for d in window]
        v_rel_std = np.std(v_losses) / (np.mean(v_losses) + 1e-6)
        value_score = np.clip(1.0 - (v_rel_std / 0.10), 0, 1) # Unstable if variance > 10%

        # Weighted Aggregation
        # Rule adherence is weighted heavily to align with the Kita 'Discovery-Net' goals
        weights = {
            "kl": 0.20,
            "clip": 0.20,
            "rules": 0.40,
            "value": 0.40
        }

        stability_index = (
            (kl_score * weights["kl"]) +
            (clip_score * weights["clip"]) +
            (rule_score * weights["rules"]) +
            (value_score * weights["value"])
        )

        return round(float(stability_index), 4)

    def get_model_zoo_ratio(config, stability_index=None):
        def get_dynamic_ratio():
            """
            Dynamically scales ratio_model_zoo based on the stability index

            Args:
                loss_info_history: The list of metric dictionaries.
                max_ratio: The maximum probability of picking a zoo model (Kita default usually 0.5).
                threshold_mature: The stability index required to reach max_ratio.
            """
            # If stability is very low (e.g., < min_stability), keep the ratio at 0 to focus
            #   on recovering the SL rules and basic bidding logic.
            if (config["min_stability_index"] is not None) and (stability_index < config["min_stability_index"]):
                return config["min_ratio_model_zoo"]
            if (config["max_ratio_model_zoo"] is not None) and (stability_index > config["max_ratio_model_zoo"]):
                return config["max_ratio_model_zoo"]

            # Linear scaling toward the max threshold
            # As the Stability Index moves from min_stability to max_stability, the ratio scales 
            #   from config["min_ratio_model_zoo"] to config["max_ratio_model_zoo"].
            # This prevents 'Strategy Cycling' by introducing diversity only as the model can handle it.
            stab_ratio = (stability_index - config["min_stability_index"]) / (config["max_stability_index"] - config["min_stability_index"])
            ratio = np.clip(stab_ratio, 0, 1) * (config["max_ratio_model_zoo"] - config["min_ratio_model_zoo"]) + config["min_ratio_model_zoo"]
            return round(float(ratio), 4)

        # get_model_zoo_ratio MAIN
        if (config["ratio_model_zoo"] is not None) or (stability_index is None):
            # return a constant value
            return config["ratio_model_zoo"]
        else:
            # return a dynamic value
            return get_dynamic_ratio()

    def run_duplicate_eval(learner_model, opponent_model, env_state, config, trun) -> float:
        """
        Runs one random batch of games (batch_size)
        Returns a scalar which is the mean value of all games
        """
        rewards = evaluation.simple_duplicate_evaluate(learner_model, opponent_model, env_state, config)
        trun.register_duplicate_reward(learner_model, opponent_model, rewards)
        return rewards.float().mean().item()

    def model_zoo_league(trun, config, learner_model, opponent_model, env_state):
        """
        Select the strongest model to be the opponent
        """
        def pick_by_softmax(logits):
            """
            Applies softmax to convert logits to probabilities and select one
            """
            # prior_t is a temperature: higher -> more random
            exp_values = np.exp(
                (logits - np.max(logits, axis=-1, keepdims=True)) / config["prior_t"]
            )
            probabilities = exp_values / np.sum(exp_values, axis=-1, keepdims=True)
            print("probabilities", probabilities)
            return np.random.choice(len(probabilities), p=probabilities)

        # model_zoo_league MAIN
        # only return the good models
        file_name_list = trun.list_saved_models()
        if (len(file_name_list) == 1):
            # print("model_zoo_league returns the only model", file_name_list[0])
            return file_name_list[0]

        rewards_list = np.zeros(len(file_name_list))
        for index, file_name in enumerate(file_name_list):
            trun.load_model(file_name, opponent_model)
            avg_rewards = run_duplicate_eval(learner_model, opponent_model, env_state, config, trun)
            rewards_list[index] = avg_rewards

        # negate the rewards so the opponent with the lowest reward has the highest probability
        chosen_index = pick_by_softmax(-rewards_list)
        chosen_file_name = file_name_list[chosen_index]
        print("model_zoo_league returns", chosen_file_name, chosen_index)
        return chosen_file_name

    def model_zoo_selection(trun, config, learner_model, opponent_model, env_state, ratio_model_zoo) -> bool:
        """
        Decides to keep the same opponent model as is or replace its parameters by a saved model
        """

        # only include the good quality models
        file_name_list = trun.list_saved_models()
        if (len(file_name_list) == 0):
            print("model_zoo_selection: Keep current opponent because there is no saved model")
            return False, opponent_model

        # evaluate if the current opponent is too weak for the agent
        reward_avg = run_duplicate_eval(learner_model, opponent_model, env_state, config, trun)
        print(f">>>> model_zoo_selection: run_duplicate_eval reward_avg {reward_avg}")
        if reward_avg < config["threshold_model_zoo"]:
            # Opponent is still strong: Keep current opponent
            print(f"model_zoo_selection: Keep current opponent because {reward_avg} < threshold", config["threshold_model_zoo"])
            return False, opponent_model

        # Current Opponent is too weak

        # if the binomial probability is zero then select the latest model instead of zoo selection
        random_binom = np.random.binomial(size=1, n=1, p=ratio_model_zoo)
        if not random_binom:
            # load latest model
            latest_model_index, latest_model_file = trun.load_latest_model(learner_model)
            if latest_model_file is not None:
                print(f"model_zoo_selection: Select latest model {latest_model_file} with ratio_model_zoo={ratio_model_zoo}")
                return True, opponent_model
            else:
                print("model_zoo_selection: Tried to load latest model but could not find one so keep your current opponent")
                return False, opponent_model

        if config["prioritized_fictitious"]:
            # league selection
            file_name = model_zoo_league(trun, config, learner_model, opponent_model, env_state)
            print("model_zoo_selection: model_zoo_league returns file", file_name, "from model_count=", len(file_name_list))
        else:
            # random selection
            file_name = np.random.choice(file_name_list)
            print("model_zoo_selection: np.random.choice random select file", file_name, "from model_count=", len(file_name_list))
        opponent_model = make_epnn_model(config, trun, model_file=trun.full_model_file_path(file_name))
        return True, opponent_model

    def set_up_training(config, trun, learner_model, opponent_model) -> tuple[int, list]:
        """
        Returns the first iteration number, loss_info_history, reward_avg_list
        learner_model   May be loaded wih the latest model from the previous run
        """
        loss_info_history = []

        if config["resume_from_last_run"]:
            print("!!!! resume_from_last_run")
            latest_model_index, loss_info_history = trun.resume_from_last_run(learner_model, opponent_model)
            if (latest_model_index is not None):
                return latest_model_index, loss_info_history, opponent_model

        # not resume from last run: delete old model zoo files
        count = trun.clear_model_zoo()
        print("model zoo cleared count", count)
        # save initial model as good quality
        full_file_path = trun.save_model(learner_model, 0, True)
        print("save initial model to zoo", full_file_path)

        # Initial opponent is the "fixed opponent"
        return 0, loss_info_history, make_fixed_opponent_model(config)

    def sl_validation(config, trun, sl_valid_data, model):
        if sl_valid_data is None:
            return None, None
        else:
            test_accuracy, h_score, test_data_count = sl.validate_epnn(config, trun, model, iter(sl_valid_data), plot_accuracy=False)
            return test_accuracy, test_data_count

    def final_evaluation(config, trun, eval_dataset, learner_model, opponent_model):
        """
        config["num_eval_envs" > config["num_monitor_envs"]
        opponent_model  Typically the fixed_opponent_model but potentially another benchmark
        """
        eval_env_state = eval_dataset.next_bidding_state(config["num_eval_envs"])
        rewards_avg = run_duplicate_eval(learner_model, opponent_model, eval_env_state, config, trun)
        print(f">>>> final_evaluation: {learner_model.name_version} vs. {opponent_model.name_version} -> {rewards_avg}")
        return rewards_avg

    def train(config, model_name="Discovery-Net"):

        def model_benchmark(config, trun, learner_model, fixed_opponent_model, num_monitor_envs, eval_dataset, sl_valid_data):
            eval_env_state = eval_dataset.next_bidding_state(num_monitor_envs)
            imp_fixed_opp_avg = run_duplicate_eval(learner_model, fixed_opponent_model, eval_env_state, config, trun)
            validation_accuracy, validation_data_count = sl_validation(config, trun, sl_valid_data, learner_model)
            print("model_benchmark:", "learner", learner_model.name, "fixed_opponent", fixed_opponent_model.name, 
              f"imp_fixed_opp_avg {imp_fixed_opp_avg:.4f}",  "num_envs", eval_env_state.num_envs,
              f"validation_accuracy {validation_accuracy:.4f}", f"validation_data_count {validation_data_count}")
            return imp_fixed_opp_avg, validation_accuracy, validation_data_count

        def generate_scheduler(optimizer, first_iteration):
            if first_iteration == 0: # last_epoch == -1
                return LambdaLR(optimizer, 
                    lr_lambda=lambda epoch: config["scheduler_gamma"] ** (epoch // config["scheduler_step_size"])
                )         
            # Required by PyTorch when initializing with last_epoch > -1
            for group in optimizer.param_groups:
                group.setdefault('initial_lr', group['lr'])
            return LambdaLR(optimizer, 
                lr_lambda=lambda epoch: config["scheduler_gamma"] ** (epoch // config["scheduler_step_size"]), 
                last_epoch=first_iteration-1
            )

        # train MAIN
        trun = run.TrainingRun(config)
        # save config to file for debugging
        trun.save_config()

        # next random batch of games
        train_dataset = bridge_bidding.make_dataset(config, "dds_train_file")
        # RL validation data set
        eval_dataset = bridge_bidding.make_dataset(config, "dds_eval_file")
        # SL validation data set
        sl_valid_data_iter, sl_valid_data = data_loader.load_data_iterator(config["data_file_name_test"], config, is_training=False)

        # num_envs cannot exceed total_rows
        num_envs = min(config["num_envs"], train_dataset.total_rows)
        config["update_epochs"] = max(config["min_update_epochs"], min(int(math.log2(num_envs)//2), config["max_update_epochs"]))
        print("num_envs=", num_envs, "update_epochs=", config["update_epochs"])

        num_monitor_envs = min(config["num_monitor_envs"], eval_dataset.total_rows)
        print("num_monitor_envs=", num_monitor_envs)

        # create the models, optimizer, training history (may resume from last run)
        time_1 = util.log_time(None, None, None)
        fixed_opponent_model = make_fixed_opponent_model(config)
        print("fixed_opponent_model", fixed_opponent_model.name, fixed_opponent_model.param_file)

        # learner_model = make_pnn_model(config)
        learner_model = make_epnn_model(config, trun, config["initial_model_path"])
        opponent_model = make_epnn_model(config, trun)

        first_iteration, loss_info_history, opponent_model = set_up_training(config, trun, learner_model, opponent_model)
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, learner_model.parameters()), lr=config["lr"], eps=1e-5)
        scheduler = generate_scheduler(optimizer, first_iteration)
        starting_lr = optimizer.param_groups[0]["lr"]
        print(f"starting_lr {starting_lr:.7f}")
        time_1 = log_time("set_up_training", 0, time_1)

        # baseline measurement before training
        print("**** starting benchmark ****")
        imp_fixed_opp_avg, validation_accuracy, validation_data_count = model_benchmark(
            config, trun, learner_model, fixed_opponent_model, num_monitor_envs, eval_dataset, sl_valid_data)
        time_1 = log_time("starting benchmark", 0, time_1)

        # set up training loop
        good_model_count = 0
        save_model_intervals = 0
        ratio_model_zoo = 0.
        validation_accuracy = 0.
        quality_statistics = {}
        good_qual = True
        imp_opp_before_avg = int(0)
        imp_opp_after_avg = int(0)
        imp_opp_delta = int(0)
        imp_fixed_opp_avg = int(0)
        last_update = first_iteration + config["num_updates"]
        iteration_time_1 = time.perf_counter()
        for i in range(first_iteration, last_update):
            print(f"--------------iteration {i}/{last_update}---------------")
            current_lr = optimizer.param_groups[0]["lr"]
            print("learner_model", learner_model.name, learner_model.param_file, f"learning rate: {current_lr}")
            saved_model_file_path = ""

            print("**** eval set deal ****", i)
            time_1 = time.perf_counter()
            eval_env_state = eval_dataset.next_bidding_state(num_monitor_envs)
            time_1 = log_time("eval_env_state", i, time_1)

            stability_index = None
            if config["check_stability_index"]:
                print("**** stability ****", i)
                stability_index = calculate_stability_index(config, loss_info_history)
                print("stability_index", stability_index)
                time_1 = log_time("calculate_stability_index", i, time_1)

            if config["self_play"]:
                print("**** model_zoo ****", i)
                ratio_model_zoo = get_model_zoo_ratio(config, stability_index)
                replaced, opponent_model = model_zoo_selection(trun, config, learner_model, opponent_model, eval_env_state, ratio_model_zoo)
                print("ratio_model_zoo", ratio_model_zoo, "replaced=", replaced, "opponent_model", opponent_model.name)
                time_1 = log_time("model_zoo_selection", i, time_1)

            if i % config["eval_every"] == 0:
                print("**** imp_opp_before_avg ****", i, learner_model.name, opponent_model.name)
                imp_opp_before_avg = run_duplicate_eval(learner_model, opponent_model, eval_env_state, config, trun)
                print(f">>>> imp_opp_before_avg {i} {imp_opp_before_avg:.4f}")
                time_1 = log_time("imp_opp_before_avg", i, time_1)

            print("**** training set deal ****", i)
            time_1 = time.perf_counter()
            train_env_state = train_dataset.next_bidding_state(num_envs)
            time_1 = log_time("train_env_state", i, time_1)
            last_obs, last_obs_hash = train_env_state.observation_480()

            runner_state = (
                None,           # learner_model,
                None,           # opp_model,
                train_env_state,      # env_state,
                last_obs,       # last_obs,
                last_obs_hash,  # last_obs_hash,
                train_env_state.terminated_count, # terminated_count,
                None,           # rng,
            )

            print("**** roll out ****", i, learner_model.name, opponent_model.name)
            runner_state, traj_batch = run_roll_out(train_env_state, runner_state, learner_model, opponent_model, config)
            time_1 = log_time("run_roll_out", i, time_1)

            # Advantage Calculation
            advantage = calc_gae(runner_state, traj_batch, learner_model, config)
            time_1 = log_time("calc_gae", i, time_1)

            # update gradients
            runner_state, loss_info = update.update_step(traj_batch, advantage, learner_model, runner_state, optimizer, config)
            time_1 = log_time("update_step", i, time_1)
            imp_fixed_opp_avg = None

            if i % config["eval_every"] == 0:
                # current opponent
                print("**** imp_opp_after_avg ****", i)
                imp_opp_after_avg = run_duplicate_eval(learner_model, opponent_model, eval_env_state, config, trun)
                print(f">>>> imp_opp_after_avg {i} {imp_opp_after_avg:.4f}")
                time_1 = log_time("imp_opp_after_avg", i, time_1)
                imp_opp_delta = imp_opp_after_avg - imp_opp_before_avg
                print(f">>>> imp_opp_delta {i} {imp_opp_delta:.4f}")

                # fixed-opponent
                print("**** fixed_opponent ****", i)
                imp_fixed_opp_avg = run_duplicate_eval(learner_model, fixed_opponent_model, eval_env_state, config, trun)
                print(f"imp_fixed_opp_avg {imp_fixed_opp_avg:.4f}")
                time_1 = log_time("fixed_opponent", i, time_1)

            if (len(loss_info) > 0):
                # loss_info is a variable length (update_epochs) list of epoch_metrics
                metrics = {
                    "iteration": i,
                    "imp_opp_before_avg": imp_opp_before_avg,
                    "imp_opp_after_avg": imp_opp_after_avg,
                    "imp_opp_delta": imp_opp_delta,
                    "opponent_model_name": opponent_model.name,
                    "imp_fixed_opp_avg": imp_fixed_opp_avg,
                    "fixed_opponent_model": fixed_opponent_model.name,
                    "perf_counter": time_1,
                }
                for li in loss_info:
                    li.update(metrics)

                # quality check depends on the loss_info
                quality = check_model_quality(quality_statistics, loss_info, config, ignore_window_size=True)
                print("quality", i)
                pprint(quality)
                good_qual = quality["good_model"]
            else:
                good_qual = False
            time_1 = log_time("check_model_quality", i, time_1)

            # save learner model to file (tagged with quality)
            # the first saved model is params-00000001.pt if iteration starts from 0
            # always save the file but tag the bad models
            learner_model_index = i+1
            if (i % config["save_model_interval"] != 0):
                learner_model.set_name(trun.generate_model_file_name(learner_model_index, good_quality=good_qual))
            else:
                if config["min_validation_score"] is not None:
                    # only validate when we have to save model (for performance reasons)
                    validation_accuracy, validation_data_count = sl_validation(config, trun, sl_valid_data, learner_model)
                    time_1 = log_time("sl_validation", i, time_1)
                    if (validation_accuracy is not None):
                        print(f"validation_accuracy {i} {validation_accuracy:.4f} {validation_data_count}")
                        if (validation_accuracy < config["min_validation_score"]):
                            print(f"reject model with low validation score {i} {validation_accuracy:.4f}", config["min_validation_score"])
                            good_qual = False

                # save model with quality tag
                saved_model_file_path = trun.save_model(learner_model, learner_model_index, good_qual)
                time_1 = log_time("save_model", i, time_1)
                learner_model.set_param_file(saved_model_file_path)

                # good_model_ratio only count saved good models
                save_model_intervals += 1
                if good_qual:
                    good_model_count += 1

            # good_model_ratio has to come after
            if (len(loss_info) > 0):
                deals_per_env = train_env_state.deal_count / num_envs
                for li in loss_info:
                    li["good_model_ratio"] = good_model_count / save_model_intervals
                    li["validation_accuracy"] = validation_accuracy
                    li["deals_per_env"] = deals_per_env
                    li["saved_model_file_path"] = saved_model_file_path
                loss_info_history.extend(loss_info)
            else:
                print("!!!! update_step returns empty loss_info")

            # save loss_info_history snapshot to file so we can view progress before the end
            if (i > 0) and (i % config["save_loss_info_history_interval"] == 0):
                trun.save_rl_training_history(loss_info_history, also_csv=True)
                time_1 = log_time("save_rl_training_history", i, time_1)

            # end-of-iteration
            scheduler.step()
            iteration_time_1 = log_time("iteration", i, iteration_time_1)

            # check if the user has killed the process
            if not running:
                print("!!!! Caught termination signal", i)
                break

        # after training loop
        print("loss_info_history final length", len(loss_info_history))

        # save to file
        trun.save_rl_training_history(loss_info_history, also_csv=True)
        trun.save_duplicate_rewards()

        print("**** ending benchmark ****")
        imp_fixed_opp_avg, validation_accuracy, validation_data_count = model_benchmark(
            config, trun, learner_model, fixed_opponent_model, num_monitor_envs, eval_dataset, sl_valid_data)
        time_1 = log_time("ending benchmark", 0, time_1)

        final_rewards_avg = final_evaluation(config, trun, eval_dataset, learner_model, fixed_opponent_model)
        print(f"final_rewards_avg {final_rewards_avg:.4f}")

        # plot
        graph.plot_rl_training_history(config, loss_info_history, model_name,
                                       file_name=config["rl_training_graph_file_name"])

        # the end of train


    # main
    ppo_time_1 = time.perf_counter()
    config = initialize_epnn_rl_config()
    print("PPO config")
    pprint(config)
    train(config)
    ppo_time_1 = log_time("PPO time", None, ppo_time_1)

#
# MAIN
#
# Usage: python ppo.py arg1=val1 arg2=val2
#
if __name__ == "__main__":
    print("PPO start time", util.now_without_msec())

    try:
        main()
    except UserWarning as e:
        # see warnings.filterwarnings in environment.py
        # This will print the exact line of code and operator that failed
        print(f"Captured an MPS fallback event: {e}")
    
    print("PPO stop time", util.now_without_msec())
