# evaluation.py
#
import torch
from torch.distributions import Categorical
import time
import sys
import numpy as np
from pathlib import Path
from typing import NamedTuple
from itertools import combinations
from collections import defaultdict
from pprint import pprint
import inspect
import csv
#
import bridge_bidding
from config import initialize_epnn_rl_config, DATASET_DIR
import run
import models
import load_sl
import sl

DEBUG = False
PLAY_ITSELF = False
MODEL_ALWAYS_PASS = "ALWAYS_PASS"

class Transition(NamedTuple):
    done: torch.Tensor
    action: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    log_prob: torch.Tensor
    obs: torch.Tensor
    obs_hash: torch.Tensor
    legal_action_mask: torch.Tensor
    pcp: torch.Tensor
    partner_hand: torch.Tensor
    is_all_pass_bid: torch.Tensor

def policy(logits, legal_actions, temperature=0.1, always_pass=False):
    def select_action(masked_logits):
        """
        Low T favors high values, High T flattens distribution
        0.1 means pick the highest most of the time
        """
        if temperature <= 0.0:
            # deterministic: pick the highest
            return torch.argmax(masked_logits, dim=-1)

        # Scale logits across the batch
        scaled_logits = masked_logits / temperature

        # Recompute Softmax along the last dimension (dim=-1)
        probabilities = torch.softmax(scaled_logits, dim=-1)

        # Randomly sample 1 index for each row in the batch
        # probabilities shape: [3, 4] -> selected_indices shape: [3, 1]
        selected_indices = torch.multinomial(probabilities, num_samples=1)

        # Flatten to a 1D tensor of indices: [batch_size]
        actions = selected_indices.squeeze(-1)
        if always_pass:
            actions.zero_()
        return actions

    # policy MAIN
    # if temperature > 0.:
    #     caller_name = inspect.currentframe().f_back.f_code.co_name
    #     print(f"policy temperature is not None: called by: {caller_name}", temperature)
    masked_logits = logits.masked_fill(legal_actions == False, float('-inf'))
    actions = select_action(masked_logits)
    masked_pi = Categorical(logits=masked_logits)
    log_probs = masked_pi.log_prob(actions)
    return actions, log_probs, masked_logits

# @torch.no_grad() # Equivalent to preventing gradient tracking during JAX evaluation
def evaluation_step(learner_model, opponent_model, env_state, config, temperature=None, always_pass=False):
    """
    The 'Single Step' function (Heavy lifting)
    Performs exactly one bidding step for the entire batch.
    This contains the observation, inference, and apply_actions logic.
    """
    # time_1 = time.time()
    current_player = env_state.current_player
    # Actor/Opponent selection
    is_actor_turn = (current_player % 2 == 0).unsqueeze(1)

    # obs = [num_envs, 480]
    obs, obs_hash = env_state.observation_480()
    actor_obs = torch.where(is_actor_turn, obs, env_state.null_obs_buffer)
    opp_obs = torch.where(~is_actor_turn, obs, env_state.null_obs_buffer)

    # generate next bid of each team
    actor_logits, actor_values, pcp = learner_model(actor_obs)
    opp_logits, opp_values, _ = opponent_model(opp_obs)
    logits = torch.where(is_actor_turn, actor_logits, opp_logits)
    
    # Legal masking and action selection
    # Break connection to graph (Safe, completely independent copy)
    legal_actions = env_state.legal_actions()
    tmp = config["prior_t"] if temperature is None else temperature
    action, log_prob, masked_logits = policy(logits, legal_actions, tmp, always_pass=always_pass)
    # time_1 = util.log_time("evaluation_step: part1", None, time_1)

    # Update state
    env_state.apply_actions(action)
    # util.log_time("evaluation_step: apply_actions", None, time_1)

    return action, actor_values, log_prob, legal_actions, pcp

def simple_evaluate(actor_model, opp_model, env_state, config):
    """
    The while loop and sum() now run in Eager mode, 
    avoiding the MPS compiler reduction bugs.
    """
    actor_model.eval()
    opp_model.eval()

    # while some games are still in auction
    step_count = 0
    while (not env_state.all_terminated):
        evaluation_step(actor_model, opp_model, env_state, config)
        step_count += 1

    # Return full tensor to caller for final reduction
    return env_state.rewards

def simple_duplicate_evaluate(actor_model, opp_model, env_state, config):
    """
    env_state   Has loaded deals
    """
    
    def run_one_table(ns_model, ew_model, new_deal):
        """
        Return rewards
        Deterministic
        """
        STEP_COUNT_THRESHOLD = bridge_bidding.MAX_HISTORY_LEN

        env_state.restart_auction(reset_everything=True, new_deal=new_deal)
        last_obs, last_obs_hash = env_state.observation_480()
        runner_state = (
                None,           # params,
                None,           # opt_state,
                env_state,      # env_state,
                last_obs,       # last_obs,
                last_obs_hash,  # last_obs_hash,
                env_state.terminated_count, # terminated_count,
                None,           # rng,

        )
        step_count = 0
        while (not env_state.all_terminated):
            # set temperature=0. to be deterministic
            runner_state, transition = roll_out_step(runner_state, ns_model, ew_model,
                            config, temperature=0., always_pass=False, restart_if_done=False)
            step_count += 1

        if step_count > STEP_COUNT_THRESHOLD:
            print("warning: simple_duplicate_evaluate step count {step_count} is more than threshold of {STEP_COUNT_THRESHOLD}")
            env_state.print_history_details()

        rewards = env_state.rewards.clone()
        if DEBUG:
            print("*"*20, "run_one_table")
            print(str(env_state))
            print("tricks_made", env_state.tricks_made)
            print("declarer", env_state.declarer)
            print("rewards", rewards)
            for team in [0,1]:
                print("team:", team, "all_pass_bid:", (env_state.is_all_pass_bid(team)==True).float().mean().cpu().item())
        return rewards

    # simple_duplicate_evaluate MAIN
    if DEBUG:
        print("-"*20, "simple_duplicate_evaluate")
    # set eval mode
    actor_model.eval()
    opp_model.eval()

    # run two games
    rewards1 = run_one_table(actor_model, opp_model, new_deal=True)
    rewards2 = run_one_table(opp_model, actor_model, new_deal=False)

    # calculate imp
    net_rewards = rewards1 - rewards2
    if DEBUG:
        print("="*5, "simple_duplicate_evaluate", "rewards1", rewards1, "rewards2", rewards2, "net_rewards", net_rewards)
    return env_state.score_to_imp(net_rewards)

def roll_out_step(runner_state, actor_model, opp_model, config, temperature=None, always_pass=False, restart_if_done=True):
    """
    temperature=None        Use config["prior_t"] which, if not zero, selects action based on softmax(masked_logits)
    always_pass=False       this is for debugging
    restart_if_done=True    generate as many transitions as possible
    """
    def next_player(env_state, kick):
        if restart_if_done:
            env_state.restart_auction()
        evaluation_step(actor_model, opp_model, env_state, config, temperature=temperature, always_pass=always_pass)

    # roll_out_step MAIN
    (
        params,
        opt_state,
        env_state,
        last_obs,
        last_obs_hash,
        terminated_count,
        rng,
    ) = runner_state
    if restart_if_done:
        env_state.restart_auction()
    # if temperature:
    #     caller_name = inspect.currentframe().f_back.f_code.co_name
    #     print(f"roll_out_step temperature is not None: called by: {caller_name}", temperature)
    action, value, log_prob, mask, pcp = evaluation_step(actor_model, opp_model, env_state, config, temperature=temperature)
    # preserve
    obs, obs_hash = env_state.observation_480(clone_copy=True)
    partner_hand = env_state.partner_hand
    is_all_pass_bid = env_state.is_all_pass_bid(0)

    next_player(env_state, 1)
    next_player(env_state, 2)
    next_player(env_state, 3)

    # once created it is read-only
    transition = Transition(
        env_state.terminated,   # after all players have bid
        action,
        value,
        env_state.rewards / config["reward_scale"],       # after all players have bid
        log_prob,
        last_obs,
        last_obs_hash,
        mask,
        pcp,
        partner_hand,
        is_all_pass_bid,
    )

    runner_state = (
        params,
        opt_state,
        env_state,
        obs,
        obs_hash,
        env_state.terminated_count, # after all players have bid
        rng,
    )  

    return runner_state, transition

def pairwise_evaluation(config, model_list, load_model_function, play_itself:bool=False):
    def evaluate_pair(p0, p1):
        m0 = load_model_function(config, trun, p0)
        m1 = load_model_function(config, trun, p1)
        total_rows = eval_dataset.total_rows
        if ("max_eval_boards" in config) and (config["max_eval_boards"]):
            total_rows = min(total_rows, config["max_eval_boards"])
        batch_size = config["num_eval_envs"]
        batch_count = total_rows // batch_size
        print("p0", p0)
        print("p1", p1)
        print(f"evaluate_pair: total_rows {total_rows}/batch_size {batch_size} = batch_count {batch_count}")
        cumulative_imp = torch.empty(0, device=config["device"])
        env_state = None
        for b in range(batch_count):
            env_state = eval_dataset.next_bidding_state(batch_size)
            imp = simple_duplicate_evaluate(m0, m1, env_state, config)
            print("simple_duplicate_evaluate returns", imp.float().mean().item())
            cumulative_imp = torch.cat((cumulative_imp, imp))
            print("cumulative_imp count=", cumulative_imp.shape[0], "batch=", b, "average=", cumulative_imp.float().mean().item())
        cum_imp_avg = cumulative_imp.float().mean().item()
        print("cum_imp_avg", p0, p1, batch_size, cum_imp_avg)
        results[p0][p1] = cum_imp_avg

        if env_state is not None:
            # returns the last state as a string
            return str(env_state)
        else:
            return None

    # pairwise_evaluation MAIN
    trun = run.TrainingRun(config)
    eval_dataset = bridge_bidding.make_dataset(config, "dds_eval_file")
    results = defaultdict(dict)
    for pair in list(combinations(model_list, 2)):
        print("==== pair", pair)
        evaluate_pair(pair[0], pair[1])
        # usually it is not necessary to repeat this test
        evaluate_pair(pair[1], pair[0])

    if play_itself:
        for mod in model_list:
            print("==== self-play", mod)
            evaluate_pair(mod, mod)

    return results

def run_tournament(config, tournament_models):
    def load_model_for_eval(config, trun, model_file_path):
        """
        model_file_path is a file_path
        """
        # model_name = tournament_models[model_file_path]
        # if model_name == "KITA_RL_BEST":
        ext = Path(model_file_path).suffix
        if ext == ".pkl":
            return load_sl.load_pnn_model_from_file(config, model_file_path)
        elif model_file_path.casefold() == MODEL_ALWAYS_PASS.casefold():
            return models.AlwaysPass().to(config["device"])
        else:
            return sl.load_epnn_from_file(config, model_file=model_file_path)

    # run_tournament MAIN
    print("run_tournament")
    pprint(tournament_models)
    model_list = tournament_models.keys()
    results = pairwise_evaluation(config, model_list, load_model_for_eval, play_itself=PLAY_ITSELF)
    matrix = {outer: {inner: "" for inner in model_list} for outer in model_list}
    for p1 in results:
        for p2 in results[p1]:
            matrix[p1][p2] = results[p1][p2]
    print("="*60)
    print("Evaluation Results (Score = Row - Column)")
    print("-"*60)
    print("file,,",",".join(tournament_models.values()))
    for m in model_list:
        print(m, ",", tournament_models[m], ",", ",".join(map(str, matrix[m].values())))
    print("-"*60)

    return results

if __name__ == "__main__":

    def load_tournament_models_from_file(tournament_csv):
        tournament_models = {}
        with open(tournament_csv, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.reader(file)
            # header = next(reader)  # Skip or store the header row
            for row in reader:
                if (len(row) == 0):
                    continue    # ignore blank lines
                k = row[0]
                if not k.startswith("#"):
                    tournament_models[k] = row[1]
        return tournament_models

    # Run simple_duplicate_evaluate
    try:
        if True:
            # run full tournament
            if len(sys.argv) < 2:
                raise ValueError("Missing required command-line argument.  "+
                                 "Usage: python evaluation.py tournament.csv")

            tournament_csv = sys.argv[1]
            print(f"loading tournament model names from {tournament_csv}")
            tournament_models = load_tournament_models_from_file(tournament_csv)
            config = initialize_epnn_rl_config()
            run_tournament(config, tournament_models)

        else:
            # run simple tournament
            if len(sys.argv) < 2:
                raise ValueError("Missing required command-line argument.  "+
                                 "Usage: python evaluation.py tournament.csv")

            tournament_csv = sys.argv[1]
            print(f"loading tournament model names from {tournament_csv}")
            tournament_models = load_tournament_models_from_file(tournament_csv)
            config = initialize_epnn_rl_config()
            # config["max_eval_boards"] = 1
            # config["num_eval_envs"] = 1
            # config["dds_eval_file"] = f"{DATASET_DIR}/dds_binary/test_1_R1.npy"
            # config["dds_eval_file"] = f"{DATASET_DIR}/dds_binary/test_16_R16.npy"
            config["dds_eval_file"] = f"{DATASET_DIR}/dds_binary/test_131072_R131072.npy"

            run_tournament(config, tournament_models)


        if False:
            # if len(sys.argv) < 2:
            #     raise ValueError("Missing required command-line argument.  "+
            #                      "Usage: python evaluation.py pkl_file_name")
            # Naming convention: row count is embedded in the file name

            config = initialize_epnn_rl_config()
            trun = run.TrainingRun(config)
            eval_dataset = bridge_bidding.make_dataset(config, "dds_eval_file")

            learner_model = models.ActorCritic().to(config["device"])
            latest_model_index, latest_model_file = trun.load_latest_model(learner_model)
            if latest_model_file is None:
                raise Exception("load_latest_model cannot find the latest model")
            print("learner_model", learner_model.name)

            initial_model_path = config["eval_opp_model_path"]
            opponent_model = load_sl.load_model_for_eval(config, initial_model_path)
            print("opponent_model", opponent_model.name)

            env_state = eval_dataset.next_bidding_state(config["num_eval_envs"])
            rewards = simple_duplicate_evaluate(learner_model, opponent_model, env_state, config)
            rewards_avg = rewards.float().mean().item()
            print("rewards_avg", config["num_eval_envs"], rewards_avg)

    except Exception as e:
        print("An exception occurred", e)
