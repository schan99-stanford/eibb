# data_loader.py
#
import torch
from torch.utils.data import Dataset, DataLoader, BatchSampler, RandomSampler
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from typing import List
import pyspiel
import os
import random
from bridge_game import get_bid_string
#
import game
import util
import bridge_bidding


def no_play_trajectory(actions: List[int], as_tuple=True):
    """Returns the deal and bidding actions only given a text trajectory."""
    # Usually a trajectory is NUM_CARDS chance events for the deal, plus one
    # action for every bid of the auction, plus NUM_CARDS actions for the play
    # phase. Exceptionally, if all NUM_PLAYERS players Pass, there is no play
    # phase and the trajectory is just of length NUM_CARDS + NUM_PLAYERS.
    if len(actions) == game.NUM_CARDS + game.NUM_PLAYERS:
        return tuple(actions) if as_tuple else actions # everyone passed: no play phase
    else:
        # The last game.NUM_CARDS elements are card play which we do not return
        return tuple(actions[:-game.NUM_CARDS]) if as_tuple else actions[:-game.NUM_CARDS]

class VectorizedBridgeDataset(Dataset):
    def __init__(self, config, file_path, num_indices, batch_size, max_trajectories=None, reproducible_test=False, 
                 problem_data=None):
        """
        Implementation of Kita's infinite sampling behavior.
        file_path: path to 'train.txt' (1M boards)
        num_samples: Total iterations * batch_size (400k * 128)
        problem_data is a dictionary with {"action_indices", "board_indices"}
        """

        self.config = config
        self.device = config["device"]
        self.reproducible_test = reproducible_test
        self.padding_value = bridge_bidding.NULL_BID
        self.indices = None
        self.board_lengths = None
        self.get_item_count = 0
        self.file_path = file_path
        self.problem_data = problem_data
        if self.problem_data:
            print("VectorizedBridgeDataset loaded with problem_data", file_path)

        # trajectories (= number of boards)
        self.trajectories = []
        log_time_1 = util.get_perf_time()
        with open(file_path, 'r') as f:
            board_idx = 0
            for line in f:
                if (board_idx % 100000) == 0:
                    log_time_1 = util.log_time("VectorizedBridgeDataset loading boards", board_idx, log_time_1)
                # Converts each space-separated string into a list of integers (indices 0-89)
                t = no_play_trajectory([int(x) for x in line.split()], False) 
                self.trajectories.append(torch.tensor(t, dtype=torch.int32, device=self.device))
                board_idx += 1
                if (max_trajectories is not None) and (board_idx > max_trajectories):
                    break

        self.num_trajectories = len(self.trajectories)
        if self.num_trajectories == 0:
            raise ValueError(f"VectorizedBridgeDataset: Dataset file {file_path} is empty")

        self.shuffle()
        indices_count = len(self.indices)
        log_time_1 = util.log_time(f"VectorizedBridgeDataset finished loading {self.num_trajectories}", indices_count, log_time_1) 
        if (num_indices is not None) and (indices_count < num_indices):
            raise ValueError(f"VectorizedBridgeDataset: Insufficient number of indices: {indices_count} < {num_indices}")

    def shuffle(self):
        """
        update self.indices
        """
        def generate_indices(trajectories):
            # If we want to generate bid history of zero length then min_bid_length is zero
            last_card_index = 51 + self.config["min_bid_length"]

            # Get the length of every trajectory as an array
            # the maximum bid length for training is length-1 so that we can have the next bid as the target
            self.board_lengths = np.array([len(t)-1 for t in self.trajectories])

            # Calculate how many valid turns each trajectory has
            counts = np.maximum(0, self.board_lengths - last_card_index)

            # Generate the 'itx' column by repeating each row index by its count
            itx_col = np.repeat(np.arange(len(trajectories)), counts)

            # Generate the 'turn_len' column using a vectorized cumulative sequence
            # This creates the ranges (start_len -> board_len) across all rows simultaneously
            if len(itx_col) > 0:
                # Identify where each new trajectory's sequence begins in the flat array
                is_start = np.zeros(len(itx_col), dtype=int)
                is_start[np.cumsum(counts)[:-1]] = counts[:-1]
                
                # Compute the sequence: start_len, start_len+1, start_len+2...
                turn_len_col = last_card_index + np.arange(len(itx_col)) - np.cumsum(is_start)
                
                # Combine them into the final list of tuples
                return list(zip(itx_col, turn_len_col))
            else:
                return []

        # shuffle
        if not self.reproducible_test:
            # Shuffle the base trajectories twice for maximum entropy
            np.random.shuffle(self.trajectories)
            np.random.shuffle(self.trajectories)
            self.indices = None

        if self.indices is None:
            index_tuples = generate_indices(self.trajectories)
            # indices is a compact NumPy array of int32 (12.8M x 2 takes only ~100MB RAM)
            self.indices = np.array(index_tuples, dtype=np.int32)

        # reset counter
        self.get_item_count = 0

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, batch_indices):
        """
        `batch_indices` is a LIST/ARRAY of 128 indices!
        Example: [102, 5403, 12, 889, ...]
        """

        def digest_batch_indices(batch_indices):
            """
            Returns board_indices, action_indices, trajectory_list
            """
            if self.problem_data:
                # Take the first batch
                length = len(batch_indices)

                # random selecion with replacement
                problem_length = len(self.problem_data["action_indices"])
                indices = random.choices(range(problem_length), k=length)
                action_indices = [self.problem_data["action_indices"][i] for i in indices]
                board_indices = [self.problem_data["board_indices"][i] for i in indices]

                trajectory_list = [self.trajectories[idx] for idx in board_indices] # array[batch] of trajectories
                return board_indices, action_indices, trajectory_list
            else:
                # Vectorized lookup of 128 (board_id, turn_len) pairs
                selected_pairs = np.atleast_2d(self.indices[batch_indices])     # Shape: [batch, 2]
                board_indices = selected_pairs[:, 0]                            # Shape: [batch]
                trajectory_list = [self.trajectories[idx] for idx in board_indices] # array[batch] of trajectories

                if self.reproducible_test:
                    lengths = np.fromiter(map(len, trajectory_list), dtype=np.int64)
                    action_indices = lengths - 1
                    # Simple safety clip to prevent negative indices if a trajectory is empty
                    action_indices = np.clip(action_indices, a_min=0, a_max=None)
                else:
                    action_indices = selected_pairs[:, 1]   # Shape: [batch]
                return board_indices, action_indices, trajectory_list
    
        def generate_sample_batch(batch, action_indices, board_indices):
            """
            batch:  list of trajectory
            action_index: list of indices
            """


            def generate_player_id_of_cards(card_ids):
                # card_ids: 2D tensor of shape (batch_size, 52) containing values from 1 to 52.
                card_id_count = card_ids.size(0)

                # Create a 1D tensor of player IDs for the deal order: [0, 1, 2, 3, 0, ...]
                # Expand it to match the (batch_size, 52) shape
                player_ids = (torch.arange(52, dtype=torch.long, device=self.device) % 4).expand(card_id_count, 52)

                # Initialize an empty output tensor of shape (batch_size, 52)
                card_to_player = torch.empty(card_id_count, 52, dtype=torch.long, device=self.device)

                # Method A: Using 2D advanced indexing
                # Generate row indices to cleanly map the batches
                # row_indices = torch.arange(card_id_count).unsqueeze(-1)
                # card_to_player[row_indices, card_ids] = player_ids

                # OR Method B: Using torch.scatter (more idiomatic for PyTorch)
                # scatter(): Expected dtype int64 for index
                card_to_player.scatter_(dim=1, index=card_ids.long(), src=player_ids)
                return card_to_player

            def catch_illegal_act(act, legal_actions_tensor, state_480d_list, state_hash, batch, bb_state):
                # act = [batch]
                # legal_actions_tensor = [batch, 38]
                masked_act = legal_actions_tensor.gather(1, act.unsqueeze(1).long()).squeeze(1)
                # masked_act = [batch]
                if not (masked_act == False).any():
                    return

                print("Some generate_sample_batch actions are illegal!", self.file_path)
                for index, value in enumerate(masked_act):
                    action = act[index]
                    # print("index", index, value, action, action_indices[index], board_indices[index])
                    if (value == False):
                        print("index in this batch", index)
                        print(f"board_indices[{index}]", board_indices[index])
                        print(f"action_indices[{index}]", action_indices[index])
                        print(f"act[{index}]", action, get_bid_string(action))
                        if action < legal_actions_tensor.shape[1]:
                            print(f"legal_actions_tensor[{index}, {action}]", legal_actions_tensor[index, action], legal_actions_tensor[index, :])
                        else:
                            print(f"{action} exceeds {legal_actions_tensor.shape[1]} !!")
                        print(f"batch.cards[{index}]", batch[index][:52])
                        print(f"batch.bids[{index}]", ", ".join(f"{x} {get_bid_string(x.item()-game.MIN_ACTION)}"for x in batch[index][52:]))
                        print(f"state_hash[{index}]", state_hash[index])
                        print(f"state_480d_list[{index}]")
                        obs = bridge_bidding.split_bridge_observation([state_480d_list[index]])
                        bridge_bidding.print_bridge_observation(obs)
                        print(f"bb_state[{index}]")
                        print("current_player", bb_state.current_player[index])
                        print("history_len", bb_state.history_len[index])
                        print("history", bb_state.history[index])
                        print("")

            # generate_sample_batch MAIN
            num_envs = len(batch)
            bb_state = bridge_bidding.VectorizedBridgeBiddingState(self, num_envs, self.config)
            # first 52 elements are the cards
            player_id_of_cards = generate_player_id_of_cards(batch[:, :52])
            dds_tensor = torch.zeros((num_envs, 20), dtype=torch.int8, device=self.device)
            bb_state.set_deal(player_id_of_cards, dds_tensor)

            # elements after the first 52 are auctions
            max_len = batch.shape[1]
            action_index_tensors = torch.tensor(action_indices, dtype=torch.int32, device=self.device)
            for i in range(52, max_len):
                column_slice = batch[:, i]
                b_slice = torch.where(column_slice >= 0, column_slice - game.MIN_ACTION, column_slice)
                c_slice = torch.where(action_index_tensors < i, self.padding_value, b_slice)
                bb_state.apply_actions(c_slice, check_illegal_actions=False)
                # print(f"after apply_actions [{i}]", c_slice)
                # bb_state.print_history_up_to_len()

            state_480d_list, state_hash = bb_state.observation_480(clone_copy=True)
            legal_actions_tensor = bb_state.legal_actions()

            # target action is the bid after the bidding length
            row_indices = torch.arange(batch.size(0))
            act = batch[row_indices, action_indices+1] - game.MIN_ACTION
            # act = torch.clamp(batch[row_indices, action_indices] - game.MIN_ACTION, min=0)
            catch_illegal_act(act, legal_actions_tensor, state_480d_list, state_hash, batch, bb_state)

            return state_480d_list, \
                act, \
                legal_actions_tensor, \
                bb_state.partner_hand, \
                bb_state.history_len

        # __getitem__ MAIN
        try:
            self.get_item_count += 1
            # TODO debug!!!
            # batch_indices[0] = self.get_item_count % len(self.indices)
            # print("batch_indices", batch_indices)
            board_indices, action_indices, trajectory_list = digest_batch_indices(batch_indices)
            
            # Merge into a single uniform tensor shape (batch_size, max_len_in_batch)
            # Any trajectory shorter than the longest one fills missing steps with 'padding_value'
            padded_batch = pad_sequence(
                trajectory_list, 
                batch_first=True, 
                padding_value=self.padding_value
            )

            # Process the trajectory up to 'action_index'
            observation, action, legal_mask, partner_hand, history_len = generate_sample_batch(padded_batch, action_indices, board_indices)
            return observation, action, legal_mask, partner_hand, history_len
        except Exception as e:
            print(f"Exception __getitem__: {e}")
        return None, None, None, None, None

def load_data_iterator(file_name, config, is_training=True):
    """ 
    Returns an iterator
    Create a data_loader data set for either training or testing
    file_name: Openspiel .txt file from https://console.cloud.google.com/storage/browser/openspiel-data/bridge 
    """
    file_path = os.path.join(config["data_path"], file_name)
    print("load_data_iterator", file_path, is_training)
    log_time_1 = util.log_time("load_data_iterator", file_path, None)

    if not is_training:
        num_indices = None
        max_trajectories = config["max_all_in_one_batch"]   # safety limit
    else:
        num_indices = config["iterations"]*config["batch_size"]/config["epoch_count"]
        max_trajectories = None

    log_time_1 = util.get_perf_time()
    dataset = VectorizedBridgeDataset(config, file_path, num_indices, None,
                    max_trajectories=max_trajectories,
                    reproducible_test=config["reproducible_test"])

    batch_size = config["batch_size"]

    # BatchSampler generates lists of 128 shuffled indices
    batch_sampler = BatchSampler(
        sampler=RandomSampler(dataset),
        batch_size=batch_size,
        drop_last=False
    )
    loader = DataLoader(
        dataset,
        sampler=batch_sampler,
        batch_size=None,        # Disables single-item fetching and default collation
        pin_memory=False,
    )
    log_time_1 = util.log_time(f"created_loader", file_path, log_time_1)
    return iter(loader), loader

def reload_data_iterator(loader):
    loader.dataset.shuffle()
    return iter(loader)

#
# MAIN
#
# Usage: python data_loader.py arg1=val1 arg2=val2
#
if __name__ == "__main__":
    from config import initialize_pnn_sl_config, initialize_enn_sl_config, initialize_epnn_sl_config

    MAX_ITERATION_COUNT = 100

    time_1 = util.log_time("Start time", None, None)
    try:
        config = initialize_epnn_sl_config()
        print("SL config", config)
        train_data_iter, train_data = load_data_iterator(config["data_file_name_train"], config, is_training=True)
        # test_data_iter, test_data = load_data_iterator(config["data_file_name_test"], config, is_training=False)
        iteration_count = min(MAX_ITERATION_COUNT, len(train_data))
        print("iteration_count", iteration_count)
        for i in range(iteration_count):
            try:
                state_480d_list, act, legal_actions_tensor, partner_hand, history_len = next(train_data_iter)
                print("*"*20, "iteration", i)
                print("state_480d_list", state_480d_list.shape, "act", act.shape,
                    "legal_actions_tensor", legal_actions_tensor.shape, 
                    "partner_hand", partner_hand.shape, "history_len", history_len.shape)
            except Exception as err:
                print(f"Application error in iteration {i}: {type(err).__name__} - {err}")

    except Exception as e:
        # see warnings.filterwarnings in environment.py
        # This will print the exact line of code and operator that failed
        print(f"Application error: {type(e).__name__} - {e}")

    util.log_time("End time", time_1, None)