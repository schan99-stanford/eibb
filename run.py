# run.py
#
import torch
from pathlib import Path
import os
import sys
import json
from typing import Optional
import csv
import math
from typing import NamedTuple
from collections import defaultdict
#
# from config import _initialize_rl_config
import load_sl


class DuplicateReward(NamedTuple):
    model1: str
    model2: str
    rewards: torch.Tensor


class TrainingRun:

    def __init__(self, config):
        self.config = config
        self.run_dir = os.path.join(config["log_path"], config["exp_name"])
        self.model_dir = os.path.join(self.run_dir, self.config["save_model_path"])
        self.model_file_prefix = config["model_file_prefix"]
        self.model_file_ext = ".pt"
        self.bad_model_suffix = "-bad"
        # this is a list of DuplicateReward objects
        self._duplicate_rewards = []
        self._team_stats = defaultdict(lambda: [0, 0])

    def get_save_model_dir(self):
        return self.model_dir

    def generate_model_file_name(self, index, good_quality=True):
        """
        Returns a model file name (without the directory path)
        """
        suffix = self.model_file_ext
        if not good_quality:
            suffix = self.bad_model_suffix + suffix
        idx = f"{index:08}" if isinstance(index, int) else index
        return f"{self.model_file_prefix}{idx}{suffix}"

    def save_model(self, mdl, index, good_quality=True, file_name=None):
        """
        Save model state_dict to file
        Create directory if not exists
        mdl     PyTorch model
        index   string or integer
        """
        if not self.config["save_model"]:
            return None
        dir_path = Path(self.model_dir)
        # Recursively create directories if they don't exist
        dir_path.mkdir(parents=True, exist_ok=True)
        # write model state dictionary to file
        if file_name is None:
            file_name = self.generate_model_file_name(index, good_quality)
        model_file_path = os.path.join(self.model_dir, file_name)
        torch.save(mdl.state_dict(), model_file_path)
        print("saved learner_model", good_quality, model_file_path)
        return model_file_path
    
    def full_model_file_path(self, file_name=None):
        return file_name if bool(os.path.dirname(file_name)) else os.path.join(self.model_dir, file_name)

    def load_model(self, file_name, mdl):
        """
        Load model as PyTorch file
        Create directory if not exists
        """
        model_file_path = self.full_model_file_path(file_name)
        if mdl.__class__.__name__ == "EnnPnn":
            mdl.load_weights_from_file(model_file_path)
        else:
            load_sl.load_pnn_model_from_file(self.config, model_file_path, model=mdl)
        return mdl

    def list_saved_models(self, include_bad=False):
        """
        Returns a list of file names without directory, e.g., ['params-00000000.pt']
        """
        def include_bad_models(path):
            return path.startswith(self.model_file_prefix) and path.endswith(self.model_file_ext)
        def exclude_bad_models(path):
            return include_bad_models(path) and not path.endswith(self.bad_model_suffix+self.model_file_ext)

        dir_path = Path(self.model_dir)
        if not dir_path.is_dir():
            return []
        if include_bad:
            return sorted([path for path in os.listdir(self.model_dir) if include_bad_models(path)])
        else:
            return sorted([path for path in os.listdir(self.model_dir) if exclude_bad_models(path)])

    def get_last_model_index(self) -> tuple[Optional[int], Optional[str]]:
        """
        Returns an index and a file name
        """
        # flist returns in reverse order
        flist = self.list_saved_models(include_bad=True)
        if len(flist) == 0:
            return None, None
        fname = flist[-1]
        fnum = flist[-1].removeprefix(self.model_file_prefix).removesuffix(self.model_file_ext).removesuffix(self.bad_model_suffix)
        try:
            return int(fnum), fname
        except ValueError:
            print(f"Cannot extract index from file name {fname}")
            return None, fname

    def clear_model_zoo(self):
        count = 0
        for file_name in self.list_saved_models(include_bad=True):
            file_path = Path(os.path.join(self.model_dir, file_name))
            if file_path.is_file():
                file_path.unlink()
                # print("clear_model_zoo removed", file_path)
                count += 1
        # print(f"clear_model_zoo removed {count} files")
        return count

    def save_config(self):
        """
        Write from dictionary to file
        """
        class DeviceEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, torch.device):
                    return str(obj)  # Convert torch.device to string
                return super().default(obj)

        # save_config MAIN
        try:
            if self.config["config_file"]:
                dir_path = Path(self.run_dir)
                # Recursively create directories if they don't exist
                dir_path.mkdir(parents=True, exist_ok=True)
                filename = os.path.join(self.run_dir, self.config["config_file"])
                if filename:
                    with open(filename, "w") as f:
                        json.dump(self.config, f, indent=4, cls=DeviceEncoder)
                    print(f"Config saved to {filename}")
                    return filename
        except Exception as e:
            print("save_config error", self.config["config_file"], e)
        #
        print("Config not saved")
        return None

    def load_config(self):
        """
        Load from file to dictionary
        """
        class DeviceDecoder(json.JSONDecoder):
            def __init__(self, *args, **kwargs):
                super().__init__(object_hook=self.device_decoder, *args, **kwargs)

            def device_decoder(self, dct):
                key = "device"
                if key in dct and isinstance(dct[key], str):
                    dct[key] = torch.device(dct[key])
                return dct
        
        # load_config MAIN
        try:
            if self.config["config_file"]:
                cf = self.config["config_file"]
                filename = os.path.join(self.run_dir, self.config["config_file"])
                file_path = Path(filename)
                if file_path.is_file():
                    with open(filename, "r") as f:
                        config = json.load(f, cls=DeviceDecoder)
                    config["config_file"] = cf
                    self.config = config
                    print(f"Config loaded from file {filename}")
        except Exception as e:
            print("load_config error", self.config["config_file"], e)
        #
        print("Config not loaded")
        return self.config

    def _save_training_history(self, cnfg_name, loss_info, also_csv=False):
        """
        Save training session history to file
        """
        def save_to_csv(data, file_name):
            # data is a list of dictionary
            if len(data) > 0:
                full_file_path = os.path.join(self.run_dir, file_name)
                headers = data[-1].keys()
                with open(full_file_path, mode="w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=headers)
                    writer.writeheader()  # Writes the header row
                    writer.writerows(data)  # Writes all data rows
                return full_file_path
            return None

        # _save_training_history MAIN
        dir_path = Path(self.run_dir)
        # Recursively create directories if they don't exist
        dir_path.mkdir(parents=True, exist_ok=True)
        filename = os.path.join(self.run_dir, self.config[cnfg_name])
        if filename:
            # Combine the data into one structure
            session_data = {
                "loss_info": loss_info,
            }
            with open(filename, "w") as f:
                json.dump(session_data, f, indent=4)
            print(f"training history JSON saved to {filename}")
            if also_csv:
                csv_f = self.config[cnfg_name].replace(".json", ".csv")
                filename = save_to_csv(loss_info, csv_f)
                print(f"training history CSV saved to file {filename}")
        else:
            print("Training history not saved")

    def save_rl_training_history(self, loss_info, also_csv=False):
        return self._save_training_history("rl_training_history_file", loss_info, also_csv=also_csv)

    def save_sl_training_history(self, loss_info, also_csv=False):
        return self._save_training_history("sl_training_history_file", loss_info, also_csv=also_csv)

    def _load_training_history(self, cnfg_name, sanitize_values=True):
        """
        Return one history object
        """
        def sanitize(lst):
            return [
                record for record in lst 
                if not any(isinstance(v, (int, float)) and math.isinf(v) for v in record.values())
            ]

        # load_rl_training_history MAIN
        if self.config[cnfg_name]:
            filename = os.path.join(self.run_dir, self.config[cnfg_name])
            file_path = Path(filename)
            # Check if the path is specifically an existing file
            if file_path.is_file():
                with open(filename, "r") as f:
                    history = json.load(f)
                # print(f"RL training history loaded from file {filename}")
                if sanitize_values:
                    for k in history:
                        history[k] = sanitize(history[k])
                        # one-time upgrade
                        for d in history[k]:
                            if "opponent_model_name" not in d:
                                d["opponent_model_name"] = ""
                return history
            else:
                print(f"RL training history file path {filename} is invalid")
        else:
            print("RL training history file not found")
        # default return
        return None

    def load_rl_training_history(self, sanitize_values=True):
        return self._load_training_history("rl_training_history_file", sanitize_values=sanitize_values)

    def load_sl_training_history(self, sanitize_values=True):
        return self._load_training_history("sl_training_history_file", sanitize_values=sanitize_values)

    def _add_to_team_stats(self, dr:DuplicateReward):
        # each team only has one row in _team_stats
        imp = int(torch.sum(dr.rewards).item())
        count = dr.rewards.shape[0]
        if (dr.model1 == dr.model2) and (imp != 0):
            # self-play but rewards is not zero
            print("!!!! self-play has non-zero rewards", dr.model1, imp, dr.rewards)
        else:
            # not self-play
            # print("_add_to_team_stats before", dr.model1, self._team_stats[dr.model1], imp, count)
            self._team_stats[dr.model1][0] += imp
            self._team_stats[dr.model1][1] += count
            # print("_add_to_team_stats after", dr.model1, self._team_stats[dr.model1])

            # Team 2 stats (inverse of Team 1's IMP result)
            # print("_add_to_team_stats before", dr.model2, self._team_stats[dr.model2], -imp, count)
            self._team_stats[dr.model2][0] -= imp
            self._team_stats[dr.model2][1] += count
            # print("_add_to_team_stats after", dr.model2, self._team_stats[dr.model2])


    def register_duplicate_reward(self, model1, model2, rewards):
        dr = DuplicateReward(model1.name_version, model2.name_version, rewards)
        # record the raw data
        self._duplicate_rewards.append(dr)
        # summarize and update _team_stats
        self._add_to_team_stats(dr)

    def print_duplicate_rewards(self):
        """
        generate output in CSV format
        """
        for dp in self._duplicate_rewards:
            print(",".join([
                dp.model1, 
                dp.model2, 
                f"{dp.rewards.float().mean().item():.4f}",
                f"{dp.rewards.float().max().item():.4f}",
                f"{dp.rewards.float().min().item():.4f}",
                f"{dp.rewards.shape[0]}",
                ]))

    def print_team_stats(self):
        """
        generate output in CSV format
        """
        for team, stats in self._team_stats.items():
            print(",".join([
                team,
                str(stats[0]), # IMP
                str(stats[1]), # competition count
                ]))

    def rank_duplicate_rewards(self):
        """
        Ranks bridge teams from an incomplete league based on match results.
        Returns:
        list of dicts: Ordered leaderboard from highest rank to lowest.
        """
        # print("rank_duplicate_rewards")
        # self.print_team_stats()
        leaderboard = []
        for team, (total_imps, matches) in self._team_stats.items():
            # Calculate the average performance per match to handle missing games fairly
            avg_imp = total_imps / matches if matches > 0 else 0
            # print("team_stats", team, total_imps, matches, avg_imp)
            leaderboard.append({
                "team": team,
                "matches_played": matches,
                "total_net_imp": total_imps,
                "avg_imp_per_match": round(avg_imp, 2)
            })
            
        # Sort primarily by Avg IMP per match, secondarily by total net IMPs
        leaderboard.sort(key=lambda x: (x["avg_imp_per_match"], x["total_net_imp"]), reverse=True)
        
        # Add explicit rank numbers
        for rank, entry in enumerate(leaderboard, start=1):
            entry["rank"] = rank
            
        return leaderboard

    def save_duplicate_rewards(self):
        """
        Write from dictionary to file
        """
        class RewardsEncoder(json.JSONEncoder):
            def default(self, obj):
                # Each record output like this:
                # [ "params-00000012.pt", "params-00000004.pt", [0,10,0,...,0]]
                if isinstance(obj, torch.Tensor):
                    return obj.cpu().tolist()
                return super().default(obj)

        # save_config MAIN
        cnfg_name = "duplicate_rewards_file"
        try:
            if self.config[cnfg_name]:
                dir_path = Path(self.run_dir)
                # Recursively create directories if they don't exist
                dir_path.mkdir(parents=True, exist_ok=True)
                filename = os.path.join(self.run_dir, self.config[cnfg_name])
                if filename:
                    with open(filename, "w") as f:
                        json.dump(self._duplicate_rewards, f, indent=4, cls=RewardsEncoder)
                    print(f"Duplicate rewards saved to {filename}")
                    return filename
        except Exception as e:
            print("save_duplicate_rewards error", self.config[cnfg_name], e)
        #
        print("Duplicate rewards not saved")
        return None

    def load_duplicate_rewards(self):
        try:
            cnfg_name = "duplicate_rewards_file"
            if self.config[cnfg_name]:
                filename = os.path.join(self.run_dir, self.config[cnfg_name])
                file_path = Path(filename)
                # Check if the path is specifically an existing file
                if file_path.is_file():
                    with open(filename, "r") as f:
                        raw_data = json.load(f)
                    self._duplicate_rewards.clear()
                    self._team_stats.clear()
                    for row in raw_data:
                        # Reconstruct the NamedTuple and cast the list back to a PyTorch tensor
                        reward_obj = DuplicateReward(
                            model1 = row[0],
                            model2 = row[1],
                            rewards = torch.tensor(row[2]),
                        )
                        self._duplicate_rewards.append(reward_obj)
                        self._add_to_team_stats(reward_obj)
                    print(f"Duplicate rewards loaded from file {filename}.  Record count=", len(self._duplicate_rewards))
                    # self.print_duplicate_rewards()
                    # print("Team stats re-generated")
                    # self.print_team_stats()
                else:
                    print(f"Duplicate rewards file path {filename} is invalid")
            else:
                print("Duplicate rewards file not found")
        except Exception as e:
            print("load_duplicate_rewards error", e)

    def resume_from_last_run(self, learner_model, opponent_model):
        latest_model_index, latest_model_file = self.get_last_model_index()
        # print("latest_model_index", latest_model_index)
        # print("latest_model_file", latest_model_file)
        if (latest_model_index is not None) and (latest_model_file is not None):
            # load last model from zoo to learner
            self.load_model(latest_model_file, learner_model)
            self.load_duplicate_rewards()
            history = self.load_rl_training_history()
            loss_info_history = []
            if history is not None:
                loss_info_history = history["loss_info"]
                print("restored training history length", len(loss_info_history))
                if len(loss_info_history) > 0:
                    last_loss_info = loss_info_history[-1]
                    if "opponent_model_name" in last_loss_info:
                        opp_name = last_loss_info["opponent_model_name"]
            return latest_model_index, loss_info_history
        return None, []

    def load_latest_model(self, learner_model):
        latest_model_index, latest_model_file = self.get_last_model_index()
        # print("latest_model_index", latest_model_index)
        # print("latest_model_file", latest_model_file)
        if (latest_model_index is not None) and (latest_model_file is not None):
            # load last model from zoo to learner
            self.load_model(latest_model_file, learner_model)
            return latest_model_index, latest_model_file
        return None, []

# may be removed in the future
# def one_time_upgrade():
#     # one-time upgrade
#     config = _initialize_rl_config()
#     trun = TrainingRun(config)
#     history = trun.load_rl_training_history()
#     if (history is not None):
#         loss_info_history = history["loss_info"]
#         loss_info_history_len = len(loss_info_history)
#         if (loss_info_history_len > 0):
#             first = loss_info_history[0]
#             if ("reward_avg" in first):
#                 print("loss_history already contains reward_avg")
#             elif ("reward_avg" in history):
#                 reward_avg_list = history["reward_avg"]
#                 reward_avg_list_len = len(reward_avg_list)
#                 # reward_avg must be shorter than loss_info_history
#                 if (reward_avg_list_len <= loss_info_history_len):
#                     multiple = loss_info_history_len // reward_avg_list_len
#                     index = 0
#                     for iteration, reward in enumerate(reward_avg_list):
#                         for i in range(index, index+multiple):
#                             loss_info_history[i]["reward_avg"] = reward
#                             loss_info_history[i]["iteration"] = iteration
#                         index += multiple
#                     trun.save_rl_training_history(loss_info_history, reward_avg_list)
#                 else:
#                     print(f"reward_avg {reward_avg_list_len} is longer than loss_info {loss_info_history_len}")
#             else:
#                 print("history file has no reward_avg")
#         else:
#             print("loss_info_history is zero-length")
#     else:
#         print("history file is empty")
