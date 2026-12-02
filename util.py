import torch
import numpy as np
import time
from datetime import datetime
import mmap
import os
import math

def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps:0")
    else:
        return torch.device("cpu")

def now_without_msec():
    return datetime.now().replace(microsecond=0)

def now_mdHM():
    return datetime.now().strftime("%m%d%H%M")

# debugging tools
def get_var_type_name(v):
    if (torch.is_tensor(v)):
        return("tensor")
    if isinstance(v, list):
        return("list")
    if isinstance(v, np.ndarray):
        return("np.ndarray")
    return type(v).__name__

def get_perf_time():
    return time.perf_counter()

def log_time(tag, details, time_1, time_2=None):
    """
    Returns time.perf_counter
    time_1  time.perf_counter
    time_2  time.perf_counter
    """
    try:
        LABEL = "time"
        if time_2 is None:
            time_2 = get_perf_time()
        # print header
        if time_1 is None:
            if tag is None:
                print(",".join([
                    LABEL,
                    "Task",
                    "Iteration",
                    "Duration",
                    "Now",
                    "Counter"
                ]))
            else:
                print(",".join([
                    LABEL,
                    str(tag),
                    "" if details is None else str(details),
                    "",
                    "",
                    ""
                ]))
            return time_2
        if (tag is not None) or (details is not None):
            # print timer row
            now = datetime.now()
            d = time_2 - time_1
            print(",".join([
                LABEL,
                "" if tag is None else str(tag),
                "" if details is None else str(details),
                f"{d:.4f}",
                str(now_without_msec()),
                f"{time_2:.4f}"
            ]))
        return time_2
    except Exception as e:
        print(f"Exception log_time: {e}")
    return 0

def count_file_lines(filepath):
    # Handle empty file exception for macOS/Linux safely
    if os.path.getsize(filepath) == 0:
        return 0
        
    with open(filepath, "rb") as f:
        # length=0 maps the entire file automatically on macOS
        with mmap.mmap(f.fileno(), length=0, access=mmap.ACCESS_READ) as mm:
            num_lines = 0
            # 3. Native reading loop utilizes macOS virtual memory page-cache
            while mm.readline():
                num_lines += 1
            return num_lines

# Feature Engineering Logic (480-dimensional binary vector)
# Follows the standard design of OpenSpiel and Pgx
# Captures the state of a bidding moment in a 488-int array
def get_observation(deal, auction):
    """
    Constructs the 480-element binary input feature vector.
    - obs[0:4]: Vulnerability (Standardized as 'neither vulnerable' in dataset [4])
    - obs[4:8]: Record of players who passed before the opening bid
    - obs[8:148]: Bid history (35 bids * 4 players)
    - obs[148:288]: Double history (35 bids * 4 players)
    - obs[288:428]: Redouble history (35 bids * 4 players)
    - obs[428:480]: 13-hot vector for the current player's hand
    Input:
    - deal is an array of 52 card_id
    - auction is array of action history (0-37, 0=Pass, 1=Dbl, 2=Rdbl, 3+=Bids)
    """
    obs = np.zeros(480, dtype=np.float32)
    
    # Vulnerability: Default to 'none' (0,0,0,0) as per WBridge5 dataset specs
    obs[0:4] = 0.0

    # auction starts with player 0
    current_player_idx = len(auction) % 4
    
    # Current player's hand: Extract 13 cards from the 52-card deal (round-robin)
    # Indices 428-479 represent cards 0-51
    player_hand = deal[current_player_idx::4]   # every 4 elements
    for card_id in player_hand:
        obs[428 + card_id] = 1.0

    # Auction History Processing
    # Actions: 0=Pass, 1=Double, 2=Redouble, 3-37=Contract Bids (1C to 7NT) [5]
    for i, action in enumerate(auction):
        acting_player = i % 4
        if action == 0: # Pass
            if i < 4: # Only record passes before the opening bid [1]
                obs[4 + acting_player] = 1.0
        elif 3 <= action <= 37: # Contract Bid
            bid_idx = action - 3
            obs[8 + (bid_idx * 4) + acting_player] = 1.0
        elif action == 1: # Double
            # Locate the most recent contract bid to index the double
            last_bid = [a for a in auction[:i] if 3 <= a <= 37][-1] - 3
            obs[148 + (last_bid * 4) + acting_player] = 1.0
        elif action == 2: # Redouble
            last_bid = [a for a in auction[:i] if 3 <= a <= 37][-1] - 3
            obs[288 + (last_bid * 4) + acting_player] = 1.0
            
    return obs

def calculate_hamming_score_per_hand(logits, targets, threshold=0.0):
    """
    Calculates the Hamming Score (Jaccard Index) for multi-label card prediction as a tensor
    
    Args:
        logits: Model outputs before sigmoid, shape (batch_size, 52)
        targets: Binary ground truth labels, shape (batch_size, 52)
        threshold: The logit threshold for a positive prediction. 
                0.0 in logit-space is equivalent to 0.5 in sigmoid probability-space.
    """
    # 1. Binarize the model predictions (1.0 if confident, 0.0 otherwise)
    preds = (logits >= threshold).float()
    
    # 2. Calculate Intersection: True Positives (where both preds and targets are 1)
    intersection = (preds * targets).sum(dim=1)  # Shape: (batch_size,)
    
    # 3. Calculate Union: Total unique cards guessed or true
    # Using logical OR operation via clamped addition
    union = torch.clamp(preds + targets, min=0.0, max=1.0).sum(dim=1)  # Shape: (batch_size,)
    
    # 4. Handle edge case: if Union is 0 (model predicted nothing and hand was empty), 
    # score is 1.0. Otherwise, divide intersection by union.
    # (Since hands always have 13 cards, union will never be 0, but this is good practice)
    return torch.where(union > 0, intersection / union, 1.0)
     

def calculate_hamming_score(logits, targets, threshold=0.0):
    hamming_score_per_hand = calculate_hamming_score_per_hand(logits, targets, threshold)
    # Return the average score across the entire batch
    return hamming_score_per_hand.mean().item()


def scatter_count(indices, values, config):
    """
    indices:    tensor of integer indices
    values:     tensor of numbers
    """
    # Compute the sum of V grouped by H
    num_classes = math.ceil(indices.max().item()) + 1
    sum_V = torch.zeros(num_classes, dtype=values.dtype, device=config["device"]).scatter_add_(0, indices, values)

    # Count the occurrences of each index in H
    counts = torch.bincount(indices, minlength=num_classes).clamp(min=1) # clamp avoids division by zero

    # Compute the average
    mean_V = sum_V / counts
    # Output: tensor([33.3333, 35.0000, 40.0000]) -> (10+30+60)/3, (20+50)/2, 40/1
    return(mean_V) 
