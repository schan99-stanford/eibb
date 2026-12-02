import numpy as np
import jax.numpy as jnp
import pyspiel
#
import util

NUM_ACTIONS = 38
MIN_ACTION = 52     # = PASS
NUM_CARDS = 52
NUM_PLAYERS = 4

# action IDs
PASS = 52
DOUBLE = 53
REDOUBLE = 54

# Derived and Rule-Based Constants
NUM_PASSES_TERMINATION = 3
NUM_PASSES_PASS_OUT = 4
MIN_CONTRACT_ACTION = 55  # 1C (Start of the 35 contract bids)

# player teams
NORTH_SOUTH = [0, 2]

# pyspiel
PHASE_DEAL = 0
PHASE_AUCTION = 1
PHASE_PLAY = 2
PHASE_GAME_OVER = 3

DEALERS = ["N", "E", "S", "W"]
#
TOP_K_ACTIONS = 5  # How many alternative actions to display

def load_pbn_game(game, csv_line):
    """
    game:       pyspiel game of bridge
    csv_line:   one PBN line from the dds_results/*.csv
    return:     state, dds_scores
    """

    def card_to_openspiel_id(suit_char, rank_char):
        """Converts a suit and rank character to OpenSpiel's 0-51 integer ID."""
        # NOTE: This is different from the PDN suit order
        SUIT_ORDER = ['C', 'D', 'H', 'S']  
        RANK_ORDER = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
        suit_id = SUIT_ORDER.index(suit_char)
        rank_id = RANK_ORDER.index(rank_char)
        card_id = rank_id * 4 + suit_id
        return card_id

    def parse_csv_line(csv_line):
        """Parses a raw string line from dds_results_3M.csv into hands and DDS scores."""
        parts = csv_line.strip().split(',')
        first_part = parts[0]
        dds_scores = [int(score) for score in parts[1:]]
        
        # Strip the leading dealer marker 'N:'
        parts = first_part.split(":")
        dealer = DEALERS.index(parts[0])
        print("dealer", dealer, parts[0])
        deal_string = parts[1]
            
        # Split out the 4 individual player hand strings (North, East, South, West)
        hands_pbn = deal_string.split(' ')
        return dealer, hands_pbn, dds_scores

    def force_deal_openspiel(state, dealer, hands_pbn):
        """
        Simulates the OpenSpiel chance-dealing loop.
        Correctly handles the fact that state.current_player() remains -1 during chance nodes.
        """
        PDN_SUIT_ORDER = ['S', 'H', 'D', 'C']  # Spades=0, Hearts=1, Diamonds=2, Clubs=3

        # print("hands_pbn", len(hands_pbn), hands_pbn)
        # convert into 2D array of card_id
        card_ids = [[] for _ in range(len(hands_pbn))]
        # print("card_ids", len(card_ids), card_ids)
        for player_index, player_hand in enumerate(hands_pbn):
            card_ids[player_index] = []
            suits_in_hand = player_hand.split('.')  # [Spades, Hearts, Diamonds, Clubs]
            for suit_id, suit_cards in enumerate(suits_in_hand):
                suit_name = PDN_SUIT_ORDER[suit_id]
                for rank_char in suit_cards:
                    card_id = card_to_openspiel_id(suit_name, rank_char)
                    card_ids[player_index].append(card_id)

        # distribute to 4 players round-robin
        card_deal_step = 0 # loop 13 times
        state = state.replace(current_player=jnp.int32(1)) 
        while state.is_chance_node():
            for player_index, player_hand in enumerate(card_ids):
                legal_cards = state.legal_actions()
                next_card = card_ids[player_index][card_deal_step]
                # Check if this card is available in OpenSpiel's remaining deck pool
                if next_card in legal_cards:
                    # Apply the action to advance OpenSpiel's hidden state machine
                    state.apply_action(next_card)
                else:
                    raise ValueError(f"Cannot deal card {next_card} for player {player_index} at round {card_deal_step}")
            # end for
            card_deal_step += 1

    # load_pbn_game MAIN
    # Create the basic OpenSpiel environment instance
    state = game.new_initial_state()
    # Extract layout hands and the uncompressed raw double-dummy scores matrix
    dealer, hands_pbn, dds_scores = parse_csv_line(csv_line)
    # Inject the customized deal mapping
    force_deal_openspiel(state, dealer, hands_pbn)
    return state, dds_scores


def unit_test():
    # ==========================================
    # RUNNING EXERCISE EXAMPLE
    # ==========================================

    # Provide PBN line string (e.g. from dds_results_3M.csv)
    csv_line_example = "N:JT987.752.A3.J65 AQ542..J52.AT732 .T9863.T8764.K94 K63.AKQJ4.KQ9.Q8,3,4,3,3,2,10,9,10,10,11,2,4,3,3,2,9,9,10,10,11"
    game = pyspiel.load_game("bridge")
    state, dds_scores = load_pbn_game(game, csv_line_example)
    print("csv_line_example", csv_line_example)
    print(state)

    # --- BIDDING PHASE OPENS ---
    print("Dealing completed successfully!")
    print(f"Current Player to Act (Auction opener): {state.current_player()}")
    print(f"Available legal bids (Actions available): {state.legal_actions()}")
    print(f"Synchronized DDS Cheat Sheet array row values are: {dds_scores}")
    print(f"Current phase: {state.current_phase()}")

def get_spiel_observation_480d(state):
    """
    state.observation_tensor(): 571 bits

    First 4 one-hot encoding of the current player's index:
        Index 0: North
        Index 1: East
        Index 2: South
        Index 3: West
    Vulnerability (4 bits): The one-hot encoding of which partnerships are vulnerable.
    Opening Pass (4 bits): Whether each player passed before the opening bid.
    Bidding History (420 bits): A compact representation of all bids, doubles, and redoubles made in the auction.
    Private Hand (52 bits): A 13-hot vector representing the 13 cards held by the player currently making the decision
    Invalid Action Mask: 38 bits.
    Hand/Belief Metadata: 52 bits.
    Contextual Flag: 1 bit (often used to indicate the current player’s turn or terminal state)
    """
    obs_tensor = state.observation_tensor()
    return obs_tensor[4:484]

def parse_spiel_observation(state):
    """
    state.observation_tensor(): 571 bits

    First 4 one-hot encoding of the current player's index:
        Index 0: North
        Index 1: East
        Index 2: South
        Index 3: West
    Vulnerability (4 bits): The one-hot encoding of which partnerships are vulnerable.
    Opening Pass (4 bits): Whether each player passed before the opening bid.
    Bidding History (420 bits): A compact representation of all bids, doubles, and redoubles made in the auction.
    Private Hand (52 bits): A 13-hot vector representing the 13 cards held by the player currently making the decision
    Invalid Action Mask: 38 bits.
    Hand/Belief Metadata: 52 bits.
    Contextual Flag: 1 bit (often used to indicate the current player’s turn or terminal state)
    """
    obs_tensor = state.observation_tensor()
    # print("obs_tensor len", len(obs_tensor))
    return {
        "current_player": obs_tensor[0:4],
        "vulnerability": obs_tensor[4:8],
        "opening_pass": obs_tensor[8:12],
        "bidding_history": obs_tensor[12:432],
        "private_hand": obs_tensor[432:484],
        "invalid_action_mask": obs_tensor[484:522],
        "metadata": obs_tensor[522:570],
        "contextual_flag": obs_tensor[570:571],
    }

def parse_spiel_observation_480d(state_480d):
    """
    state_480d(): 548071 bits

    Vulnerability (4 bits): The one-hot encoding of which partnerships are vulnerable.
    Opening Pass (4 bits): Whether each player passed before the opening bid.
    Bidding History (420 bits): A compact representation of all bids, doubles, and redoubles made in the auction.
    Private Hand (52 bits): A 13-hot vector representing the 13 cards held by the player currently making the decision
    """

    return {
        "vulnerability": state_480d[0:4],       # 4
        "opening_pass": state_480d[4:8],        # 4
        "bidding_history": state_480d[8:428],   # 420
        "private_hand": state_480d[428:480],    # 52 one-hot of current player's cards
    }

def print_spiel_observation_480d(obs_480d):
    ELEM_PER_ROW = 24
    vtype = util.get_var_type_name(obs_480d)
    # print("vtype", vtype, ELEM_PER_ROW)
    if (vtype == "tensor"):
        # torch.set_printoptions(linewidth=ELEM_PER_ROW*8)
        # print(obs_480d.view(-1, ELEM_PER_ROW))

        flat_tensor = obs_480d.flatten()
        # Iterate through the flat tensor in steps of 24
        for i in range(0, len(flat_tensor), ELEM_PER_ROW):
            chunk = flat_tensor[i:i + ELEM_PER_ROW]
            # Print the elements space-separated (or no separator if desired) without commas
            print(*(chunk.tolist()), sep=" ")
    elif (vtype == "list"):
        for i in range(0, len(obs_480d), ELEM_PER_ROW):
            print(*obs_480d[i : i + ELEM_PER_ROW])
    elif (vtype == "np.ndarray"):
        for i in range(0, len(obs_480d), ELEM_PER_ROW):
            print(obs_480d[i : i + ELEM_PER_ROW])
    else:
        print(obs_480d)


def get_spiel_legal_bid_mask(state):
    """
    First 52 are cards
    Last 38 are bids
    """
    return state.legal_actions_mask()[MIN_ACTION:]

def convert_index_to_bid(action):
    """
    Convert 0 to 37 to 52 to 89
    """
    return action + MIN_ACTION

def get_contract(state, is_one_based: bool = True):
    """
    Decodes a Bridge contract index into its constituent components.
    Handles both 0-indexed (0-419) and 1-indexed (1-420) formats.
    """
    index = state.contract_index()

    # 1. Normalize to 0-based for calculation
    idx_0 = index - 1 if is_one_based else index
    
    if idx_0 < 0 or idx_0 > 419:
        print("Invalid contract_index", index)
        return None

    # 2. Extract Double Status (0=Undoubled, 1=Doubled, 2=Redoubled)
    # The index was flattened by multiplying by 3 (the number of double states)
    double_status_idx = idx_0 % 3
    temp = idx_0 // 3

    # 3. Extract Declarer Index (0=North, 1=East, 2=South, 3=West)
    # The clockwise mapping is the standard OpenSpiel/Pgx convention
    declarer_idx = temp % 4
    bid_idx = temp // 4

    # 4. Extract Level and Suit Index from the Bid Index (0-34)
    # BidIndex = (Level - 1) * 5 + SuitIndex
    suit_idx = bid_idx % 5
    level = (bid_idx // 5) + 1

    # Standard Mappings
    SUITS = ["Clubs", "Diamonds", "Hearts", "Spades", "No Trump"]
    PLAYERS = ["North", "East", "South", "West"]
    DOUBLE_TYPES = ["Undoubled", "Doubled", "Redoubled"]

    return {
        # int
        "contract_index": index,
        "double_status_index": double_status_idx,
        "declarer_index": declarer_idx,
        "bid_index": bid_idx,
        "suit_index": suit_idx,
        # str
        "level": level,
        "suit": SUITS[suit_idx],
        "declarer": PLAYERS[declarer_idx],
        "double_status": DOUBLE_TYPES[double_status_idx],
        "contract_string": f"{level}{'NT' if suit_idx == 4 else SUITS[suit_idx]} "
                           f"{DOUBLE_TYPES[double_status_idx]} by {PLAYERS[declarer_idx]}"
    }

# --- Validation with your examples ---
# print(decode_bridge_contract(420)) # Expected: 7NT Redoubled by West
# print(decode_bridge_contract(399)) # Expected: 7S Redoubled by North
# print(decode_bridge_contract(349, is_one_based=False)) # Expected: 6NT Doubled by North

def get_legal_mask_from_history(auction_history):
    """
    Returns a 38-D numpy array of integers (0 or 1).
    Input history uses values in the 52-89 range.
    Returned mask indices (0-37) correspond to (Pass, Double, Redouble, 1C...7NT).
    """
    # Initialize the mask with all illegal (0)
    mask = np.zeros(NUM_ACTIONS, dtype=np.int32)
    
    num_calls = len(auction_history)
    
    # Check for Auction Termination
    if num_calls >= NUM_PASSES_TERMINATION:
        # Case A: 4 passes at start of game (Pass Out)
        if num_calls == NUM_PASSES_PASS_OUT and all(c == PASS for c in auction_history):
            return mask 
        # Case B: 3 consecutive passes after at least one contract has been bid
        if all(c == PASS for c in auction_history[-NUM_PASSES_TERMINATION:]) and \
           any(c >= MIN_CONTRACT_ACTION for c in auction_history):
            return mask

    # PASS is always legal until the auction officially terminates
    # mask = 1 (PASS - NUM_CARDS = 0)
    mask[PASS - NUM_CARDS] = 1
    
    # Track History (Normalizing values to 0-37 for rule logic)
    last_contract_idx = -1
    last_non_pass_idx = -1
    last_non_pass_player = -1
    
    for i, action in enumerate(auction_history):
        # Normalize history value for internal logic comparisons
        norm_idx = action - NUM_CARDS
        
        if action >= MIN_CONTRACT_ACTION: # A contract bid (1C to 7NT)
            last_contract_idx = norm_idx
            last_non_pass_idx = norm_idx
            last_non_pass_player = i % NUM_PLAYERS
        elif action == DOUBLE or action == REDOUBLE:
            last_non_pass_idx = norm_idx
            last_non_pass_player = i % NUM_PLAYERS

    current_player = num_calls % NUM_PLAYERS

    # Legal Contract Bids (Mask Indices 3-37)
    # Subsequent bids must be strictly higher than the previous contract bid [4, 5]
    # The first contract index in the mask is 3 (55 - 52)
    start_bid_mask_idx = max(MIN_CONTRACT_ACTION - NUM_CARDS, last_contract_idx + 1)
    mask[start_bid_mask_idx:NUM_ACTIONS] = 1

    # 5. Legal Double (Mask Index 1)
    # Only legal if an opponent made the last contract bid [6]
    if (last_non_pass_idx + NUM_CARDS) >= MIN_CONTRACT_ACTION:
        if last_non_pass_player % 2 != current_player % 2:
            mask[DOUBLE - NUM_CARDS] = 1

    # 6. Legal Redouble (Mask Index 2)
    # Only legal if an opponent doubled the previous bid [3]
    if (last_non_pass_idx + NUM_CARDS) == DOUBLE:
        if last_non_pass_player % 2 != current_player % 2:
            mask[REDOUBLE - NUM_CARDS] = 1

    return mask

def process_trajectory_slices(trajectory, action_index, vulnerability=[0,0,0,0]):
    """
    Calculates observation and mask directly from trajectory slices.
    trajectory: List of ints (0-51: cards, 52+: bids)
    action_index: The index in the trajectory to stop at (>= 52)
    vulnerability: 4-bit list [N, E, S, W] (0=None, 1=Vuln)
    """
    # 1. Slicing as requested
    deal = trajectory[:NUM_CARDS]
    bids_so_far = trajectory[NUM_CARDS:action_index]
    
    num_bids = len(bids_so_far)
    current_player = num_bids % NUM_PLAYERS
    
    # 2. Build 480-D Observation Tensor [1, 2]
    obs = np.zeros(480, dtype=np.float32)
    
    # [0:4] Vulnerability
    obs[0:4] = vulnerability
    
    # [4:8] Opening Pass Flags (who passed before the first bid?)
    first_bid_idx = next((i for i, b in enumerate(bids_so_far) if b >= MIN_CONTRACT_ACTION), -1)
    limit = num_bids if first_bid_idx == -1 else first_bid_idx
    for i in range(limit):
        obs[4 + (i % NUM_PLAYERS)] = 1

    # Bidding History Blocks (140 bits each) [1]
    # Indices 8:148 (Bids), 148:288 (Doubles), 288:428 (Redoubles)
    last_contract_val = -1
    for i, b in enumerate(bids_so_far):
        player_id = i % NUM_PLAYERS
        if b >= MIN_CONTRACT_ACTION:
            last_contract_val = b
            obs[8 + ((b - MIN_CONTRACT_ACTION) * 4) + player_id] = 1
        elif b == DOUBLE and last_contract_val != -1:
            obs[148 + ((last_contract_val - MIN_CONTRACT_ACTION) * 4) + player_id] = 1
        elif b == REDOUBLE and last_contract_val != -1:
            obs[288 + ((last_contract_val - MIN_CONTRACT_ACTION) * 4) + player_id] = 1

    # [428:480] Own Hand (13-hot vector)
    # OpenSpiel standard: card deal[i] is dealt to player i % 4
    for i, card_idx in enumerate(deal):
        if i % NUM_PLAYERS == current_player:
            obs[428 + card_idx] = 1

    # 3. Calculate 38-D Legal Mask
    mask = get_legal_mask_from_history(bids_so_far)
    
    return obs, mask


"""
state public methods:

'action_to_string', 'action_to_struct', 'actions_to_struct', 'apply_action', 'apply_action_struct', 
'apply_action_with_legality_check', 'apply_actions', 'apply_actions_with_legality_checks', 
'chance_outcomes', 'child', 'clone', 'contract_index', 'current_phase', 'current_player', 
'distribution_support', 'full_history', 'get_action_struct_sampler', 'get_game', 'get_type', 
'history', 'history_str', 'information_state_string', 'information_state_tensor', 
'is_chance_node', 'is_initial_non_chance_state', 'is_initial_state', 'is_mean_field_node', 
'is_player_node', 'is_simultaneous_node', 'is_terminal', 'legal_actions', 'legal_actions_mask', 
'mean_field_population', 'move_number', 'num_distinct_actions', 'num_players', 'observation_string', 
'observation_tensor', 'player_return', 'player_reward', 'possible_contracts', 'private_observation_tensor', 
'public_observation_tensor', 'resample_from_infostate', 'returns', 'rewards', 'score_by_contract', 
'score_for_contracts', 'serialize', 'starting_state', 'starting_state_str', 'string_to_action', 
'struct_to_actions', 'to_dict', 'to_json', 'to_observation_struct', 'to_string', 'to_struct', 
'undo_action', 'update_distribution', 'validate_action_struct', 'write_observation_tensor'

Phase: kDeal, kAuction, kPlay, kGameOver

"""


#
# MAIN
#
# Usage: python sl.py arg1=val1 arg2=val2
#
if __name__ == "__main__":
    unit_test()