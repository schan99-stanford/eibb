# bridge_bidding.py
import sys
from pathlib import Path
import torch
import numpy as np
from typing import List
import traceback
#
import pgx_binary_file
from config import initialize_epnn_rl_config, PGX_TRAIN_FILE
from bridge_game import \
    DENOMINATION_STR, FIRST_BID, NUM_BIDS, NUM_CALLS, NUM_CARDS, NUM_CARDS_PER_HAND, NUM_CARDS_PER_SUIT, \
    NUM_DENOMINATIONS, NUM_OTHER_CALLS, NUM_PARTNERSHIPS, NUM_PLAYERS, NUM_SUITS, PLAYER_STR, RANK_STR, SUIT_STR, \
    BridgePlayer, Calls, Denomination, Phase, PlayerId,Suit, \
    get_bid, get_bid_string, get_bid_level, get_bid_suit, get_card, get_card_string

# initial value of _last_bid before auction begins
BID_NONE = -1   
BIDDER_NONE = -1
HISTORY_NONE = -1
CALL_NONE = -1

NULL_BID = -1

# Max bidding history is roughly 38 actions; 48 is a safe buffer.
MAX_HISTORY_LEN = 48

OBS_LEN = 480

PARTNERSHIP_NS = 0
PARTNERSHIP_EW = 1

VUL_STR = ["Not Vulnerable", "Vulnerable"]

# NUM_CALLS elements, everything is legel except for double and redouble
INITIAL_LEGAL_MASK = [
    True, False, False,  True,  True,  True,  True,  True,  True,  True,
    True,  True,  True,  True,  True,  True,  True,  True,  True,  True,
    True,  True,  True,  True,  True,  True,  True,  True,  True,  True,
    True,  True,  True,  True,  True,  True,  True,  True
]

BASE_TRICK_SCORES = [20, 20, 30, 30, 30]

# From https://www.worldbridge.org/wp-content/uploads/2017/03/2017LawsofDuplicateBridge-paginated.pdf
IMP_CONVERSION_MIN = [
    0,  20, 50, 90, 130, 170, 220, 270, 320, 370,
    430, 500, 600, 750, 900, 1100, 1300, 1500, 1750, 2000,
    2250, 2500, 3000, 3500, 4000,
]

IMP_CONVERSION_MAX = [
    10, 40, 80, 120, 160, 210, 260, 310, 360, 420,
    490, 590, 740, 890, 1090, 1290, 1490, 1740, 1990, 2240,
    2490, 2990, 3490, 3990,
]

IMP_CONVERSION_IMP = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24,
]

# denomination x level-1
# followed by double = x2 and redouble = x4
# these are the per-trick score
SCORE_CONTRACT = [
    [20, 20, 20, 20, 20, 20, 20], # club
    [20, 20, 20, 20, 20, 20, 20], # diamond
    [30, 30, 30, 30, 30, 30, 30], # heart
    [30, 30, 30, 30, 30, 30, 30], # spade
    [40, 30, 30, 30, 30, 30, 30], # notrump
]

# above 100 points x vulnerable
SCORE_GAME_BONUS = [
    [50, 50],       # below 100 contract points
    [300, 500],     # above 100 contract points
]

# [small slam, grand slam] x vulnerable
SCORE_SLAM_BONUS = [
    [500, 750],    # small slam
    [1000, 1500],   # grand slam
]

# denomination x vulnerability x double
OVERTRICK_MINOR = [
    [20, 100, 200], # not vulnerable
    [20, 200, 400], # vulnerable
]
OVERTRICK_MAJOR = [
    [30, 100, 200], # not vulnerable
    [30, 200, 400], # vulnerable
]
SCORE_OVERTRICK = [
    # club
    OVERTRICK_MINOR,
    # diamond
    OVERTRICK_MINOR,
    # heart
    OVERTRICK_MAJOR,
    # space
    OVERTRICK_MAJOR,
    # notrump
    OVERTRICK_MAJOR,
]

# double
SCORE_DOUBLE_BONUS = [
    0, 50, 100
]

# #tricks x vulnerability x double
UNDERTRICK_4_OR_MORE = [
        [50, 300, 600], # not vulnerable
        [100, 300, 600], # vulnerable
    ]

# penalty of each undertrick
SCORE_UNDERTRICK = [
    # 1 tricks
    [
        [50, 100, 200], # not vulnerable
        [100, 200, 400], # vulnerable
    ],
    # 2 tricks
    [
        [50, 200, 400], # not vulnerable
        [100, 300, 600], # vulnerable
    ],
    # 3 tricks
    [
        [50, 200, 400], # not vulnerable
        [100, 300, 600], # vulnerable
    ],
    # 4 tricks
    UNDERTRICK_4_OR_MORE,
    # 5 tricks
    UNDERTRICK_4_OR_MORE,
    # 6 tricks
    UNDERTRICK_4_OR_MORE,
    # 7 tricks
    UNDERTRICK_4_OR_MORE,
    # 8 tricks
    UNDERTRICK_4_OR_MORE,
    # 9 tricks
    UNDERTRICK_4_OR_MORE,
    # 10 tricks
    UNDERTRICK_4_OR_MORE,
    # 11 tricks
    UNDERTRICK_4_OR_MORE,
    # 12 tricks
    UNDERTRICK_4_OR_MORE,
    # 13 tricks
    UNDERTRICK_4_OR_MORE,
]


class VectorizedBridgeBiddingState:

    def __init__(self, dataset:"BridgeDealScoreDataset", num_envs, config, lazy_legal_actions=True):
        device = config["device"]
        double_check = config["double_check_state"]
        self.dataset = dataset
        self.num_envs = num_envs
        self.device = device
        self.double_check = double_check
        self.lazy_legal_actions = lazy_legal_actions
        self._deal_count = 0     # number of card deals

        # constants
        self._base_trick_scores = torch.tensor(BASE_TRICK_SCORES, dtype=torch.int16, device=device)
        # denomination x level-1
        self._score_contract = torch.cumsum(
            torch.tensor(SCORE_CONTRACT, dtype=torch.int16, device=device),
            dim=1
        )
        # above 100 points x vulnerable
        self._score_game_bonus = torch.tensor(SCORE_GAME_BONUS, dtype=torch.int16, device=device)
        # [small slam, grand slam] x vulnerable
        self._score_slam_bonus = torch.tensor(SCORE_SLAM_BONUS, dtype=torch.int16, device=device)
        # denomination x vulnerability x double_index
        self._score_overtrick = torch.tensor(SCORE_OVERTRICK, dtype=torch.int16, device=device)
        # double_index
        self._score_double_bonus = torch.tensor(SCORE_DOUBLE_BONUS, dtype=torch.int16, device=device)
        # #tricks x vulnerability x double
        self._score_undertrick = torch.cumsum(
            torch.tensor(SCORE_UNDERTRICK, dtype=torch.int16, device=device),
            dim=0)
        self._conversion_max_score = torch.tensor(IMP_CONVERSION_MAX, dtype=torch.int16, device=device)

        # Vulnerability: [num_envs, 2] (Dealer, Non-Dealer)
        self._vulnerability = torch.zeros((num_envs, 2), dtype=torch.bool, device=device)

        # Card Ownership: [num_envs, 52]
        self._holder = torch.full((num_envs, NUM_CARDS), -1, dtype=torch.int8, device=device)

        # Double Dummy Table (DDS): [num_envs, 20] (Suit-major: denomination * 4 + Player)
        self._ddt = torch.zeros((num_envs, 20), dtype=torch.int8, device=device)

        # Game Flow and Turn Management
        self._phase = torch.full((num_envs,), Phase.DEAL, device=device)
        # These are all player numbers
        self._current_player = torch.full((num_envs,), PlayerId.CHANCE_PLAYER, dtype=torch.int32, device=device)
        self._dealer = torch.full((num_envs,), BridgePlayer.NORTH, dtype=torch.int32, device=device)

        # initialized to the state of first bid
        self._legal_action_mask = torch.tensor(INITIAL_LEGAL_MASK, dtype=torch.bool, device=self.device).repeat(self.num_envs, 1)

        # History: [env, player, action] so it is 3-dimension
        self._full_history = torch.full((num_envs, MAX_HISTORY_LEN, 2), NULL_BID, dtype=torch.int32, device=device)
        self._history_len = torch.zeros(num_envs, dtype=torch.int64, device=device)

        # Track bidder for each partnership/denomination to determine declarer. Shape: [num_envs, 2, 5]
        self._first_bidder = torch.full((num_envs, NUM_PARTNERSHIPS, NUM_DENOMINATIONS), BIDDER_NONE, device=device)
        self._last_bid = torch.full((num_envs,), BID_NONE, dtype=torch.int8, device=device)
        self._last_bidder = torch.full((num_envs,), BIDDER_NONE, dtype=torch.long, device=device)

        # Bidding Rule Tracking
        self._num_passes = torch.zeros(num_envs, dtype=torch.int8, device=device)

        # Contract: Call is [0-37] starting with pass, double, redouble
        self._current_call = torch.full((self.num_envs,), CALL_NONE, device=device, dtype=torch.int32)
        self._contract_doubled = torch.zeros(num_envs, dtype=torch.int32, device=device) # 0: None, 1: Dbl, 2: RDbl
        self._dbl_at_level = torch.full((self.num_envs, NUM_BIDS), -1, device=device, dtype=torch.int32)
        self._opening_pass = torch.zeros((self.num_envs, NUM_PLAYERS), device=device, dtype=torch.int32)
        self._rdbl_at_level = torch.full((self.num_envs, NUM_BIDS), -1, device=device, dtype=torch.int32)

        # Rewards and Scoring
        self._rewards = torch.zeros((self.num_envs), device=device, dtype=torch.int32)
        self._returns = torch.zeros((num_envs, NUM_PLAYERS), device=device)

        # Generate deterministic random weights for each column
        gen = torch.Generator(device=device).manual_seed(config["hash_random_seed"])
        self._hash_weights = torch.randint(1, 100000, (OBS_LEN,), generator=gen, dtype=torch.int32, device=device)

        # --- PRE-ALLOCATED OFFSET TENSORS TO SUPPORT TRIPLE-FLAT ---
        self._bid_at_level = torch.full((self.num_envs, NUM_BIDS), -1, device=device, dtype=torch.int32)
        self._bid_range = torch.arange(NUM_CALLS, device=device)
        self._bidding_levels = torch.arange(NUM_BIDS, device=device)
        self._env_indices = torch.arange(num_envs, device=device, dtype=torch.int32)
        self._null_obs_buffer = torch.zeros((num_envs, OBS_LEN), device=device, dtype=torch.int32)
        self._p_indices_all = torch.arange(NUM_PLAYERS, dtype=torch.int32, device=device).repeat(self.num_envs)
        self._row_indices_all = torch.arange(self.num_envs * NUM_PLAYERS, dtype=torch.int32, device=device)
        self._row_indices_single = torch.arange(self.num_envs, dtype=torch.int32, device=device)
        self._e_indices_all = self._row_indices_single.repeat_interleave(NUM_PLAYERS)
        self._obs_buffer = torch.zeros((num_envs * NUM_PLAYERS, OBS_LEN), device=device, dtype=torch.int32)
        self._obs_idx_buffer = torch.empty((num_envs, 35), dtype=torch.int32, device=device)
        self._obs_mask_buffer = torch.empty((num_envs, 35), dtype=torch.bool, device=device)
        # It has 3 sections: bid, doubld, redouble
        self._obs_history_triplet = torch.zeros((3, num_envs, 35, 4), dtype=torch.int32, device=device)
        self._obs_hash_sum_buffer = torch.empty((num_envs,), dtype=torch.int32, device=device)
        self._obs_hash_mul_buffer = torch.empty((num_envs, OBS_LEN), dtype=torch.int32, device=device)

        # self._idx_N = torch.arange(self.num_envs, device=self.device).view(self.num_envs, 1, 1)
        # self._idx_35 = torch.arange(35, device=self.device).view(1, 35, 1)
        # self._idx_4 = torch.arange(4, device=self.device).view(1, 1, 4)

        self._rotated_A = torch.empty((self.num_envs, 35, 4), dtype=torch.int32, device=device) # match your A dtype
        self._base_indices = torch.arange(4, dtype=torch.long, device=device).view(1, 1, -1)       # Shape [1, 1, 4]
        self._rolled_indices = torch.empty((self.num_envs, 1, 4), dtype=torch.long, device=device) # Shape [N, 1, 4]


    @property
    def all_terminated(self) -> bool:
        return bool((self._phase == Phase.GAME_OVER).all().item())

    @property
    def current_call(self) -> torch.Tensor:
        return self._current_call

    @property
    def current_player(self) -> torch.Tensor:
        return self._current_player

    @property
    def current_partner(self) -> torch.Tensor:
        return (self.current_player + 2) % 4
    
    @property
    def ddt(self) -> torch.Tensor:
        return self._ddt

    @property
    def deal_count(self) -> int:
        return self._deal_count

    @property
    def declarer(self) -> torch.Tensor:
        partnership = self._last_bidder % 2
        denomination = self._current_call % 5
        return self._first_bidder[self._row_indices_single, partnership, denomination]
    
    @property
    def history(self) -> torch.Tensor:
        return self._full_history

    @property
    def history_len(self) -> torch.Tensor:
        return self._history_len

    @property
    def holder(self) -> torch.Tensor:
        return self._holder

    @property
    def null_obs_buffer(self) -> torch.Tensor:
        return self._null_obs_buffer

    @property
    def partner_hand(self) -> torch.Tensor:
        partner_hand = (self._holder == self.current_partner[:, None]).long()
        if not (torch.sum(partner_hand, dim=1) == 13).all().item():
            print("ERROR: partner_hand does not sum to 13", torch.sum(partner_hand, dim=1), partner_hand)
        return partner_hand

    @property
    def phase(self) -> torch.Tensor:
        return self._phase

    @property
    def rewards(self) -> torch.Tensor:
        return self._rewards

    @property
    def terminated(self) -> torch.Tensor:
        return (self._phase == Phase.GAME_OVER)

    @property
    def terminated_count(self) -> int:
        return int((self._phase == Phase.GAME_OVER).sum().item())

    @property
    def tricks_made(self) -> torch.Tensor:
        denomination = self._current_call % 5
        ddt_flat_idx = (self.declarer.long() * 5) + denomination.long()
        return self._ddt[self._row_indices_single, ddt_flat_idx]
    
    @property
    def vul(self) -> torch.Tensor:
        return self._vulnerability

    @property
    def ready_state(self):
        return {
            "holder": self._holder,
            "history": self._full_history,
            "history_len": self._history_len,
            "current_player": self._current_player,
            "opening_pass": self._opening_pass,
            "bid_at_level": self._bid_at_level,
            "dbl_at_level": self._dbl_at_level, 
            "rdbl_at_level": self._rdbl_at_level, 
        }

    def print_history_up_to_len(self):
        for n in range(self.num_envs):
            k = self._history_len[n]
            print("history", n, ", ".join(map(str, self._full_history[n][:k].tolist())))

    def is_all_pass_bid(self, team: int) -> torch.Tensor:
        # team=0 -> indices [0, 2]
        # team=1 -> indices [1, 3]
        # team_bids = self._full_history[:, team::2, :]
        # check if all are Calls.Pass or NULL_BID
        # Returns a 1D boolean tensor of shape [env]
        # is_all_pass = (team_bids <= 0).all(dim=(1, 2))

        # 1. Create a boolean mask for the chosen team: shape [25000, 48]
        is_team = (self._full_history[:, :, 0] % 2) == team

        # 2. Check if bids are 0 or -1: shape [25000, 48]
        is_invalid_bid = (self._full_history[:, :, 1] == 0) | (self._full_history[:, :, 1] == -1)

        # 3. Check if all team entries in each environment have valid bids
        # If a row belongs to the OTHER team (~is_team), ignore it by treating it as True.
        # Result shape: [25000] (one True/False per environment)
        is_all_pass = (is_invalid_bid | ~is_team).all(dim=1)
        return is_all_pass

    def __format_ddt__(self, env_ddt):
        plist = []
        # for pidx, player in enumerate(PLAYER_STR):
        #     start = pidx * 5
        #     pddt = env_ddt[start:start+5]
        #     plist.append(f"player {player}:" + ",".join( f"{denom}={pddt[didx]}" for didx, denom in enumerate(DENOMINATION_STR)))
        for didx, denom in enumerate(DENOMINATION_STR):
            start = didx * 4
            pddt = env_ddt[start:start+4]
            plist.append(f"denom {denom}:" + ",".join( f"{player}={pddt[pidx]}" for pidx, player in enumerate(PLAYER_STR)))
        return "\n".join(plist)

    def print_ddt(self):
        for n in range(self.num_envs):
            print(self.__format_ddt__(self._ddt[n]))

    def score_to_imp(self, net_rewards) -> torch.Tensor:
        # binary search
        b = torch.bucketize(abs(net_rewards), self._conversion_max_score)
        c = torch.where(net_rewards<0, -b, b)
        return c
                                        
    def set_deal(self, holder_tensor, dds_tensor, envs=None):
        """
        Vectorized initialization with hardcoded defaults.
        - Dealer: Always North (0)
        - Vulnerability: Always None (False, False)
        """
        # A deal specifies the holder of each card and the DDT score
        if envs is None:
            self._holder.copy_(holder_tensor)      # [num_envs, 52] from memmap
            self._ddt.copy_(dds_tensor)            # [num_envs, 20] from memmap

            # These are hard-coded defaults
            self._vulnerability.fill_(False)       # [False, False] = Not Vulnerable
            self._dealer.fill_(BridgePlayer.NORTH)

            # Auction always starts with the dealer (North)
            self._current_player.fill_(BridgePlayer.NORTH)

            # Reset bidding history
            self._full_history.fill_(HISTORY_NONE)  
            self._history_len.zero_()
            self._num_passes.zero_()  
            self._last_bid.fill_(BID_NONE)  
            self._contract_doubled.zero_()  # not 1(DOUBLE) or 2(REDOUBLE)
            self._rewards.zero_()  
            self._phase.fill_(Phase.AUCTION)
            self._deal_count += self.num_envs
        else:
            # print("self._holder", self._holder.dtype, self._holder.shape, self._holder)
            # print("envs", envs.shape, envs)
            # print("holder_tensor", holder_tensor.dtype, holder_tensor.shape, holder_tensor)
            self._holder[envs] = holder_tensor      # [num_envs, 52] from memmap
            self._ddt[envs] = dds_tensor            # [num_envs, 20] from memmap

            # These are hard-coded defaults
            self._vulnerability[envs] = False       # [False, False] = Not Vulnerable
            self._dealer[envs] = BridgePlayer.NORTH

            # Auction always starts with the dealer (North)
            self._current_player[envs] = BridgePlayer.NORTH

            # Reset bidding history
            self._full_history[envs] = HISTORY_NONE
            self._history_len[envs] = 0
            self._num_passes[envs] = 0
            self._last_bid[envs] = BID_NONE
            self._contract_doubled[envs] = 0        # not 1(DOUBLE) or 2(REDOUBLE)
            self._rewards[envs] = 0 
            self._phase[envs] = Phase.AUCTION
            self._deal_count += envs.shape[0]

        # Since all start at the first turn with the same dealer/vuln,
        # the initial masks will be identical for the whole batch.
        self._legal_action_mask = self._legal_actions()

        # print("set_deal: self._phase", self._phase)

    def get_player_hand(self, partner):
        return (torch.tensor(self._holder) == partner).to(torch.float32)

    def _format_hand(self, player: int, mark_voids: bool, deal: np.ndarray) -> List[str]:
        """
        Given one player's cards, return an array of 4 strings organized by suits
        this function does not access any instance variable
        """
        cards = ["", "", "", ""]
        for suit in range(NUM_SUITS):
            cards[suit] += SUIT_STR[suit]
            cards[suit] += ' '
            is_void = True
            for rank in range(NUM_CARDS_PER_SUIT - 1, -1, -1):
                if player == deal[get_card(Suit(suit), rank)]:
                    cards[suit] += RANK_STR[rank]
                    is_void = False
            if is_void and mark_voids:
                cards[suit] = cards[suit] + "none"
        return cards

    def _format_deal(self, holder) -> str:
        """
        Return a string of the four hands of cards

                S JT987
                H 752
                D A3
                C J65
        S K63           S AQ542
        H AKQJ4         H 
        D KQ9           D J52
        C Q8            C AT732
                S 
                H T9863
                D T8764
                C K94

        This function does not access any instance variable
        """

        cards = [[], [], [], []]

        for player in BridgePlayer:
            cards[player] = self._format_hand(player, False, holder)

        column_width = 8
        padding = " " * column_width
        rv = ""
        for suit in range(NUM_SUITS - 1, -1, -1):
            rv += padding + cards[BridgePlayer.NORTH][suit] + "\n"
        for suit in range(NUM_SUITS - 1, -1, -1):
            rv += f"{cards[BridgePlayer.WEST][suit]:8}" + padding + cards[BridgePlayer.EAST][suit] + "\n"
        for suit in range(NUM_SUITS - 1, -1, -1):
            rv += padding + cards[BridgePlayer.SOUTH][suit] + "\n"
        return rv

    def __format_one_env__(self, env_idx):
        """
        Given one environment, return a string of Phase, Next Player, Terminated, Auction, Hands
        env_idx: index of one environment

        --- Environment 0 ---
        Phase: 1 | Next Player: 0 | Terminated: False
        Auction: None
        Hands:
                S JT987
                H 752
                D A3
                C J65
        S K63           S AQ542
        H AKQJ4         H 
        D KQ9           D J52
        C Q8            C AT732
                S 
                H T9863
                D T8764
                C K94
        """
        # Extract Scalar State for the chosen Index
        # We must index into our tensors and use .item() to get Python values
        phase = self._phase[env_idx].item()
        current_player = self._current_player[env_idx].item()
        # is_terminated = self._terminated[env_idx].item()
        is_terminated = self._phase[env_idx] == Phase.GAME_OVER

        # Format the Auction History using bridge_state.py utilities
        # Source 28 provides get_bid_string(bid)
        hist_len = self._history_len[env_idx].item()
        history_players = self._full_history[env_idx, :hist_len, 0].tolist()
        history_actions = self._full_history[env_idx, :hist_len, 1].tolist()
        auction_str = " ".join([get_bid_string(a) for a in history_actions])

        # Format the Hands (Holder Logic)
        hands_display = self._format_deal(self._holder[env_idx])
        # Format the DDT
        ddt_str = self.__format_ddt__(self._ddt[env_idx])
        # Assemble the final string
        return (
            f"--- Environment (env_idx={env_idx}/{self.num_envs}) ---\n"
            f"Phase: {phase} | Next Player: {current_player} | Terminated: {is_terminated}\n"
            f"Auction: {auction_str if auction_str else 'None'}\n"
            f"Hands:\n{hands_display}"
            f"DDT:\n{ddt_str}"
        )
    
    def __repr__(self, env_idx=0):
        """
        Detailed string representation for a specific environment in the batch.
        Defaults to index 0 for standard 'print(state)' calls.
        Returns Batch: {self.num_envs}, Active: {num_active} followed by the given environment
        env_idx: index of one environment
        """
        # Summarize the Batch Status
        # Count how many auctions in the current batch are active vs terminated
        num_active = torch.sum(self._phase != Phase.GAME_OVER).item()
        batch_info = f"VectorizedBridgeBiddingState(Batch: {self.num_envs}, Active: {num_active})\n"
        info = self.__format_one_env__(env_idx)
        return f"{batch_info}" + info

    def _print_history(self, index):
        print("our history[", self._history_len[index].item(), "]:",
            [f"{r[0]}:{get_bid_string(r[1].item())}({r[1]})" for r in self._full_history[index,:self._history_len[index]]])
                    
    def _print_double_check_history(self, index):
        # we
        self._print_history(index)


    def _compare_double_current_player(self):
        pass

    def _compare_double_check_history(self, index=None):
        pass

    def _compare_double_check(self, legal_actions=None):
        """
        legal_actions is [num_envs, 38]
        """
        pass

    @torch.compiler.disable
    def _legal_actions(self):
        """
        Only tested for auction
        Returns a vectorized legal action mask of shape [num_envs, 38].
        1.0 = Legal, 0.0 = Illegal.
        """

        # Initialize a boolean mask [num_envs, 38]
        # Actions: 0=Pass, 1=Dbl, 2=RDbl, 3-37=Bids (1C to 7NT)
        mask = torch.zeros((self.num_envs, NUM_CALLS), dtype=torch.bool, device=self.device)

        # A bid is legal if its index is greater than the self._last_bid
        # We broadcast a range tensor  against the last_bid tensor [num_envs, 1]
        # bid_range [1, NUM_CALLS]
        bid_range = self._bid_range.unsqueeze(0)

        # last_bid_unsqueezed [num_envs, 1]
        # _last_bid is all initialized to -1
        last_bid_unsqueezed = self._last_bid.unsqueeze(1)

        # Explicitly check if no bid has been made (-1) OR if the new bid is higher
        # This ensures all bids are legal if the auction has not yet opened.
        # Note that we need to fix up the first 3 elements afterwards
        mask = (last_bid_unsqueezed == BID_NONE) | (bid_range > last_bid_unsqueezed)

        # Pass (Index 0) is always legal during the auction phase
        mask[:, Calls.PASS] = True

        # Double (Index 1)
        # Legal if: Last bid was by opponents AND current status is Undoubled
        # We track partnerships: (0,2) vs (1,3). get_partnership(p) = p % 2
        current_partnership = self._current_player % 2
        last_bidder_partnership = self._last_bidder % 2 # Must track this in apply_actions

        is_opponent_last_bid = (self._last_bidder != BIDDER_NONE) & (current_partnership != last_bidder_partnership)
        mask[:, Calls.DOUBLE] = is_opponent_last_bid & (self._contract_doubled == Calls.PASS) & (self._last_bid != BID_NONE)

        # Redouble (Index 2)
        # Legal if: Last bid was by our partnership AND current status is Doubled
        is_our_last_bid = (self._last_bidder != BIDDER_NONE) & (current_partnership == last_bidder_partnership)
        mask[:, Calls.REDOUBLE] = is_our_last_bid & (self._contract_doubled == Calls.DOUBLE)
        return mask

    def legal_actions(self, double_check=False, clone=True):
        """
        Returns the legal action mask
        Note that it is an instance variable which can change whenever apply_action or restart_auction is called
        """
        if self.lazy_legal_actions:
            self._legal_action_mask = self._legal_actions()
        elif double_check: 
            # generate a new mask and compare with the old self._legal_action_mask
            mask = self._legal_actions()
            element_mismatch = (mask != self._legal_action_mask)
            if torch.any(element_mismatch):
                print("legal_actions Stack:\n" + "".join(traceback.format_stack()))
                for i, mismatch in enumerate(element_mismatch):
                    if torch.any(mismatch):
                        print("mask_element_mismatch", i, element_mismatch[i])
                        print("mask", i, mask[i])
                        print("self._legal_action_mask", i, self._legal_action_mask[i])
                        self._print_double_check_history(i)
                        self._compare_double_check_history(i)
        if clone:
            return self._legal_action_mask.clone().detach()
        else:
            return self._legal_action_mask

    @torch.compiler.disable
    def get_contract(self):
        # Extract Contract Info
        # _current_call: 0 to 34 -> level: 1 to 7
        level = (self._current_call // 5) + 1

        # denomination: 0=C, 1=D, 2=H, 3=S, 4=NT
        denomination = self._current_call % 5

        # Identify Declarer and Tricks Made
        # contract winning partnership is 0 (NS) or 1 (EW) and determined by the last bidder
        partnership = self._last_bidder % 2

        # Use the denomination and partnership to find who first bid the suit
        # self._first_bidder is [num_envs, 2, 5] who bid the suit first for the winning partnership
        declarer = self._first_bidder[self._row_indices_single, partnership, denomination]

        # Determine Double Multiplier
        # Check if rdbl and dbl tracker has a valid player ID
        is_dbl = (self._dbl_at_level[self._row_indices_single, self._current_call] != CALL_NONE)
        is_rdbl = (self._rdbl_at_level[self._row_indices_single, self._current_call] != CALL_NONE)

        return {
            "level": level,
            "denomination": denomination,
            "partnership": partnership,
            "declarer": declarer,
            "is_dbl": is_dbl,
            "is_rdbl": is_rdbl,
        }

    @torch.compiler.disable
    def get_contract_str(self):
        ctrt = self.get_contract()
        lvl = ctrt["level"]
        str_list = []
        for i, lvl_i in enumerate(lvl):
            if lvl_i > 0:
                d = DENOMINATION_STR[ctrt["denomination"][i]]
                p = PLAYER_STR[ctrt["declarer"][i]]
                x = ""
                if ctrt["is_rdbl"][i]:
                    x = "XX"
                elif ctrt["is_dbl"][i]:
                    x = "X"
                str_list.append(f"{lvl_i}{d}{x} {p}")
            else:
                str_list.append(f"Passed Out")
        return str_list

    @torch.compiler.disable
    def score_up(self):
        """
        Vectorized calculation of Bridge scores for 1,024 environments.
        Focuses on base trick scores (make) and flat penalties (undertricks).
        """
        # Extract Contract Info
        # _current_call: 0 to 34
        # level: 1 to 7
        level = (self._current_call // 5) + 1

        # denomination: 0=C, 1=D, 2=H, 3=S, 4=NT
        denomination = self._current_call % 5

        # Identify Declarer and Tricks Made
        # contract winning partnership is 0 (NS) or 1 (EW) and determined by the last bidder
        partnership = self._last_bidder % 2

        # Use the denomination and partnership to find who first bid the suit
        # self._first_bidder is [num_envs, 2, 5] who bid the suit first for the winning partnership
        # see self.declarer()
        declarer = self._first_bidder[self._row_indices_single, partnership, denomination]

        # Determine Double Multiplier
        # Check if rdbl and dbl tracker has a valid player ID
        is_dbl = (self._dbl_at_level[self._row_indices_single, self._current_call] != CALL_NONE)
        is_rdbl = (self._rdbl_at_level[self._row_indices_single, self._current_call] != CALL_NONE)
        dbl_idx = torch.where(is_rdbl, 2, torch.where(is_dbl, 1, 0))

        # Priority: Redouble (4x) > Double (2x) > Undoubled (1x)
        multiplier = torch.where(is_rdbl, 4, torch.where(is_dbl, 2, 1))

        # 1C = 7 tricks
        tricks_needed = level + 6

        # Calculate the flat index for the 2D DDT [num_envs, 20]
        # use arithmetic to map (player, denomination) to 0-19
        # [declarer, denomination]
        # ddt_flat_idx = (declarer.long() * 5) + denomination.long()
        # [denomination, declarer]
        ddt_flat_idx = (denomination.long() * 4) + declarer.long()

        # Retrieve tricks made using advanced indexing
        # self._ddt: [num_envs, 20(=4 players*5 denominations)]
        # self._row_indices_single: [num_envs] (pre-allocated [0, 1, 2, ...])
        tricks_made = self._ddt[self._row_indices_single, ddt_flat_idx]

        # made vs. not made
        diff = tricks_made - tricks_needed
        is_made = (diff >= 0)

        # Undertricks Logic: -50 per trick if non-vul, -100 if vul (scaled by multiplier)
        # self._vulnerability: [num_envs, 2] (0=NS, 1=EW) dtype=bool
        is_vul = self._vulnerability[self._row_indices_single, partnership].to(torch.long)

        # contract: denomination x level
        # level starts at 1 but index starts at 0
        raw_contract_score = self._score_contract[denomination, level-1]
        bid_contract_score = raw_contract_score * multiplier

        # game_bonus: above_100 x vulnerability
        game_bonus = torch.where(bid_contract_score < 100, self._score_game_bonus[0, is_vul], self._score_game_bonus[1, is_vul])

        # slam_bonus: [small_slam, grand_slam] x vulnerability
        slam_bonus = torch.where(level == 6, # bid small slam
                                 torch.where(
                                    tricks_made >= 12, self._score_slam_bonus[0, is_vul], 0
                                 ),
                                 torch.where(
                                     level == 7, # bid grand slam
                                     torch.where(tricks_made == 13, self._score_slam_bonus[1, is_vul], 0), 
                                     0
                                 )
        )

        # double_index
        double_bonus = self._score_double_bonus[dbl_idx]

        # overtrick: denomination x vulnerability x double
        overtrick = torch.where(diff <= 0, 0, self._score_overtrick[denomination, is_vul, dbl_idx]*diff)

        make_total = bid_contract_score + game_bonus + slam_bonus + double_bonus + overtrick

        # undertrick: #tricks x vulnerability x double
        # diff is -1, -2, ..., index is 0, 1, 2, ...
        undertrick = torch.where(diff < 0, self._score_undertrick[-diff-1, is_vul, dbl_idx], 0)

        # either make_total or -undertrick
        contract_reward = torch.where(is_made, make_total, -undertrick)

        # negate the score if the contract is won by EW
        reverse_score = partnership == PARTNERSHIP_EW
        contract_reward = torch.where(reverse_score, contract_reward * -1, contract_reward)
        # contract reward assigned only if auction finished
        self._rewards = torch.where(self._phase == Phase.GAME_OVER,
            torch.where(self.current_call != CALL_NONE, contract_reward, self._rewards),
            self._rewards)

        # sanity check on the sign of self._rewards
        should_be_positive = ((partnership == PARTNERSHIP_NS) & is_made) | ((partnership == PARTNERSHIP_EW) & ~is_made)
        mistakes = torch.where(should_be_positive, self._rewards < 0, self._rewards > 0)
        if torch.any(mistakes):
            print("SANITY CHECK score_up", "mistakes", mistakes)
            print("SANITY CHECK score_up", "self._current_call", self._current_call)
            print("SANITY CHECK score_up", "self._last_bidder", self._last_bidder)
            print("SANITY CHECK score_up", "partnership", partnership)
            print("SANITY CHECK score_up", "tricks_made", tricks_made)
            print("SANITY CHECK score_up", "tricks_needed", tricks_needed)
            print("SANITY CHECK score_up", "is_made", is_made)
            print("SANITY CHECK score_up", "make_total", make_total)
            print("SANITY CHECK score_up", "undertrick", undertrick)
            print("SANITY CHECK score_up", "reverse_score", reverse_score)
            print("SANITY CHECK score_up", "contract_reward", contract_reward)
            print("SANITY CHECK score_up", "self._rewards", self._rewards)
            print("SANITY CHECK score_up", "should_be_positive", should_be_positive)

        return self._rewards

    @torch.compiler.disable
    # new_apply_actions
    def apply_actions(self, actions, check_illegal_actions=False):
        """
        Only tested for auction
        Vectorized replacement for _apply_bidding_action.
        actions: Tensor of shape [num_envs] containing action IDs (0-37).
        """

        if check_illegal_actions:
            is_legal = self._legal_action_mask[self._row_indices_single, actions]
            if any(~is_legal):
                print("apply_actions:", "actions", actions.shape, actions)
                print("apply_actions:", "is_legal", is_legal.shape, is_legal)
                print("apply_actions:", "self._legal_action_mask", self._legal_action_mask.shape, self._legal_action_mask)
                print("apply_actions Stack:\n" + "".join(traceback.format_stack()))

        in_auction = self._phase == Phase.AUCTION

        # Identify Action Types across the batch
        is_pass = (actions == Calls.PASS) & in_auction
        is_dbl = (actions == Calls.DOUBLE) & in_auction
        is_rdbl = (actions == Calls.REDOUBLE) & in_auction
        is_bid = (actions > Calls.REDOUBLE) & in_auction
        is_not_null_action = is_pass | is_dbl | is_rdbl | is_bid

        # will reset the countdown of 3-passes
        resettable = is_bid | is_dbl | is_rdbl

        # Determine if this is an 'Opening Pass'
        # Logic: It's a pass AND no one has bid yet (first_bidder is still -1)
        is_unopened = (self._first_bidder == BIDDER_NONE).flatten(1).all(dim=1)
        was_opening_pass = is_pass & is_unopened
        
        # Update self._opening_pass [num_envs, 4]
        # We use Advanced Indexing to update only the current player's bit
        self._opening_pass[self._row_indices_single, self.current_player] = torch.where(
            was_opening_pass,
            1, 
            self._opening_pass[self._row_indices_single, self.current_player]
        )

        # Update the 'Active Contract Level' (0-34)
        # This only changes when a new, higher bid is made
        new_bid_level = torch.clamp(actions - Calls.BID_START, min=0)   # Map 3-37 to 0-34
        self._current_call = torch.where(is_bid, new_bid_level, self._current_call)

        # Update Redouble Tracker using the ACTIVE level
        # Use the saved self._current_call, NOT the level_idx derived from 'actions'
        self._rdbl_at_level[self._row_indices_single, self._current_call] = torch.where(
            is_rdbl,
            self.current_player,
            self._rdbl_at_level[self._row_indices_single, self._current_call]
        )

        # Update Double Tracker similarly
        self._dbl_at_level[self._row_indices_single, self._current_call] = torch.where(
            is_dbl,
            self.current_player,
            self._dbl_at_level[self._row_indices_single, self._current_call]
        )

        # Update Bid Tracker (This is where your clamp logic is correct)
        self._bid_at_level[self._row_indices_single, new_bid_level] = torch.where(
            is_bid,
            self.current_player,
            self._bid_at_level[self._row_indices_single, new_bid_level]
        )
        # print("_bid_at_level", new_bid_level, self._bid_at_level)

        # Update Bidding Rules (Passes, Bids, and Doubles)
        # Bids reset the pass count; passes increment it; doubles/redoubles maintain it
        self._num_passes = torch.where(is_pass, self._num_passes + 1,
                                       # is_bid resets to zero, otherwise #passes remains the same
                                       torch.where(resettable, torch.zeros_like(self._num_passes), self._num_passes)
                                       )

        self._contract_doubled = torch.where(is_bid, 
                                             torch.zeros_like(self._contract_doubled),
                                             torch.where(is_rdbl,
                                                         torch.full_like(self._contract_doubled, Calls.REDOUBLE),
                                                         torch.where(is_dbl, 
                                                                     torch.ones_like(self._contract_doubled),
                                                                     self._contract_doubled
                                                        )
                                             )
                                             )

        # Handle Declarer Logic (First to bid the denomination for the partnership)
        partnership = self._current_player % 2

        # denomination = (actions[is_bid] - FIRST_BID) % NUM_DENOMINATIONS
        # Calculate denomination for every env. For non-bids, (actions-3)%5 
        # will produce a dummy index (e.g., -3 % 5 = 2). 
        # This is safe because we filter it out in step 4.
        denomination = (actions - FIRST_BID) % NUM_DENOMINATIONS

        # Retrieve the current first_bidder values for these specific slots
        # Indexing shape: [num_envs, 2, 5] -> [num_envs]
        current_first = self._first_bidder[self._env_indices, partnership, denomination]

        # Condition: It is a bid AND no one from this side has bid this denomination yet
        # AND the environment is still in the AUCTION phase.
        can_update_first = is_bid & (current_first == BIDDER_NONE) & (self._phase == Phase.AUCTION)

        self._first_bidder[self._env_indices, partnership, denomination] = torch.where(
            can_update_first, self._current_player, current_first
        )

        # Update last bid and bidder only if the action is a bid (>=Calls.REDOUBLE)
        # last_bid starts from 0 to 34 (7*5 possibilities)
        self._last_bid = torch.where(is_bid, actions.to(torch.int8), self._last_bid)
        self._last_bidder = torch.where(is_bid, self._current_player, self._last_bidder)

        # Check for Termination (Phase.GAME_OVER)
        # Auction ends on 3 consecutive passes (after a bid)
        is_terminated = (self._num_passes == 3) & (self._last_bidder != BIDDER_NONE) # & (self._current_call != CALL_NONE)
        # or 4 passes (at start)
        is_terminated |= (self._num_passes == 4)

        # remember if any env just terminated
        any_just_finished = torch.any(is_terminated & (self._phase == Phase.AUCTION) & in_auction)

        # Update Phase for finished auctions
        self._phase = torch.where(is_terminated, torch.full_like(self._phase, Phase.GAME_OVER), self._phase)

        # Record History and Advance Player
        # Index 0 = player, Index 1 = action

        self._full_history[self._row_indices_single, self._history_len, 0] = torch.where(
            is_not_null_action,
            self._current_player,
            NULL_BID
        )
        self._full_history[self._row_indices_single, self._history_len, 1] = torch.where(
            is_not_null_action,
            actions.int(),
            NULL_BID
        )
        self._history_len[in_auction] = torch.where(
            is_not_null_action[in_auction],
            self._history_len[in_auction] + 1,  # increment
            self._history_len[in_auction]       # no change
        )

        # Rotate clockwise (N->E->S->W), but stay put if the game is over
        self._current_player = torch.where(in_auction & is_not_null_action,
                                           (self._current_player + 1) % NUM_PLAYERS,
                                           self._current_player)

        # Update score if any env transition from auction to terminated
        if any_just_finished:
            self.score_up()

        # Update Legal Action Mask after applying actions
        if not self.lazy_legal_actions:
            self._legal_action_mask = self._legal_actions()


    @torch.compiler.disable
    def restart_auction(self, reset_everything=False, new_deal=True):

        # update all env where phase is GAME_OVER
        game_over_envs = (self._phase == Phase.GAME_OVER) | reset_everything

        self._current_player[game_over_envs] = BridgePlayer.NORTH
        self._first_bidder[game_over_envs, :, :] = BIDDER_NONE
        self._last_bid[game_over_envs] = BID_NONE
        self._last_bidder[game_over_envs] = BIDDER_NONE
        self._num_passes[game_over_envs] = 0
        self._current_call[game_over_envs] = CALL_NONE
        self._contract_doubled[game_over_envs] = 0
        self._returns[game_over_envs, :] = 0
        self._bid_at_level[game_over_envs, :] = -1
        self._dbl_at_level[game_over_envs, :] = -1
        self._opening_pass[game_over_envs, :] = 0
        self._rdbl_at_level[game_over_envs, :] = -1
        self._rewards[game_over_envs] = 0
        self._full_history[game_over_envs, :, :] = -1
        self._history_len[game_over_envs] = 0
        # initialized to the state of first bid
        self._legal_action_mask[game_over_envs] = torch.tensor(INITIAL_LEGAL_MASK, device=self.device)

        # Do this after resetting the double-check env
        if not new_deal:
            # repeat the same deal: just change self._phase: GAME_OVER -> AUCTION
            self._phase = torch.where(self.phase == Phase.GAME_OVER, Phase.AUCTION, self._phase)
        else:
            terminated_env = (self.phase == Phase.GAME_OVER)
            batch_size = terminated_env.sum().item()
            if batch_size > 0:
                holders, dds_scores = self.dataset.get_random_batch(batch_size=int(batch_size))
                # phase will be set inside
                self.set_deal(holders, dds_scores, envs=terminated_env)


    @torch.compiler.disable
    def observation_480(self, clone_copy=False):
        """
        Returns observation and hash
        Standard: Lockhart+20 (OpenSpiel/Pgx) from https://www.sotets.uk/pgx/bridge_bidding/

        Current player is always player 0
        Current partnership is always partnership 0

        Index 	Description
        obs[0:2] 	Current Partnership Vulnerability
        obs[2:2] 	Other Partnership Vulnerability
        obs[4:8] 	Per player, did this player pass before the opening bid?
        obs[8:4] 	Per player bid 1C
        obs[12:4]   Per player double 1C
        obs[16:20]  Per player redouble 1C
        ... 	...
        obs[416:4] 	Per player bid 7NT
        obs[420:4]   Per player double 7NT
        obs[424:20]  Per player redouble 7NT
        ... 	...
        obs[428:4] 	1-hot if current player holds C2, D2, H2, S2
        ... 	...
        obs[476:4] 	1-hot if current player holds CA, DA, HA, SA

        Full 'Triple-Flat' Vectorized Observation (480-D)
        
        1. NO LOOPS: Uses vectorized indices from __init__.
        2. NO BRANCHES: Conditional logic is handled via pre-computed masks.
        3. NO SCATTER: Uses safe Advanced Indexing for MPS compatibility.
        """
        def generate_hash(obs):
            # Multiply rows by weights and sum using a prime modulus
            # Modulo 2^31 - 1 (Mersenne prime) keeps the math entirely within int32 bounds
            PRIME = 2147483647
            # Perform element-wise multiplication directly into the pre-allocated buffer
            # w is broadcasted across the rows of obs instantly
            torch.mul(obs, self._hash_weights, out=self._obs_hash_mul_buffer)
            # Perform the sum reduction along the columns (dim=1) into your sum_buffer
            torch.sum(self._obs_hash_mul_buffer, dim=1, out=self._obs_hash_sum_buffer)
            # Compute modulo in-place
            self._obs_hash_sum_buffer.remainder_(PRIME)
            # return cloned copy or not
            if clone_copy:
                return obs.clone(), self._obs_hash_sum_buffer.clone()
            else:
                return obs, self._obs_hash_sum_buffer


        def encode_obs_no_output_alloc(in_data, section, trace=False) -> torch.Tensor:
            """
            in_data:    [num_envs,35]
            section:    integer (0, 1, 2)
            """
            if trace:
                print("encode_obs_no_output_alloc#0", "in_data", in_data)
            # Reuse the pre-allocated buffers.
            torch.ge(in_data, 0, out=self._obs_mask_buffer)
            if trace:
                print("encode_obs_no_output_alloc#1", "_obs_mask_buffer", self._obs_mask_buffer)
            torch.clamp(in_data, min=0, out=self._obs_idx_buffer)
            if trace:
                print("encode_obs_no_output_alloc#2", "_obs_idx_buffer", self._obs_idx_buffer)

            out_triplet = self._obs_history_triplet[section]
            out_triplet.zero_()
            out_triplet.scatter_(dim=-1, index=self._obs_idx_buffer.unsqueeze(-1).long(), value=1)
            if trace:
                print("encode_obs_no_output_alloc#3", "out", out_triplet)

            # Calculate indices in-place inside the preallocated tensor
            # No new memory allocation happens here
            torch.remainder(self._base_indices + self.current_player.view(-1, 1, 1), 4, out=self._rolled_indices)

            # Expand the index tensor using views (memory-free) to match A's dimension
            expanded_indices = self._rolled_indices.expand(self.num_envs, 35, 4)

            # Perform the highly optimized gather directly into the preallocated output
            # note that we cannot output immediately back to the input tensor
            torch.gather(out_triplet, dim=-1, index=expanded_indices, out=self._rotated_A)
            if trace and (section == 0):
                print("rotated_A", self._rotated_A)
                print("out_triplet", out_triplet)

            # Clear the one-hot values for A == -1.
            self._rotated_A.mul_(self._obs_mask_buffer.unsqueeze(-1))
            if trace:
                print("encode_obs_no_output_alloc#4", "out", out_triplet)
            # copy back
            self._obs_history_triplet[section].copy_(self._rotated_A)
            return self._rotated_A

        # observation_tensor MAIN
        num_rows = self.num_envs
        e_indices = self._row_indices_single # [0, 1, 2, ..., 1023]
        p_indices = self.current_player      # Current acting seat per table
        # rows = self._row_indices_single      # [0, 1, 2, ..., 1023]

        # --- Initialize variables ---
        # obs [num_envs, 480]
        obs = self._obs_buffer[:num_rows].fill_(0.0)
        current_partnership = self._current_player % 2
        other_partnership = (current_partnership + 1) % 2

        # --- Vulnerability (Bits 0-3) ---
        ptr = 0
        obs[:, ptr+self._vulnerability[e_indices, current_partnership]] = 1
        ptr += 2
        obs[:, ptr+self._vulnerability[e_indices, other_partnership]] = 1
        ptr += 2

        # --- Opening Pass (Bits 4-7) ---
        # Per player, did they pass before the opening bid? [1]
        last = ptr + 4
        obs[:, ptr:last] = self._opening_pass[e_indices]
        ptr = last

        # --- Fixed-Position Bidding History (Bits 8-427) ---
        # 35 contract levels (1C to 7NT) * 12 bits per level = 420 bits [1]
        # bit_idx calculation: 8 + (level * 12) + (player * 3) + {0:bid, 1:dbl, 2:rdbl}
        bid_history_len = 7 * 5 * 3 * 4     # =420
        
        encode_obs_no_output_alloc(self._bid_at_level, 0)
        encode_obs_no_output_alloc(self._dbl_at_level, 1)
        encode_obs_no_output_alloc(self._rdbl_at_level, 2)

        # convert [3, 1024, 35, 4] -> [1024, 35, 4, 3] -> [1024, 420]
        obs[:, 8:428].copy_(self._obs_history_triplet.permute(1, 2, 0, 3).reshape(self.num_envs, bid_history_len))

        # --- Current Player Hand (Bits 428-479) ---
        # The 52-bit (13-hot) vector indicating the cards held by the player [1]
        # self._holder: [num_envs, 52] where each value is the player index (0-3)
        # p_indices: [num_rows] (either current_player or [0,1,2,3...] sequence)

        ptr += bid_history_len  # =428
        last = ptr + 52         # =479
        obs[:, ptr:last] = (self._holder[e_indices] == p_indices.unsqueeze(1))

        # Returns obs[num_envs, 480], hash[num_envs]
        return generate_hash(obs)

def split_bridge_observation(obs_tensor):
    """
    Splits a 480-D observation tensor into a structured dictionary of integers

    Index 	Description
    obs[0:4] 	Vulnerability
    obs[4:8] 	Per player, did this player pass before the opening bid?
    obs[8:20] 	Per player played bid, double, redouble against 1♧
    ... 	...
    obs[416:428] 	Per player played bid, double, redouble against 7NT
    obs[428:480] 	13-hot vector indicating the cards we hold
    """
    data_list = []
    for one_obs in obs_tensor:
        # Convert the entire tensor to a standard Python list
        obs = one_obs.flatten().tolist()

        if len(obs) != OBS_LEN:
            raise ValueError(f"Expected {OBS_LEN} elements, got {len(obs)}")

        data = {}

        # Vulnerability (Bits 0-3)
        # one-hot encoding
        data['vulnerability'] = {
            'current_partnership_vul': obs[0:2], 
            'opponent_partnership_vul': obs[2:2]
        }
        # Opening Pass (Bits 4-7)
        data['opening_pass'] = obs[4:8]

        # Bidding History (Bits 8-427)
        bidding_history = {}
        for index in range(8, 428, 12):
            level = (index // 60) + 1
            # denomination: 0=C, 1=D, 2=H, 3=S, 4=NT
            denomination = index // 12 % 5
            bid = get_bid_string(get_bid(level, Denomination(denomination)))
            bidding_history[bid] = {
                    'bids': obs[index:index+4],
                    'doubles': obs[index+4:index+8],
                    'redoubles': obs[index+8:index+12],
                }
        data['bidding_history'] = bidding_history
        # Private Hand (Bits 428-479)
        data['private_hand'] = obs[428:480]
        data_list.append(data)
    return data_list

def print_bridge_observation(obs_dict_list):
    """
    Prints the split observation dictionary in a human-understandable format.
    """
    def list_to_seat_names(lst):
        SEATS = ["Current Player", "LHO", "Partner", "RHO"]
        return SEATS[lst.index(1)] if 1 in lst else ""

    def list_to_vulnerability(lst):
        # Vulnerability Logic: is Non-Vul, is Vul
        return VUL_STR[lst.index(1)] if 1 in lst else ""

    for obs_dict in obs_dict_list:
        print("==== Bridge Observation Summary ====")
        vul = obs_dict['vulnerability']
        print(f"  Current Side: {list_to_vulnerability(vul['current_partnership_vul'])}")
        print(f"  Opponent Side: {list_to_vulnerability(vul['opponent_partnership_vul'])}")

        # Bidding History
        # Relative seats: 0=Current, 1=LHO, 2=Partner, 3=RHO
        print("\nBidding History (by relative player):")
        print("Opening Pass", list_to_seat_names(obs_dict["opening_pass"]))
         
        for bid, details in obs_dict['bidding_history'].items():
            if not all(value == 0 for value in details.values()):
                dstr = ""
                for k,v in details.items():
                    if not all(value == 0 for value in v):
                        dstr += f"{k}: {list_to_seat_names(v)} "
                if dstr:
                    print(bid, dstr)

        # Private Hand
        # Map the 52 bits to card strings
        hand_bits = obs_dict['private_hand']
        cards = [get_card_string(i) for i in range(52) if hand_bits[i] == 1]
        print(f"\nPrivate Hand ({len(cards)} cards):")
        print(f"  {' '.join(cards)}")
        print("====================================")


class BridgeDealScoreDataset:
    def __init__(self, bin_path, total_rows, config):
        # Load the memmap
        self.data = pgx_binary_file.load_bridge_memmap(bin_path, total_rows)
        self.total_rows = total_rows
        self.config = config

    def get_random_batch(self, batch_size=1024):
        """
        Retrieves a random batch of games for the auto_reset wrapper.
        """
        # Generate random indices for the 100 million rows
        indices = np.random.randint(0, self.total_rows, size=batch_size)
        
        # Extract data (O(1) random access via memmap)
        batch = self.data[indices]
        
        # Convert to PyTorch Tensors for the M2 Max GPU
        # First 52 bytes: The card 'holder' array (who has which card)
        holders = torch.from_numpy(batch[:, :52].astype(np.int8)).to(self.config["device"])
        
        # Next 20 bytes: The DDS results (Suit-major: denomination * 4 + Player)
        dds_scores = torch.from_numpy(batch[:, 52:].astype(np.int8)).to(self.config["device"])
        
        return holders, dds_scores

    def next_bidding_state(self, batch_size):
        """
        sets all deals in one call
        """
        holders, dds_scores = self.get_random_batch(batch_size)
        state = VectorizedBridgeBiddingState(self, batch_size, self.config)
        state.set_deal(holders, dds_scores)
        return state


def make_dataset(config, cnfg_item):
    file_path = config[cnfg_item]
    parts = Path(file_path).stem.split("_")
    rows = int(parts[-1].replace("R", ""))
    print("make_dataset", file_path, "rows=", rows)
    return BridgeDealScoreDataset(file_path, rows, config)

#
# MAIN
#
# Usage: python bridge_bidding.py npy_file
#
if __name__ == "__main__":
    try:
        torch.Tensor.__repr__ = lambda self: str(self.detach().cpu().numpy())

        # if len(sys.argv) < 2:
        #     raise ValueError("Missing required command-line argument.  "+
        #                      "Usage: python bridge_bidding.py npy_file")

        # Naming convention: row count is embedded in the file name
        file_path = sys.argv[1] if (len(sys.argv) >= 2) else PGX_TRAIN_FILE
        parts = Path(file_path).stem.split("_")
        rows = int(parts[-1].replace("R", ""))
        config = initialize_epnn_rl_config()

        if False:
            # check score_up
            config["double_check_state"] = True
            dataset = BridgeDealScoreDataset(file_path, rows, config)
            print(f"Successfully processed file {file_path} with {rows} rows")
            BATCH_SIZE = NUM_BIDS * 2 * 3
            state = dataset.next_bidding_state(BATCH_SIZE)
            # set contracts
            i = 0
            for bid in range(NUM_BIDS):
                for vul in [0, 1]:
                    for dbl in [1,2,4]:
                        denom = bid % 5
                        state._first_bidder[i, :, denom] = 0
                        state._last_bidder[i] = 0
                        state._current_call[i] = bid
                        state._vulnerability[i, 0] = vul
                        state._vulnerability[i, 1] = vul
                        if dbl == 2:
                            state._dbl_at_level[i, bid] = 1
                        elif dbl == 4:
                            state._rdbl_at_level[i, bid] = 1
                        state._phase[i] = Phase.GAME_OVER
                        i += 1
            print("contracts created")
            # score
            for tricks_made in range(NUM_CARDS_PER_HAND+1):
            # for tricks_made in [0]:
                print("test tricks_made", tricks_made)
                state._ddt[:, :] = tricks_made
                state.score_up()

        if True:
            dataset = BridgeDealScoreDataset(file_path, rows, config)
            print(f"Successfully processed file {file_path} with {rows} rows")
            BATCH_SIZE = 1 # no more than 4
            state = dataset.next_bidding_state(BATCH_SIZE)
            print("state done")

        if True:
            # obs1, obs1_hash = state.observation_480(clone_copy=False)
            # print("obs1", obs1_hash, obs1)
            # terminated_env = torch.tensor([False,True])
            holders, dds_scores = state.dataset.get_random_batch(batch_size=int(BATCH_SIZE))
            print("holders", holders.shape, holders)
            # state.set_deal(holders, dds_scores, envs=terminated_env)
            state.set_deal(holders, dds_scores)
            print("num_envs", state.num_envs)
            # obs2, obs2_hash = state.observation_480(clone_copy=False)
            # print("obs2", obs2_hash, obs2)
            cards_per_player = []
            for player in range(4):
                # print("where", (holders == player).int())
                cards_per_player.append((holders[0] == player).int().tolist()) 
                print("cards_per_holder", player, cards_per_player[player])

        if True:
            bidding_actions = torch.zeros(BATCH_SIZE, dtype=torch.int64, device=config["device"])
            trajectory = [3,4,5,6,7]
            ddt = torch.zeros((1,20), dtype=torch.int64, device=config["device"])
            for ddtricks in range(14):
                ddt.fill_(ddtricks)
                state._ddt = ddt
                # print("*"*20, "state._ddt", state._ddt)
                for level in range(7):
                    # print("*"*10, "level", level)
                    for traj_len in range(len(trajectory)):
                        # print("="*10, "traj_len", traj_len)
                        for CLOSING in [
                            [0,0,0],
                            [1,0,0,0],
                            [1,2,0,0,0],
                        ]:
                            state.restart_auction(reset_everything=True, new_deal=False)
                            contract = None
                            contractor = None
                            zero_count = 0
                            player = 0
                            for act in trajectory[:traj_len+1] + CLOSING:
                                if (act == 0):
                                    zero_count += 1
                                if (act >= 3):
                                    bid = act + level*5
                                else:
                                    bid = act
                                # print("bid", bid, get_bid_string(bid), state.current_player)
                                bidding_actions.fill_(bid)
                                state.apply_actions(bidding_actions)
                                if bid >= 3:
                                    contract = bid
                                    contractor = player
                                    # print("declarer", bid, state.declarer)
                                player = (player + 1) % 4
                            tricks_needed = level+7
                            lc = len(CLOSING)
                            if lc == 3:
                                db = "none"
                            elif lc == 4:
                                db = "double"
                            else:
                                db = "redouble"
                            if (state.declarer[0] != contractor):
                                msg = {contractor}
                            else:
                                msg = ""
                            print("declarer", state.declarer, "contractor", contractor, "contract", contract, 
                                  get_bid_string(contract), get_bid_level(contract), get_bid_suit(contract),
                                "ddtricks", ddtricks, "tricks_needed", tricks_needed, "tricks_made", state.tricks_made, 
                                "tricks_delta", state.tricks_made-tricks_needed, "rewards", state.rewards, "db", db)
        
        if False:
            # check observation
            bidding_actions = torch.zeros(rows, dtype=torch.int64, device=config["device"])
            print("bidding_actions", bidding_actions.shape)
            #
            p4 = state.current_player
            action = 3 # 1C
            print("\n", "----"*10, action, get_bid_string(action), state.current_player)
            for i in range(BATCH_SIZE):
                bidding_actions[i] = action + i
            state.apply_actions(bidding_actions)
            actions4 = state.legal_actions(clone=True)
            obs4, obs4_hash = state.observation_480(clone_copy=False)
            obs4_clone, obs4_clone_hash = state.observation_480(clone_copy=True)
            print("obs4", state.current_player, obs4_hash, obs4.shape)
            print_bridge_observation(split_bridge_observation(obs4))
            #
            p5 = state.current_player
            action +=5 # 2C
            print("\n", "----"*10, action, get_bid_string(action), state.current_player)
            for i in range(BATCH_SIZE):
                bidding_actions[i] = action + i
            state.apply_actions(bidding_actions)
            actions5 = state.legal_actions(clone=True)
            obs5, obs5_hash = state.observation_480(clone_copy=False)
            print("obs5", state.current_player, obs5_hash, obs5.shape)
            #
            actions_delta = actions4 != actions5
            if torch.any(actions_delta):
                print("actions has changed")
                print("actions4", actions4.shape, actions4)
                print("actions5", actions5.shape, actions5)
            else:
                print("actions")
                print("actions4", actions4.shape, actions4)

            print("\n", "----"*10, "Compare obs4 - obs5")
            obs_delta = obs4 - obs5
            if torch.any(obs_delta):
            # if torch.any(obs_delta != 0).item():
                print("obs4 ands obs5 are different", obs4_hash, obs5_hash)

            else:
                print("obs4 ands obs5 are the same", obs4_hash, obs5_hash)
            print("\nobs4", obs4_hash, obs4.shape)
            print_bridge_observation(split_bridge_observation(obs4))
            print("\nobs5", obs5_hash, obs5.shape)
            print_bridge_observation(split_bridge_observation(obs5))

            print("\n", "----"*10, "Compare obs4_clone - obs5")
            obs_delta = obs4_clone - obs5
            if torch.any(obs_delta):
                print("obs4_clone ands obs5 are different", obs4_clone_hash, obs5_hash)

            else:
                print("obs4_clone ands obs5 are the same", obs4_clone_hash, obs5_hash)
            print("\nobs4_clone", obs4_clone_hash)
            print_bridge_observation(split_bridge_observation(obs4_clone))
            print("\nobs5", obs5_hash)
            print_bridge_observation(split_bridge_observation(obs5))

        if False:
            # check bidding
            legal_actions = state.legal_actions(clone=False)
            print("legal_actions", "AUCTION start", legal_actions.sum().item()/BATCH_SIZE, legal_actions)
            bidding_actions = torch.zeros(BATCH_SIZE, dtype=torch.int64, device=config["device"])
            FIRST_CALL = 3
            # LAST_CALL = 38
            LAST_CALL = 20
            #for a in range(FIRST_CALL, LAST_CALL, 1):
            for a in [0, 12, 0, 0, 0]:
                print("****"*10, "apply action", a, get_bid_string(a), state.current_player)
                bidding_actions.fill_(a)  
                state.apply_actions(bidding_actions)
                print("apply_actions done")
                legal_actions = state.legal_actions(clone=False)
                print("legal_actions", a, get_bid_string(a), "#allowed", int(legal_actions.sum().item()/BATCH_SIZE))
                print(legal_actions)
                print("rewards", state.rewards)
                print("current_call", state.current_call)
                print("phase", state.phase)
                print("self._contract_doubled", state._contract_doubled)

        if False:
            # starting observation
            obs_vector, obs_hash = state.observation_480()
            print("----"*10, "obs_vector", obs_vector.shape, "current_player", state.current_player)
            struct = split_bridge_observation(obs_vector)
            # print_bridge_observation(struct)
            
            player = state.current_player[0]
            gt = cards_per_player[player]
            ph = struct[0]["private_hand"]
            if not (gt == ph):
                print("!!!! cards not equal", player)
                print("cards_per_player", gt)
                print("private_hand", ph)
                mismatch_indices = [i for i, (x, y) in enumerate(zip(gt, ph)) if x != y]
                for i in mismatch_indices:
                    print("mismatch", i, gt[i], ph[i])
            else:
                print("private_hand validated", player)

            # bidding
            bidding_actions = torch.zeros(BATCH_SIZE, dtype=torch.int64, device=config["device"])
            last_bid = None
            for a in [3,4,5,6,7,1,2,0,0,0,0,0,0,0]:
                bid_string = get_bid_string(a)
                bidder = state.current_player.tolist()[0]
                print("****"*10, "apply action", a, bid_string, state.current_player)
                
                # obs_vector, obs_hash = state.observation_480()
                # print("obs_vector", a, obs_vector.shape)
                # struct = split_bridge_observation(obs_vector)
                # print_bridge_observation(struct)
                bidding_actions.fill_(a)
                print("bidding_actions", bidding_actions.shape, bidding_actions)
                state.apply_actions(bidding_actions)
                legal_actions = state.legal_actions(clone=False)
                print("bid", a, bid_string, "by bidder", bidder)
                print("legal_actions count", int(legal_actions.sum().item()/BATCH_SIZE))
                print("legal_actions", legal_actions.shape, legal_actions)
                print("current_player", state.current_player)
                print("current_partner", state.current_partner)
                print("holder", state.holder)
                print("partner_hand", state.partner_hand)
                print("check partner hand", state.holder * state.partner_hand) 
                print("ddt", state.ddt)
                print("history", state.history.shape)
                print("history_len", state.history_len)
                print("declarer", state.declarer)
                print("rewards", state.rewards)
                print("current_call", state.current_call)
                print("phase", state.phase)
                print("terminated", state.terminated)
                print("terminated_count", state.terminated_count)

                obs_vector, obs_hash = state.observation_480()
                print("----"*10, "obs_vector", a, obs_vector.shape, "current_player", state.current_player)
                struct = split_bridge_observation(obs_vector)
                # print_bridge_observation(struct)

                # validate observation
                player = state.current_player.tolist()[0]
                print("player", player, "bidder", bidder)

                # cards
                gt = cards_per_player[player]
                ph = struct[0]["private_hand"]
                if not (gt == ph):
                    print("!!!! cards not equal", player)
                    print("cards_per_player", gt)
                    print("private_hand", ph)
                    mismatch_indices = [i for i, (x, y) in enumerate(zip(gt, ph)) if x != y]
                    for i in mismatch_indices:
                        print("mismatch", i, gt[i], ph[i])
                else:
                    print("private_hand validated", player)
                # bidding history
                if (a >= NUM_OTHER_CALLS) and (a <= NUM_CALLS):
                    bid = struct[0]["bidding_history"][bid_string]
                    print("bid", bid_string, bidder, bid)
                    last_bid = a
                elif (last_bid is not None):
                    last_bid_string = get_bid_string(last_bid)
                    bid = struct[0]["bidding_history"][last_bid_string]
                    print("last_bid_string", bid_string, last_bid_string, bidder, bid)

            state.restart_auction()
            print("after restart_auction")
            print("phase", state.phase)
            print("current_player", state.current_player)
            print("rewards", state.rewards)

    except Exception as e:
        print("An exception occurred", e)
