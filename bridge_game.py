# bridge_game.py
#
from enum import IntEnum

NUM_BIDS = 35  # 1C, 1D ... 7S, 7NT
NUM_CALLS = 38
NUM_CARDS = 52
NUM_CARDS_PER_HAND = 13
NUM_CARDS_PER_SUIT = 13
NUM_DENOMINATIONS = 5
NUM_OTHER_CALLS = 3  # pass, double, redouble
NUM_PARTNERSHIPS = 2
NUM_PLAYERS = 4
NUM_SUITS = 4

DENOMINATION_STR = "CDHSN"
LEVEL_STR = "-1234567"
PLAYER_STR = "NESW"
RANK_STR = "23456789TJQKA"
SUIT_STR = "CDHS"

class Phase(IntEnum):
    DEAL = 0
    AUCTION = 1
    GAME_OVER = 2

class BridgePlayer(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3

class Calls(IntEnum):
    PASS = 0
    DOUBLE = 1
    REDOUBLE = 2
    BID_START = 3  # Bids start at 1C (ID 3) and go to 7NT (ID 37)

FIRST_BID = 3               # Calls.BID_START

class Denomination(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3
    NO_TRUMP = 4

class Suit(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3

class PlayerId(IntEnum):
    CHANCE_PLAYER = -1
    TERMINAL_PLAYER = -2
    INVALID_PLAYER = -3

# bid
def get_bid_level(bid: int) -> int:
    return 1 + (bid - NUM_OTHER_CALLS) // NUM_DENOMINATIONS

def get_bid_suit(bid: int) -> Denomination:
    return Denomination((bid - NUM_OTHER_CALLS) % NUM_DENOMINATIONS)

def get_bid(level: int, denomination: Denomination) -> int:
    return (level - 1) * NUM_DENOMINATIONS + denomination + FIRST_BID

def get_bid_string(bid: int) -> str:
    try:
        if bid < Calls.PASS:
            return "Null"
        if bid == Calls.PASS:
            return "Pass"
        if bid == Calls.DOUBLE:
            return "Dbl"
        if bid == Calls.REDOUBLE:
            return "RDbl"
        bid_level = get_bid_level(bid)
        if bid_level >= len(LEVEL_STR):
            return f"Invalid bid {bid} level {bid_level}"
        bid_suit = get_bid_suit(bid)
        if bid_suit >= len(DENOMINATION_STR):
            return f"Invalid bid {bid} suit {bid_suit}"
        return LEVEL_STR[bid_level] + DENOMINATION_STR[bid_suit]
    except Exception as err:
        return f"Invalid bid {bid} err {err}"

# card
def get_card_suit(card: int) -> Suit:
    return Suit(card % NUM_SUITS)

def get_card_rank(card: int) -> int:
    """
    get the rank of the card, 0 represents "2"

    Args:
        card: the card

    Returns: the rank

    """
    return card // NUM_SUITS

def get_card(suit: Suit, rank: int):
    return rank * NUM_SUITS + suit

def get_card_string(card: int):
    return SUIT_STR[get_card_suit(card)] + RANK_STR[get_card_rank(card)]