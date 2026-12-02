# pgx_binary_file.py
#
import numpy as np
import pandas as pd
import os
import sys
from pathlib import Path
#
from bridge_game import Suit, get_card
from config import DATASET_DIR

def parse_pbn_to_openspiel(pbn_str):
    """
    Converts PBN hand string to 52 integers using OpenSpiel/Pgx encoding.
    OpenSpiel Encoding: Card = Rank * 4 + Suit
    Suits: Spades=0, Hearts=1, Diamonds=2, Clubs=3
    Ranks: 2=0, 3=1, ..., A=12
    Directly generates the 52-element ownership (holder) array.
    Index = Card ID (0-51), Value = Player ID (0-3).
    """
    # Remove dealer prefix (e.g., 'N:') and split by player
    _, hands_data = pbn_str.split(':')
    hands = hands_data.strip().split(' ')

    rank_map = {'2':0, '3':1, '4':2, '5':3, '6':4, '7':5, '8':6, '9':7, 'T':8, 'J':9, 'Q':10, 'K':11, 'A':12}

    # PBN suit order is typically Spades, Hearts, Diamonds, Clubs
    suit_map = {0:Suit.SPADES, 1:Suit.HEARTS, 2:Suit.DIAMONDS, 3:Suit.CLUBS}

    # Initialize holder array for 52 cards
    holder = np.zeros(52, dtype=np.uint8)

    for player_id, hand_str in enumerate(hands):
        suits = hand_str.split('.')
        for suit_idx, suit_cards in enumerate(suits):
            for rank_char in suit_cards:
                # Calculate Card ID (0-51)
                card_id = get_card(suit_map[suit_idx], rank_map[rank_char])
                # holder(card_id) -> player_id
                holder[card_id] = player_id # Assign player to this card
    # matches _holder in bridge_state.py
    return holder


def create_bridge_memmap(csv_path, bin_path, total_rows, suit_major_order=True):
    """
    Reads a CSV and generates a binary file using numpy.memmap.
    Row format: [52 card bytes][20 DDS score bytes] = 72 bytes.
    suit_major_order=True matches _ddt in bridge_state.py
    """
    # 1. Initialize the binary file shell with memmap
    # dtype='uint8' keeps the file size small (1 byte per value)
    mem_array = np.memmap(bin_path, dtype='uint8', mode='w+', shape=(total_rows, 72))

    chunk_size = 100000 # Adjust based on your RAM (M2 Max can handle more)
    current_row = 0

    print(f"Starting conversion of {csv_path}...")

    # 2. Process CSV in chunks to avoid memory overflow
    LABELS = [
        "Hand", 
        "N/C", "N/D", "N/H", "N/S", "N/NT", 
        "E/C", "E/D", "E/H", "E/S", "E/NT", 
        "S/C", "S/D", "S/H", "S/S", "S/NT", 
        "W/C", "W/D", "W/H", "W/S", "W/NT"
    ]
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size, header=None, names=LABELS):
        for index, row in chunk.iterrows():
            if (row['Hand'] == 'Hand'):
                # Found header row again
                continue
            # Parse the hand into 52 integers
            cards = parse_pbn_to_openspiel(row['Hand'])

            # Extract the 20 DDS scores from the CSV columns
            # CSV Order: [N/C, N/D, N/H, N/S, N/NT, E/C, E/D...] (Player-major)
            dds_scores = row[1:21].values.astype(np.uint8)
            
            if suit_major_order:
                # Reshape to (4 Players, 5 Strains)
                # Transpose to (5 Strains, 4 Players) to match Suit-major order
                # Flatten back to 20 elements
                dds_scores = dds_scores.reshape(4, 5).T.flatten()

            # 3. Concatenate and write to the specific row in the memmap
            combined_row = np.concatenate([cards, dds_scores])
            mem_array[current_row] = combined_row

            current_row += 1
            if current_row >= total_rows:
                break

        # print(f"Processed {current_row}/{total_rows} rows...", end='\r')
        if current_row >= total_rows:
            break

    # 4. Finalize the file
    mem_array.flush()
    columns = mem_array.shape[1]
    print("mem_array", mem_array.shape, current_row)
    del mem_array # Close the map to ensure all data is written
    return current_row, columns

def load_bridge_memmap(bin_path, total_rows):
    """
    Maps the binary file from disk to a virtual numpy array.
    Each row is 72 bytes: 52 for card holders + 20 for DDS scores.
    """
    # mode='r' ensures the dataset is read-only to prevent accidental corruption
    mmap_data = np.memmap(
        bin_path, 
        dtype='uint8', 
        mode='r', 
        shape=(total_rows, 72)
    )
    return mmap_data

#
# MAIN
#
# Usage: python3 pgx_binary_file.py 3M
#
if __name__ == "__main__":

    INPUT_DIR = f"{DATASET_DIR}/dds_results/"
    BINARY_DIR = f"{DATASET_DIR}/dds_binary"
    FILES = {
        "1": {
            "row_count": 1,
            "file_name": "test_1.csv",
        },
        "2": {
            "row_count": 2,
            "file_name": "test_2.csv",
        },
        "3": {
            "row_count": 2,
            "file_name": "test_3.csv",
        },
        "4": {
            "row_count": 4,
            "file_name": "test_4.csv",
        },
        "8": {
            "row_count": 8,
            "file_name": "test_8.csv",
        },
        "16": {
            "row_count": 16,
            "file_name": "test_16.csv",
        },
        "64": {
            "row_count": 64,
            "file_name": "test_64.csv",
        },
        "256": {
            "row_count": 256,
            "file_name": "test_256.csv",
        },
        "1024": {
            "row_count": 1024,
            "file_name": "test_1024.csv",
        },
        "131072": {
            "row_count": 131072,
            "file_name": "test_131072.csv",
        },
        "262144": {
            "row_count": 262144,
            "file_name": "test_262144.csv",
        },
        "524288": {
            "row_count": 524288,
            "file_name": "test_524288.csv",
        },
        "1048576": {
            "row_count": 1048576,
            "file_name": "test_1048576.csv",
        },
        "500K": {
            "row_count": 500000,
            "file_name": "dds_results_500K.csv",
        },
        "3M": {
            "row_count": 3000000,
            "file_name": "dds_results_3M.csv",
        },
        "10M": {
            "row_count": 10000000,
            "file_name": "dds_results_10M.csv",
        },
        "100M": {
            "row_count": 100000000,
            "file_name": "dds_results_100M.csv",
        },
    }
    if len(sys.argv) < 2:
        print("Usage: python pgx_data.py 3M")
    elif sys.argv[1] not in FILES:
        print(f"Unknown file_key {sys.argv[1]}")
    else:
        try:
            file_entry = FILES[sys.argv[1]]

            # row count
            expected_rows = file_entry["row_count"]

            # input file name
            input_file_name = Path(file_entry["file_name"])
            input_file = os.path.join(INPUT_DIR, input_file_name)
            print("input_file", input_file)

            # output file name
            fp = Path(file_entry["file_name"])
            mmap_name = fp.with_stem(f"{fp.stem}_R{expected_rows}")
            new_name = mmap_name.with_suffix(".npy")
            output_file = os.path.join(BINARY_DIR, new_name)
            print("output_file", output_file)

            # get back the actual number of rows processed
            rows, columns = create_bridge_memmap(input_file, output_file, expected_rows)
            if (rows != file_entry["row_count"]):
                print(f"Processed row count {rows} does not match expected row count {expected_rows}")
            else:
                print(f"Successfully save binary file {output_file} with rows {rows}")
                m = load_bridge_memmap(output_file, expected_rows)
                if (m.shape[0] != expected_rows):
                    print("load_bridge_memmap verification failed:", "row_count", "expected=", expected_rows, "actua=", m.shape[0])
                elif (m.shape[1] != columns):
                    print("load_bridge_memmap verification failed:", "column_count", "expected=", columns, "actua=", m.shape[1])
                else:
                    print("load_bridge_memmap verification succeeded:", "loaded_shape=", m.shape)
        except Exception as e:
            print("An exception occurred", e)

