import argparse

import chess.pgn


def count_games(pgn_path):
    count = 0
    with open(pgn_path, "r", encoding="utf-8") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count games in a PGN file.")
    parser.add_argument("pgn_path")
    print("Games:", count_games(parser.parse_args().pgn_path))
