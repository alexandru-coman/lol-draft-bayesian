"""Step 2: read the matches and turn names into numbers.

A model needs numbers, so every name gets an id: its position in a sorted list.
Three kinds of names are used:

    champion   "Ezreal"
    pick       "Ezreal (adc)", a champion in a role
    class      "Marksman"
"""
from dataclasses import dataclass
from pathlib import Path
import os
import sqlite3

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
DB_PATH = os.environ.get("DB_PATH") or FOLDER / "lol_draft.db"
ROLES = ["top", "jungle", "mid", "adc", "sup"]


@dataclass
class Ids:
    """One kind of name, written as ids. blue and red have a row per match and a column per role."""

    names: list[str]  # names[3] is the name with id 3
    blue: np.ndarray
    red: np.ndarray


@dataclass
class Data:
    blue_won: np.ndarray  # 1 if blue won the match, 0 if red won
    champion: Ids
    pick: Ids
    champion_class: Ids
    role_of_pick: np.ndarray  # for each pick, the position of its role in ROLES
    games: np.ndarray  # for each champion, how many times it was played


def to_ids(blue: np.ndarray, red: np.ndarray) -> Ids:
    names, ids = np.unique([blue, red], return_inverse=True)
    blue_ids, red_ids = ids.reshape(2, *blue.shape)
    return Ids(names.tolist(), blue_ids, red_ids)


def load_data() -> Data:
    with sqlite3.connect(DB_PATH) as conn:
        matches = pd.read_sql_query("SELECT * FROM matches", conn)
        class_of = dict(conn.execute("SELECT name, primary_class FROM champions"))

    # Names first: one row per match, one column per role.
    blue = matches[[f"blue_{role}" for role in ROLES]].to_numpy(dtype=str)
    red = matches[[f"red_{role}" for role in ROLES]].to_numpy(dtype=str)

    champion = to_ids(blue, red)

    # Add the role to each name, column by column: "Ezreal" -> "Ezreal (adc)".
    endings = [f" ({role})" for role in ROLES]
    pick = to_ids(np.char.add(blue, endings), np.char.add(red, endings))

    get_class = np.vectorize(class_of.get)
    return Data(
        blue_won=matches["blue_win"].to_numpy(),
        champion=champion,
        pick=pick,
        champion_class=to_ids(get_class(blue), get_class(red)),
        role_of_pick=np.array([ROLES.index(name.split("(")[1].rstrip(")")) for name in pick.names]),
        games=np.bincount(np.concatenate([champion.blue, champion.red]).ravel()),
    )
