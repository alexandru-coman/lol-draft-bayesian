"""Demo: type a draft and get the chance that blue wins. Needs only Python, nothing to install.

    python predict.py                                  (an example draft)
    python predict.py Jax LeeSin Ahri Ezreal Thresh vs Garen Vi Syndra Jinx Lulu

Write names without spaces. The order inside a team doesn't matter.
The strengths come from strengths.csv, which run_analysis.py saves from model M1.
"""
import csv
import difflib
import math
import sys
from pathlib import Path

STRENGTHS = Path(__file__).resolve().parent / "strengths.csv"
EXAMPLE = "Jax LeeSin Ahri Ezreal Thresh vs Garen Vi Syndra Jinx Lulu"
# Riot uses different names for these champions in its data.
RIOT_NAMES = {"wukong": "monkeyking", "renataglasc": "renata", "nunuwillump": "nunu"}


def simplify(name: str) -> str:
    """"Vel'Koz" and "velkoz" are the same champion."""
    name = "".join(letter for letter in name.lower() if letter.isalnum())
    return RIOT_NAMES.get(name, name)


def load_strengths() -> dict[str, float]:
    """The strength of every champion, plus the blue side bonus under the name "blueside"."""
    with open(STRENGTHS, encoding="utf-8") as file:
        return {simplify(row["champion"]): float(row["strength"]) for row in csv.DictReader(file)}


def read_draft(words: list[str]) -> tuple[list[str], list[str]]:
    """Split "5 names vs 5 names" into two teams."""
    split = [word.lower() for word in words].index("vs") if "vs" in map(str.lower, words) else 0
    blue, red = words[:split], words[split + 1:]
    if len(blue) != 5 or len(red) != 5:
        sys.exit(f"Write 5 blue champions, then vs, then 5 red champions. For example:\n  {EXAMPLE}")
    return blue, red


def strength_of(name: str, strengths: dict[str, float]) -> float:
    if simplify(name) not in strengths:
        close = difflib.get_close_matches(simplify(name), strengths, n=1)
        sys.exit(f"Unknown champion: {name}." + (f" Did you mean {close[0]}?" if close else ""))
    return strengths[simplify(name)]


def chance(score: float) -> float:
    """The sigmoid: a score of 0 is 50%."""
    return 1 / (1 + math.exp(-score))


def points(strength: float) -> str:
    """How much a strength changes a 50% chance, in percentage points."""
    return f"{100 * (chance(strength) - 0.5):+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0")


def main() -> None:
    blue, red = read_draft(sys.argv[1:] or EXAMPLE.split())
    strengths = load_strengths()
    blue_bonus = strengths.pop("blueside")

    blue_strengths = [strength_of(name, strengths) for name in blue]
    red_strengths = [strength_of(name, strengths) for name in red]
    score = blue_bonus + sum(blue_strengths) - sum(red_strengths)

    print(f"{'BLUE':<22}{'RED'}")
    for b_name, b, r_name, r in zip(blue, blue_strengths, red, red_strengths):
        print(f"{b_name:<14}{points(b):>5}   {r_name:<14}{points(r):>5}")
    print(f"\nBlue side bonus: {points(blue_bonus)}")
    print(f"Blue wins: {chance(score):.0%}   Red wins: {chance(-score):.0%}")


if __name__ == "__main__":
    main()
