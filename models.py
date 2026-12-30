"""Step 3: four models that guess who wins from the draft alone.

They all use the same formula:

    score  = blue side bonus + strength of blue's 5 champions - strength of red's 5 champions
    chance = sigmoid(score)        a score of 0 means a 50% chance that blue wins

Each model adds one idea to the one before it:

    M0   every champion has a strength
    M1   + caution: learn from the matches how different champions really are
    M2   + roles: the same champion has a different strength in each role
    M3   + class matchups: a bonus for mage against tank and so on, like rock-paper-scissors

Normal("x", 0, 0.25) is a prior, what we believe before seeing any match:
"x is probably close to 0 (average), give or take 0.25".
"""
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from load_data import ROLES, Data, Ids


def build_m0(data: Data) -> pm.Model:
    """Every champion has a strength (Bradley-Terry model)."""
    with pm.Model(coords={"champion": data.champion.names}) as model:
        strength = pm.Normal("strength", 0, 0.25, dims="champion")
        predict_winner(team_difference(strength, data.champion), data)
    return model


def build_m1(data: Data) -> pm.Model:
    """M0 + caution (hierarchical model): the 0.25 is not fixed any more, it is learned as spread."""
    with pm.Model(coords={"champion": data.champion.names}) as model:
        spread = pm.HalfNormal("spread", 0.25)
        strength = careful_strength(spread, "champion")
        predict_winner(team_difference(strength, data.champion), data)
    return model


def build_m2(data: Data) -> pm.Model:
    """M1 + roles: a strength for every pick (champion in a role) and a spread for every role."""
    with pm.Model(coords={"role": ROLES, "pick": data.pick.names}) as model:
        spread = pm.HalfNormal("spread", 0.25, dims="role")
        strength = careful_strength(spread[data.role_of_pick], "pick")
        predict_winner(team_difference(strength, data.pick), data)
    return model


def build_m3(data: Data) -> pm.Model:
    """M2 + class matchups."""
    with pm.Model(coords={"role": ROLES, "pick": data.pick.names}) as model:
        spread = pm.HalfNormal("spread", 0.25, dims="role")
        strength = careful_strength(spread[data.role_of_pick], "pick")
        predict_winner(team_difference(strength, data.pick) + class_matchups(data), data)
    return model


# The parts the models are made of


def team_difference(strength, ids: Ids):
    """Total strength of the blue team minus total strength of the red team, for every match."""
    return strength[ids.blue].sum(axis=1) - strength[ids.red].sum(axis=1)


def predict_winner(difference, data: Data) -> None:
    """Add the blue side bonus, turn the score into a chance and compare it with the real results."""
    blue_bonus = pm.Normal("blue_bonus", 0, 0.25)
    chance = pm.Deterministic("chance", pm.math.sigmoid(blue_bonus + difference))
    pm.Bernoulli("blue_won", p=chance, observed=data.blue_won)


def careful_strength(spread, dim: str):
    """Strengths that stay close to average unless the matches say otherwise (partial pooling).

    A small spread pulls every strength towards 0, and rarely played champions the most.
    spread * standard normal is the same as Normal(0, spread), but easier to sample.
    """
    standard = pm.Normal("standard", 0, 1, dims=dim)
    return pm.Deterministic("strength", spread * standard, dims=dim)


def class_matchups(data: Data):
    """Total bonus from the 25 pairs (blue champion, red champion) of every match.

    If mages get +0.05 against tanks, tanks get -0.05 against mages. So only the upper half
    of the class table is learned, and the lower half is its mirror with a minus sign.
    """
    n = len(data.champion_class.names)
    upper_half = np.triu_indices(n, k=1)
    values = pm.Normal("matchup_values", 0, 0.05, shape=len(upper_half[0]))
    half = pt.set_subtensor(pt.zeros((n, n))[upper_half], values)
    table = pm.Deterministic("matchup", half - half.T)

    blue, red = data.champion_class.blue, data.champion_class.red
    return table[blue[:, :, None], red[:, None, :]].sum(axis=(1, 2))
