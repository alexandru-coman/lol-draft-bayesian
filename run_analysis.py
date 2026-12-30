"""Step 4: fit the four models, compare them and draw the plots.

Read main() first: it lists the steps in order.
"""
import argparse

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm

from load_data import FOLDER, ROLES, Data, load_data
from models import build_m0, build_m1, build_m2, build_m3

PLOTS = FOLDER / "plots"
BLUE, ORANGE, GRAY, INK = "#2a78d6", "#eb6834", "#c2c2c2", "#52514e"


def main(draws: int, chains: int) -> None:
    print("1. Load the matches")
    data = load_data()
    print(f"   {len(data.blue_won)} matches, {len(data.champion.names)} champions, "
          f"blue won {data.blue_won.mean():.1%}")

    print("2. Fit the models (takes a few minutes)")
    models = {"M0": build_m0(data), "M1": build_m1(data), "M2": build_m2(data), "M3": build_m3(data)}
    check_prior(models["M1"])
    fits = {name: fit(name, model, draws, chains) for name, model in models.items()}

    print("3. Compare them on unseen matches")
    loos = {name: az.loo(result, pointwise=True) for name, result in fits.items()}
    unseen = {name: chance_if_unseen(loo, data.blue_won) for name, loo in loos.items()}
    show_loo_table(loos)
    compare_models(fits, unseen, data.blue_won)
    plot_calibration(unseen, data.blue_won)

    print("4. What did the models learn?")
    show_champions(fits["M1"], data)
    show_roles(fits["M2"])


# Fit


def check_prior(model: pm.Model) -> None:
    """Before seeing any result, does the model expect believable chances?"""
    with model:
        prior = pm.sample_prior_predictive(200, random_seed=42)
    chances = 100 * prior.prior["chance"].to_numpy().ravel()
    low, high = np.quantile(chances, [0.05, 0.95])
    print(f"   Before seeing results, 90% of M1's chances are between {low:.0f}% and {high:.0f}%")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(chances, bins=np.arange(0, 101, 5), color=BLUE, edgecolor="white",
            weights=np.full(len(chances), 100 / len(chances)))
    ax.set(xlim=(0, 100), xlabel="Chance that blue wins, before seeing any result (%)",
           ylabel="Share of simulated matches (%)")
    save(fig, ax, "0_prior_check.png", "Before the data, M1 expects balanced matches")


def fit(name: str, model: pm.Model, draws: int, chains: int):
    """Learn from the matches with NUTS: it draws strengths that explain the results well."""
    with model:
        result = pm.sample(draws, tune=1000, chains=chains, random_seed=42, target_accept=0.95,
                           nuts_sampler="nutpie", progressbar=False)
        pm.compute_log_likelihood(result, progressbar=False)

    # Did it work? We want 0 divergences, R-hat close to 1 (the chains agree)
    # and an effective sample size (ESS, how many independent draws we really have) above 400.
    learned = [v for v in ("blue_bonus", "spread", "strength", "matchup_values") if v in result.posterior]
    summary = az.summary(result, var_names=learned, round_to="none")
    print(f"   {name}: {int(result.sample_stats['diverging'].sum())} divergences, "
          f"R-hat at most {summary['r_hat'].max():.3f}, "
          f"ESS at least {min(summary['ess_bulk'].min(), summary['ess_tail'].min()):.0f}")
    return result


def draws_of(result, name: str) -> np.ndarray:
    """All the values drawn for something: one row per draw."""
    values = result.posterior[name].to_numpy()
    return values.reshape(-1, *values.shape[2:])


# Compare


def show_loo_table(loos: dict) -> None:
    """The standard ArviZ comparison. Pareto k under 0.7 means the PSIS-LOO estimate can be trusted."""
    table = az.compare(loos, round_to="none")
    print(table[["elpd", "elpd_diff", "dse", "p", "weight"]].astype(float).round(2).to_string())
    print(f"   Highest Pareto k: {max(float(loo.pareto_k.max()) for loo in loos.values()):.2f}")


def chance_if_unseen(loo, blue_won: np.ndarray) -> np.ndarray:
    """The chance that blue wins each match, as if the model had never seen that match.

    PSIS-LOO estimates how likely the real result was without that match in the data,
    so there is no need to fit the model 5,000 times. If red won, we flip the chance.
    """
    chance_of_result = np.exp(loo.elpd_i.to_numpy())
    return np.where(blue_won == 1, chance_of_result, 1 - chance_of_result)


def log_score(chance: np.ndarray, blue_won: np.ndarray) -> np.ndarray:
    """One score per match, higher is better. Being sure and wrong costs the most."""
    return np.log(np.where(blue_won == 1, chance, 1 - chance))


def compare_models(fits: dict, unseen: dict, blue_won: np.ndarray) -> None:
    """Is each model better than ignoring the draft?"""
    n = len(blue_won)
    # Ignoring the draft means always giving blue's win rate in all the other matches.
    no_draft = (blue_won.sum() - blue_won) / (n - 1)
    print(f"   Always guessing red is right in {np.mean(blue_won == 0):.1%} of matches")

    gains, errors = [], []
    for name, chance in unseen.items():
        gain = log_score(chance, blue_won) - log_score(no_draft, blue_won)
        gains.append(gain.sum())
        errors.append(gain.std() * np.sqrt(n))  # standard error of a sum
        seen = draws_of(fits[name], "chance").mean(axis=0)
        print(f"   {name}: right in {np.mean((seen > 0.5) == blue_won):.1%} of matches it learned from, "
              f"{np.mean((chance > 0.5) == blue_won):.1%} of unseen ones, "
              f"score {gains[-1]:+.1f} (standard error {errors[-1]:.1f})")

    low, high = np.quantile(unseen["M1"], [0.05, 0.95])
    print(f"   For 9 drafts out of 10, M1's chance is between {low:.0%} and {high:.0%}")

    gains, errors = np.array(gains), np.array(errors)
    dot_plot("1_models.png", "The draft helps a little, if the model is careful",
             "Prediction score on unseen matches, compared with ignoring the draft\n(right of 0 = better, line = standard error)",
             ["M0: champion strengths", "M1: M0 + caution", "M2: M1 + roles", "M3: M2 + class matchups"],
             gains, gains - errors, gains + errors)


def plot_calibration(unseen: dict, blue_won: np.ndarray) -> None:
    """When a model says 60%, does blue really win 60% of the time?"""
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot([35, 65], [35, 65], "--", color=GRAY, lw=1.5)
    ax.text(64, 65, "perfect", color=INK, ha="right", va="bottom")
    for name, color, marker in [("M0", ORANGE, "s"), ("M1", BLUE, "o")]:
        # Sort the matches by chance and split them into 5 equal groups.
        groups = np.array_split(np.argsort(unseen[name]), 5)
        said = [100 * unseen[name][g].mean() for g in groups]
        real = [100 * blue_won[g].mean() for g in groups]
        ax.plot(said, real, marker=marker, color=color, lw=2, ms=8, label=name)
        print(f"   {name}, most confident group: says {said[-1]:.0f}%, blue wins {real[-1]:.0f}%")
    ax.legend(frameon=False, loc="upper left")
    ax.set(xlim=(33, 67), ylim=(33, 67), xlabel="The model says blue wins (%)\n(each dot = 1,000 unseen matches)", ylabel="Blue really wins (%)")
    save(fig, ax, "2_calibration.png", "M0 is too sure of itself, M1 is more careful")


# What the models learned


def to_points(strength):
    """Strength -> change in the chance to win, in percentage points, starting from 50%."""
    return 100 / (1 + np.exp(-strength)) - 50


def middle_low_high(draws: np.ndarray):
    """The average and the 89% interval: the true value is in it with 89% probability."""
    return draws.mean(axis=0), *np.quantile(draws, [0.055, 0.945], axis=0)


def show_champions(result, data: Data) -> None:
    """Save every strength for predict.py and plot the 5 strongest and 5 weakest champions."""
    strength, low, high = middle_low_high(draws_of(result, "strength"))
    table = pd.DataFrame({"champion": data.champion.names, "games": data.games,
                          "strength": strength, "low": low, "high": high})
    table = table.sort_values("strength", ascending=False)
    clear = table[(table["low"] > 0) | (table["high"] < 0)]
    print(f"   {len(clear)} of {len(table)} champions are clearly above or below average: "
          f"{', '.join(clear['champion'])}")

    ends = pd.concat([table.head(5), table.tail(5)])
    dot_plot("3_champions.png", "The 5 strongest and 5 weakest champions",
             "Change in the chance to win\n(percentage points, line = 89% interval)",
             [f"{name}, {games} games" for name, games in zip(ends["champion"], ends["games"])],
             *(to_points(ends[column].to_numpy()) for column in ("strength", "low", "high")))

    bonus = draws_of(result, "blue_bonus").mean()
    blue_side = pd.DataFrame({"champion": ["blue side"], "games": [len(data.blue_won)], "strength": [bonus]})
    pd.concat([blue_side, table]).round(4).to_csv(FOLDER / "strengths.csv", index=False)


def show_roles(result) -> None:
    """In which role does the choice of champion matter most?"""
    spread = draws_of(result, "spread")
    for i, role in enumerate(ROLES):
        is_largest = np.mean(spread.argmax(axis=1) == i)
        print(f"   {role:<7} a typical pick changes the chance to win by {to_points(spread[:, i]).mean():.1f} points, "
              f"{is_largest:.0%} probability that this role matters most")


# Plots


def dot_plot(filename: str, title: str, xlabel: str, labels: list[str], middle, low, high) -> None:
    """One row per label: a dot for the estimate and a line for the uncertainty."""
    fig, ax = plt.subplots(figsize=(8, 1.6 + 0.4 * len(labels)))
    ax.axvline(0, color=GRAY, lw=1.5, zorder=0)
    ax.errorbar(middle, labels, xerr=[middle - low, high - middle], fmt="o", ms=8, lw=2, color=BLUE)
    ax.invert_yaxis()
    ax.margins(y=0.12)
    ax.set_xlabel(xlabel)
    save(fig, ax, filename, title)


def save(fig, ax, filename: str, title: str) -> None:
    ax.set_title(title, loc="left", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRAY)
    ax.tick_params(colors=INK)
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=1000, help="draws kept per chain")
    parser.add_argument("--chains", type=int, default=4, help="independent runs that should agree")
    args = parser.parse_args()
    main(args.draws, args.chains)
