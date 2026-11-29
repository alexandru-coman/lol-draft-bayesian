"""Prior checks, NUTS sampling, PSIS-LOO comparison, PPC calibration, and M1/M2 insights."""
import argparse
import os
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
from models import load_data, build_m0, build_hierarchical

PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")


def fit(model: pm.Model, draws: int, tune: int, chains: int):
    """Run NUTS (Numba backend on Windows), log-likelihood, and posterior predictive."""
    with model:
        idata = pm.sample(
            draws, tune=tune, chains=chains, cores=1, random_seed=42,
            progressbar=False, compile_kwargs={"mode": "NUMBA"},
        )
        pm.compute_log_likelihood(idata, progressbar=False)
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=42, progressbar=False)
    return idata


def check_diagnostics(name: str, idata) -> None:
    """Print key NUTS convergence checks: divergences, max R-hat, min ESS."""
    div = int(idata.sample_stats["diverging"].sum())
    s = az.summary(idata, var_names=["beta_blue", "sigma_r", "theta", "w_upper"], filter_vars="like")
    print(f"{name}: divergences={div} | max R-hat={s['r_hat'].max():.3f} | "
          f"min ESS(bulk/tail)={int(s['ess_bulk'].min())}/{int(s['ess_tail'].min())}")


def plot_prior_check(m1: pm.Model) -> None:
    """Verify prior predictive probabilities stay realistic (around 25%-75%)."""
    with m1:
        prior = pm.sample_prior_predictive(200, random_seed=42)
    p_prior = prior.prior["p"].to_numpy().ravel()
    q05, q50, q95 = np.quantile(p_prior, [0.05, 0.50, 0.95])
    print(f"\n[01 Prior Check M1] p quantiles (5%/50%/95%): {q05:.2f} / {q50:.2f} / {q95:.2f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(p_prior, bins=30, density=True, alpha=0.75, color="#4C72B0", edgecolor="white")
    ax.axvline(0.25, color="crimson", ls="--", lw=1.2, label="25% / 75%")
    ax.axvline(0.75, color="crimson", ls="--", lw=1.2)
    ax.set(title="01 · Prior Predictive Check (M1): Simulated P(Blue Win)", xlabel="P(Blue Win)", ylabel="Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "01_prior_check.png"), dpi=150)
    plt.close(fig)


def plot_calibration(y: np.ndarray, p_hat: np.ndarray) -> float:
    """Compute Brier score and save quantile-binned reliability diagram from PPC."""
    brier = float(np.mean((p_hat - y) ** 2))
    edges = np.unique(np.quantile(p_hat, np.linspace(0, 1, 6)))
    idx = np.clip(np.digitize(p_hat, edges[1:-1]), 0, len(edges) - 2)
    mean_pred = [p_hat[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
    emp_rate = [y[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.plot(mean_pred, emp_rate, "o-", color="#4C72B0", lw=2, label=f"M1 (Brier={brier:.3f})")
    ax.set(title="03 · Posterior Predictive Calibration (M1)", xlabel="Predicted P(Blue Win)", ylabel="Observed Blue Win Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "03_calibration_ppc.png"), dpi=150)
    plt.close(fig)
    return brier


def main(draws: int, tune: int, chains: int) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    data = load_data()
    print(f"Dataset: {len(data['y'])} matches | {len(data['champs'])} champs | "
          f"{len(data['pairs'])} (champ, role) pairs | Blue WR={data['y'].mean():.3f}")

    m0 = build_m0(data)
    m1 = build_hierarchical(data, with_counter=False)
    m2 = build_hierarchical(data, with_counter=True)

    plot_prior_check(m1)

    print("\n[02 Fitting M0, M1, M2]")
    idatas = {
        "M0": fit(m0, draws, tune, chains),
        "M1": fit(m1, draws, tune, chains),
        "M2": fit(m2, draws, tune, chains),
    }
    for name, idata in idatas.items():
        check_diagnostics(name, idata)

    print("\n[03 PSIS-LOO Comparison]")
    cmp = az.compare(idatas)
    print(cmp[["rank", "elpd", "se", "elpd_diff", "dse", "p", "weight"]].round(2))
    az.plot_compare(cmp, backend="matplotlib").viz["figure"].item().savefig(
        os.path.join(PLOTS_DIR, "02_loo_compare.png"), bbox_inches="tight", dpi=150
    )

    p_hat = idatas["M1"].posterior["p"].mean(dim=("chain", "draw")).to_numpy()
    brier = plot_calibration(data["y"], p_hat)
    print(f"\n[04 PPC Calibration] M1 Brier score = {brier:.4f}")

    print("\n[M1 Role Impact (sigma_r) & Blue Side (beta_blue)]")
    print(az.summary(idatas["M1"], var_names=["beta_blue", "sigma_r"], ci_kind="hdi").round(3))
    az.plot_forest(
        idatas["M1"], var_names=["sigma_r", "beta_blue"], combined=True, ci_kind="hdi", backend="matplotlib"
    ).viz["figure"].item().savefig(
        os.path.join(PLOTS_DIR, "04_sigma_roles.png"), bbox_inches="tight", dpi=150
    )

    theta_s = az.summary(idatas["M1"], var_names=["theta"], ci_kind="hdi")
    theta_s["games"] = data["pair_counts"]
    print("\nTop 5 (champ, role) in M1:\n", theta_s.sort_values("mean", ascending=False).head(5)[["mean", "hdi89_lb", "hdi89_ub", "games"]].round(3))
    print("\nBottom 5 (champ, role) in M1:\n", theta_s.sort_values("mean", ascending=True).head(5)[["mean", "hdi89_lb", "hdi89_ub", "games"]].round(3))

    w_mean = idatas["M2"].posterior["W"].mean(dim=("chain", "draw")).to_numpy()
    cls = data["classes"]
    pairs_w = [(w_mean[i, j], cls[i], cls[j]) for i in range(len(cls)) for j in range(i + 1, len(cls))]
    pairs_w.sort(key=lambda x: abs(x[0]), reverse=True)
    print("\nTop class matchups (W) in M2:")
    for val, a, b in pairs_w[:5]:
        print(f"  {a} vs {b}: {val:+.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    args = parser.parse_args()
    main(args.draws, args.tune, args.chains)
