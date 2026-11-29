"""Minimalist PyMC models M0 (Bradley-Terry), M1 (Hierarchical), M2 (Antisymmetric Counter)."""
import os
import sqlite3
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

DB_PATH = os.environ.get("DB_PATH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "lol_draft.db")
ROLES = ["top", "jungle", "mid", "adc", "sup"]


def load_data(db_path: str = DB_PATH) -> dict:
    """Load matches and champion classes from SQLite and encode integer indices."""
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM matches", conn)
        champ_cls = dict(conn.execute("SELECT name, primary_class FROM champions"))

    b_cols = [f"blue_{r}" for r in ROLES]
    r_cols = [f"red_{r}" for r in ROLES]
    champs = sorted(pd.unique(df[b_cols + r_cols].to_numpy().ravel()))
    c_idx = {c: i for i, c in enumerate(champs)}

    pairs_seen = set()
    pair_counts = {}
    for side in ("blue", "red"):
        for r in ROLES:
            for c in df[f"{side}_{r}"]:
                pairs_seen.add((c, r))
                pair_counts[(c, r)] = pair_counts.get((c, r), 0) + 1

    pairs = sorted(pairs_seen)
    cr_idx = {p: i for i, p in enumerate(pairs)}
    role_map = {r: i for i, r in enumerate(ROLES)}

    classes = sorted(set(champ_cls.values()))
    g_idx = {g: i for i, g in enumerate(classes)}

    return {
        "df": df,
        "y": df["blue_win"].to_numpy(dtype=int),
        "champs": champs,
        "pairs": [f"{c} ({r})" for c, r in pairs],
        "pair_counts": np.array([pair_counts[p] for p in pairs]),
        "pair_role": np.array([role_map[r] for _, r in pairs], dtype=int),
        "classes": classes,
        "b_c": np.column_stack([df[f"blue_{r}"].map(c_idx).to_numpy() for r in ROLES]),
        "r_c": np.column_stack([df[f"red_{r}"].map(c_idx).to_numpy() for r in ROLES]),
        "b_cr": np.column_stack([df[f"blue_{r}"].map(lambda c, role=r: cr_idx[(c, role)]).to_numpy() for r in ROLES]),
        "r_cr": np.column_stack([df[f"red_{r}"].map(lambda c, role=r: cr_idx[(c, role)]).to_numpy() for r in ROLES]),
        "b_cls": np.column_stack([df[f"blue_{r}"].map(lambda c: g_idx[champ_cls[c]]).to_numpy() for r in ROLES]),
        "r_cls": np.column_stack([df[f"red_{r}"].map(lambda c: g_idx[champ_cls[c]]).to_numpy() for r in ROLES]),
    }


def build_m0(data: dict) -> pm.Model:
    """M0: Global Bradley-Terry per champion (ignores role) + Blue Side bias."""
    with pm.Model(coords={"champ": data["champs"]}) as m:
        beta_blue = pm.Normal("beta_blue", 0, 0.25)
        theta = pm.ZeroSumNormal("theta", sigma=0.25, dims="champ")
        logit_p = beta_blue + theta[data["b_c"]].sum(axis=1) - theta[data["r_c"]].sum(axis=1)
        p = pm.Deterministic("p", pm.math.sigmoid(logit_p))
        pm.Bernoulli("y", p=p, observed=data["y"])
    return m


def build_hierarchical(data: dict, with_counter: bool = False) -> pm.Model:
    """M1 (hierarchical champion-role) or M2 (+ antisymmetric 5x5 class counter W = -W^T)."""
    coords = {
        "role": ROLES,
        "champ_role": data["pairs"],
        "cls_blue": data["classes"],
        "cls_red": data["classes"],
    }
    with pm.Model(coords=coords) as m:
        beta_blue = pm.Normal("beta_blue", 0, 0.25)
        sigma_r = pm.HalfNormal("sigma_r", 0.25, dims="role")
        z = pm.Normal("z", 0, 1, dims="champ_role")
        theta = pm.Deterministic("theta", sigma_r[data["pair_role"]] * z, dims="champ_role")

        logit_p = beta_blue + theta[data["b_cr"]].sum(axis=1) - theta[data["r_cr"]].sum(axis=1)

        if with_counter:
            g = len(data["classes"])
            tri = np.triu_indices(g, k=1)
            w_upper = pm.Normal("w_upper", 0, 0.05, shape=len(tri[0]))
            w_raw = pt.set_subtensor(pt.zeros((g, g))[tri], w_upper)
            w = pm.Deterministic("W", w_raw - w_raw.T, dims=("cls_blue", "cls_red"))
            logit_p = logit_p + w[data["b_cls"][:, :, None], data["r_cls"][:, None, :]].sum(axis=(1, 2))

        p = pm.Deterministic("p", pm.math.sigmoid(logit_p))
        pm.Bernoulli("y", p=p, observed=data["y"])
    return m
