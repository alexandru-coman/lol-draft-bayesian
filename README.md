# Bayesian model of League of Legends drafts

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

How much does the draft decide a League of Legends match? This project fits three Bayesian models in [PyMC](https://www.pymc.io/) to ranked matches (EUW, Diamond and above, a single patch) and compares them.

## Models

| Model | Idea |
| --- | --- |
| **M0** | Bradley-Terry: one strength per champion, plus a blue side effect |
| **M1** | Hierarchical: one strength per champion and role, with partial pooling within each role |
| **M2** | M1 plus an antisymmetric matrix (`W = -Wᵀ`) for matchups between champion classes |

The analysis runs a prior predictive check, samples with NUTS, compares the models with PSIS-LOO, and checks how well the predicted win probabilities are calibrated (Brier score).

![Model comparison with PSIS-LOO](plots/02_loo_compare.png)

![Calibration of the predicted win probabilities](plots/03_calibration_ppc.png)

## Run

The repo already includes a match database (`lol_draft.db`), so you can go straight to the analysis:

```bash
git clone https://github.com/alexandru-coman/lol-draft-bayesian.git
cd lol-draft-bayesian
pip install -r requirements.txt
python run_analysis.py
```

To collect new matches, set your [Riot API key](https://developer.riotgames.com/) and choose how many you want:

```powershell
$env:RIOT_API_KEY = "RGAPI-..."
python fetch_data.py 5000
```

## Files

- `fetch_data.py`: downloads matches (Riot Match-V5) and champion classes (Data Dragon) into SQLite
- `models.py`: the three PyMC models
- `run_analysis.py`: checks, sampling, comparison and plots
- `plots/`: the generated figures

## License

[MIT](./LICENSE). This project isn't endorsed by Riot Games. League of Legends is a trademark of Riot Games, Inc.
