# LoL Draft Bayesian Model (`M0 -> M1 -> M2`)

Model bayesian ierarhic pentru draftul din League of Legends (EUW · Diamond+ · 1 patch · PyMC).

## Structura proiectului
- `fetch_data.py` — crawler Riot Match-V5 + Data Dragon → `lol_draft.db` (SQLite)
- `models.py` — definițiile PyMC pentru `M0` (Bradley-Terry), `M1` (ierarhic pe `(campion, rol)`) și `M2` (+ matrice antisimetrică `W = -W^T` pe clase)
- `run_analysis.py` — Prior Predictive Check, inferență NUTS, PSIS-LOO (`az.compare`), calibrare PPC (Brier score) și grafice în `plots/`

## Rulare rapidă
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

# 1. Colectare date (ex. 5000 meciuri)
$env:RIOT_API_KEY = "RGAPI-..."
.\.venv\Scripts\python .\fetch_data.py 5000

# 2. Antrenare M0 -> M1 -> M2 + evaluare ArviZ
.\.venv\Scripts\python .\run_analysis.py
```
