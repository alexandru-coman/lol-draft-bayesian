# LoL Draft Bayesian Model (`M0 -> M1 -> M2`)

Proiect de modelare bayesiană ierarhică pentru draftul din League of Legends (EUW · Diamond+ · 1 patch · PyMC).

## Etapa 1 — Date (Riot Match-V5 API → SQLite)

`fetch_data.py` colectează meciuri Ranked Solo/Duo (`queueId = 420`) pe un singur patch în `lol_draft.db` (tabelele `matches` și `champions`), excluzând remake-urile (`< 10 min`) și meciurile cu roluri invalide, cu rate-limiting și retry pe `429`.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:RIOT_API_KEY = "RGAPI-..."
.\.venv\Scripts\python .\fetch_data.py 5000
```
