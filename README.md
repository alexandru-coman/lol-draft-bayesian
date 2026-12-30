# Does the draft decide a League of Legends match?

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

**Only a little.** I trained Bayesian models on 5,000 ranked matches to guess the winner from the 10 champions alone. On matches it has not seen, the best model is right **53.1%** of the time. Always guessing red is right 51.1% of the time.

## Try it

This needs only Python, with nothing to install:

```
> python predict.py Jax LeeSin Ahri Ezreal Thresh vs Garen Vi Syndra Jinx Lulu

BLUE                  RED
Jax            -3.3   Garen          +0.1
LeeSin         -0.6   Vi             -0.2
Ahri           +2.0   Syndra         -0.4
Ezreal         -4.5   Jinx           +0.3
Thresh         +0.5   Lulu           -1.8

Blue side bonus: -1.0
Blue wins: 45%   Red wins: 55%
```

Each number is how much the champion changes the chance to win, in percentage points. Swap Ezreal for Velkoz and blue goes from 45% to 52%. That replaces the weakest champion with the strongest, so no single swap changes more.

## How it works

```
score  = blue side bonus + strength of blue's 5 champions - strength of red's 5 champions
chance = sigmoid(score)        a score of 0 means 50%
```

The strengths are learned from the match results. The Bayesian part is that every champion **starts as average**, and only moves away from average if the matches give enough evidence. The result is a strength plus how unsure we are about it.

## Four models, one new idea each

| Model | New idea | Score on unseen matches* | Statistical name |
| --- | --- | --- | --- |
| **M0** | Every champion has a strength | -12.6 | Bradley-Terry |
| **M1** (best) | **+ caution**: learn how different champions really are, and keep them close to average without enough evidence | **+15.8** | Hierarchical, partial pooling |
| **M2** | + roles: a different strength in each role | +10.5 | Hierarchical by role |
| **M3** | + class matchups, like rock-paper-scissors | +12.3 | Antisymmetric matrix |

*0 means no better than ignoring the draft. Higher is better.

### The best model (M1) in formulas

```math
\begin{aligned}
y_i &\sim \text{Bernoulli}(p_i) \\
\text{logit}(p_i) &= \beta + \sum_{c \,\in\, \text{blue}_i} \theta_c - \sum_{c \,\in\, \text{red}_i} \theta_c \\
\theta_c &\sim \text{Normal}(0, \sigma) \\
\sigma &\sim \text{HalfNormal}(0.25), \quad \beta \sim \text{Normal}(0, 0.25)
\end{aligned}
```

- `y` is 1 if blue won match `i`, and `p` is the chance of that.
- `β` is the blue side bonus, and `θ` is the strength of a champion.
- `σ` is the caution: how different champions really are. M0 fixes it at 0.25, while M1 learns it from the matches and finds about 0.08, three times smaller.

## What I found

**1. Caution helps, extra detail doesn't.** M0 is no better than ignoring the draft. Adding caution (M1) makes the draft useful. Adding roles (M2) and class matchups (M3) brings no improvement, so the simpler M1 wins.

![Score of each model compared with ignoring the draft](plots/1_models.png)

**2. M0 fails because it is too sure of itself.** In the 1,000 matches where it believes in blue the most, it gives blue a 61% chance on average, but blue wins only 53%. M1 says 55% in its own top 1,000, and blue wins 53%.

![Predicted chance against real win rate for M0 and M1](plots/2_calibration.png)

**3. Most champions are too close to average to tell apart.** Only 6 of 173 are clearly stronger (Leona, Nami) or weaker (Jax, Smolder, Sylas, Ezreal).

![The 5 strongest and 5 weakest champions](plots/3_champions.png)

**4. The choice of champion probably matters most for ADC.** M2 gives this a 65% probability, so it is a hint and not a proof.

## Checks

| Check | Question it answers | Result |
| --- | --- | --- |
| **Prior predictive check** | Are the starting beliefs reasonable? | Before seeing any result, 90% of M1's chances are between 20% and 80% |
| **Convergence** | Did the sampling work? | All models: 0 divergences, R-hat at most 1.011, ESS at least 561 |
| **Pareto k** | Can the PSIS-LOO comparison be trusted? | The highest is 0.38, and under 0.7 is good |
| **Calibration** | Do the predicted chances match reality? | Yes for M1, no for M0 (second plot above) |

![Chances that M1 expects before seeing any result](plots/0_prior_check.png)

## Limits

- The gain from the draft is small: M1's score is +15.8 with a standard error of 5.8.
- The models know nothing about the players' skill or how well the champions of a team work together.
- All matches are from one patch (16.23), and strengths change with every patch.
- The matches come from Diamond players and the people they played with. 4,988 are from the EUW server and 12 from EUNE.

## Run the full analysis

The matches are included. This fits the four models and redraws the plots in 2 to 3 minutes:

```bash
git clone https://github.com/alexandru-coman/lol-draft-bayesian.git
cd lol-draft-bayesian
pip install -r requirements.txt
python run_analysis.py
```

| File | What it does |
| --- | --- |
| `fetch_data.py` | Step 1 (optional): downloads matches from Riot into `lol_draft.db` |
| `load_data.py` | Step 2: reads the matches and turns names into numbers |
| `models.py` | Step 3: the four models |
| `run_analysis.py` | Step 4: fits the models, compares them and draws the plots |
| `predict.py` | Demo: uses the strengths saved in `strengths.csv` |
| `presentation/` | The slides: PowerPoint with speaker notes in Romanian, and a PDF without notes |

<details>
<summary><b>Collect new matches</b></summary>

Set your [Riot API key](https://developer.riotgames.com/) and choose how many matches you want in total. In PowerShell:

```powershell
$env:RIOT_API_KEY = "RGAPI-..."
python fetch_data.py 5000
```

</details>

<details>
<summary><b>The technical terms, in plain words</b></summary>

- **Prior**: what the model believes before seeing any match. Here: champions are about equal.
- **Partial pooling**: rarely played picks are pulled towards the average, so 3 lucky wins don't look like a strong champion. This is the "caution" in M1.
- **NUTS**: the algorithm that draws thousands of possible strengths, more often the ones that explain the results well. I run it with [PyMC](https://www.pymc.io/) and nutpie.
- **89% interval**: the true value is inside it with 89% probability, according to the model.
- **PSIS-LOO**: estimates how well a model predicts each match as if it had not seen it, without fitting the model 5,000 times. All the "unseen" results here use it.
- **Prediction score**: the sum of the log of the chance given to the real result (elpd). Being sure and wrong costs the most.
- **Divergences, R-hat and ESS**: checks that the sampling worked. Divergences are steps where the sampler got lost, R-hat close to 1 means the 4 independent runs agree, and ESS is how many independent draws we really have.
- **Pareto k**: for each match, how reliable its PSIS-LOO estimate is.

</details>

## License

[MIT](./LICENSE). This project isn't endorsed by Riot Games. League of Legends is a trademark of Riot Games, Inc.
