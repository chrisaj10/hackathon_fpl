# FPL Bot

This project predicts Fantasy Premier League points for every player over the next five
fixtures. It can then select a legal 15-player squad, starting XI, captain, and vice-captain.

## Fastest way to run

If you only want to run the project without installing Python/uv locally, use Docker:

```powershell
docker run --rm `
  -v ${PWD}/data:/app/data `
  -v ${PWD}/artifacts:/app/artifacts `
  ghcr.io/<owner>/<repo>:latest
```

Replace `<owner>/<repo>` with your GitHub repository path (for example
`ghcr.io/cabijaber/hackathon_fpl:latest`).

## TL;DR: Predict Next Weekend

The prediction command needs **two current CSV files**, not one:

1. `data/last_5.csv`: one row per player, with the latest pre-match averages calculated after
	 the most recently completed gameweek.
2. `data/next_5.csv`: one row per player, with next weekend as `fdr_1`/`is_home_1`, followed by
	 the subsequent four fixtures as horizons 2 to 5.

The easiest weekly update is to keep the existing column headers and replace the rows in those
two files. Then run the recommended direct prediction:

```powershell
uv run fpl-bot predict
```

Open these outputs:

- `artifacts/predictions.csv`: detailed prediction for every player and fixture.
- `artifacts/next_5_average_predictions.csv`: one row per player with next-match, five-match
	average, and five-match total expected points.

To run the component method with historical player influence instead:

```powershell
uv run fpl-bot predict-components
```

Its output is `artifacts/component_predictions.csv`.

If you want to keep a separate input and output for each gameweek, add files such as
`data/last_5_gw6.csv` and `data/next_5_gw6.csv`, then pass their paths explicitly:

```powershell
uv run fpl-bot predict `
	--features data/last_5_gw6.csv `
	--fixtures data/next_5_gw6.csv `
	--output artifacts/predictions_gw6.csv `
	--summary-output artifacts/prediction_summary_gw6.csv
```

You only need to retrain when `data/training_data.csv` has been updated with newly completed
fixtures. In that case, run `uv run fpl-bot train` before `predict`, or
`uv run fpl-bot train-components` before `predict-components`.

You do not need machine-learning experience to run it. The normal process is:

1. Put three CSV input files in the `data` folder.
2. Install the project once with `uv sync`.
3. Train and run either prediction method.
4. Open the generated CSV files in the `artifacts` folder.

## Requirements

- Windows PowerShell or another terminal
- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

Open a terminal in the project folder, then install the dependencies:

```powershell
uv sync
```

## Input Files

Place these files inside the `data` folder. The repository contains examples with the required
columns; the simplest way to prepare new data is to preserve their headers and replace the rows.

### `data/training_data.csv`

Historical player-by-fixture data used to train the models. Each row represents one player in
one completed fixture.

- `player`, `team`, `position`, `season`, `round`, and `opponent` identify the row.
- `fdr` is fixture difficulty from 1 to 5; `is_home` is 1 for home and 0 for away.
- `avg_*` columns are information known before that fixture, normally calculated from the
	player's recent history.
- `y_*` columns are what happened in that fixture, such as minutes, goals, assists, and total
	FPL points.

Do not put future information into an `avg_*` column. The row for GW4, for example, must only use
information available before GW4.

### `data/last_5.csv`

The latest pre-match feature snapshot used for future predictions. It must contain one row per
player and the same feature columns used during training. The included file is the best template.

Although it retains `y_*` columns for schema compatibility, future outcomes are not used as model
features.

### `data/next_5.csv`

The upcoming fixture and FPL information, with one row per player:

- `player`, `team`: must match `data/last_5.csv` exactly.
- `price`: FPL price in millions, for example `7.5`.
- `form`: informational FPL form value carried into the output.
- `availability`: chance of playing from 0 to 100. It is currently applied to all five fixtures.
- `fdr_1` to `fdr_5`: fixture difficulty for each upcoming fixture.
- `is_home_1` to `is_home_5`: 1 for home and 0 for away.

## Option 1: Direct Ranking

This is the recommended default for ranking players, selecting the team, and choosing captain
and vice-captain. It predicts total FPL points directly from recent form, minutes, expected goals,
expected assists, fixture difficulty, and the other pre-match features.

Train the direct model:

```powershell
uv run fpl-bot train
```

This creates `artifacts/expected_points.joblib`, the trained model file.

Predict the next five fixtures:

```powershell
uv run fpl-bot predict
```

This creates:

- `artifacts/predictions.csv`: five rows per player, one for each fixture.
- `artifacts/next_5_average_predictions.csv`: one summary row per player.

Important output columns:

| Column | Meaning |
| --- | --- |
| `fixture_horizon` | Upcoming fixture number, from 1 to 5 |
| `expected_points_raw` | Model estimate before availability is applied |
| `expected_points` | Estimate multiplied by `availability / 100` |
| `fixture_rank` | Player rank for that fixture; 1 is best |
| `expected_points_next_match` | Estimate for fixture 1 |
| `expected_points_next_5_average` | Average expected points per fixture over the next five |
| `expected_points_next_5_total` | Cumulative expected points across all five fixtures |

The detailed file uses `expected_points_next_5` for the cumulative five-fixture total. The
one-row summary uses the explicit `average` and `total` names shown above.

### Optimize the FPL Team

After direct prediction, run:

```powershell
uv run fpl-bot optimize
```

This reads `artifacts/predictions.csv` and writes `artifacts/optimized_team.csv`.

The optimizer enforces the £100.0m budget, exact FPL squad position counts, at most three players
per club, and a legal starting formation. It works in two separate steps:

1. Select the squad and starting XI using average expected points over the next five fixtures.
2. Lock that team, then select captain and vice-captain using only the next-match prediction.

In `artifacts/optimized_team.csv`:

- `role` is `Captain`, `Vice Captain`, `Starter`, or `Bench`.
- `is_starting`, `is_captain`, and `is_vice_captain` are 1 when true.
- `expected_points_next_match` is used for captain and vice-captain.
- `expected_points_next_5_average` and `expected_points_next_5_total` describe longer-term value.

The terminal also prints three different team totals. Do not confuse them:

- `next_match_expected_points_with_captain`: expected score for the next gameweek.
- `next_5_expected_points_with_best_captain`: cumulative score across five gameweeks.
- `next_5_average_points_with_best_captain`: average score per gameweek across those five.

Use a different budget or output filename when needed:

```powershell
uv run fpl-bot optimize --budget 98.5 --output artifacts/my_team.csv
```

## Option 2: Components With Player History

This option predicts the parts of an FPL score separately: probability of playing, probability of
reaching 60 minutes, goals, assists, clean sheets, bonus, defensive contribution, cards, saves,
and other official scoring events.

It then calibrates the combined estimate toward that player's historical `avg_total_points`.
The influence of history grows with `n_prior_games`; five prior matches give history 50% weight,
while a player without prior history uses the component estimate unchanged.

Train and run it:

```powershell
uv run fpl-bot train-components
uv run fpl-bot predict-components
```

This creates:

- `artifacts/component_expected_points.joblib`: trained component models.
- `artifacts/component_predictions.csv`: five decomposed predictions per player.

Useful component columns include:

| Column | Meaning |
| --- | --- |
| `probability_play` | Estimated probability that the player appears |
| `probability_sixty` | Estimated probability of playing at least 60 minutes |
| `expected_goals`, `expected_assists` | Expected event rates for the fixture |
| `appearance_points`, `goal_points`, `assist_points` | Expected points from each source |
| `component_model_total` | Total before player-history calibration |
| `player_history_weight` | Weight assigned to the player's history |
| `history_adjustment_points` | Points added or removed by historical calibration |
| `component_total` | Final calibrated component estimate before availability |
| `expected_points` | Final estimate after availability |

The component method is useful when you want to understand *why* a player has a particular
forecast. The direct method remains the default for optimization and captain ranking because it
has performed better on held-out ranking and captain tests.

You can optimize from component predictions for comparison:

```powershell
uv run fpl-bot optimize `
	--predictions artifacts/component_predictions.csv `
	--output artifacts/component_optimized_team.csv
```

## Backtesting and Explanations

Backtesting hides the latest completed gameweek during training, predicts it, and then compares
the estimates with the known results.

Direct backtest:

```powershell
uv run fpl-bot backtest
```

Main outputs:

- `artifacts/latest_round_backtest.csv`: prediction versus actual points for every player.
- `artifacts/latest_round_explanations.csv`: strongest feature effects for each prediction.
- `artifacts/latest_round_feature_importance.csv`: overall feature importance.
- `artifacts/latest_round_metrics.json`: MAE, RMSE, and rank correlation.

Component backtest:

```powershell
uv run fpl-bot backtest-components --player "Erling Haaland"
```

Main outputs:

- `artifacts/latest_round_component_backtest.csv`
- `artifacts/latest_round_component_metrics.json`
- `artifacts/charts/erling_haaland_component_forecast.png`

## Which Option Should I Use?

| Goal | Recommended option |
| --- | --- |
| Rank players | Direct |
| Select squad and starting XI | Direct predictions with `optimize` |
| Select captain and vice-captain | Direct next-match prediction |
| Explain where a forecast comes from | Components with player history |
| Compare model behavior | Run both and backtest both |

On the current four-gameweek chronological holdout, direct prediction has stronger RMSE, rank
correlation, and top-15 selection. The history-calibrated component model has slightly better MAE
and more predictions within one point. This is a small sample, so model quality should be checked
again as more completed gameweeks become available.

## Common Problems

- **`uv` is not recognized:** install uv, close the terminal, and open it again.
- **Model file not found:** run the matching training command before prediction.
- **Players do not align:** every player in `data/last_5.csv` must appear exactly once in
	`data/next_5.csv`, with the same spelling.
- **Availability error:** values must be from 0 to 100.
- **Permission denied for an output CSV:** close the file in Excel and rerun the command.
- **Want command-specific options:** run, for example, `uv run fpl-bot optimize --help`.
