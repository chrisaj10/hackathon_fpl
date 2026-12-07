from pathlib import Path

import pandas as pd
import pytest

from fpl_bot.backtest import backtest_latest_round_components
from fpl_bot.components import (
    calibrate_with_player_history,
    expected_poisson_floor,
    load_component_models,
    predict_components_next_five,
    reconstruct_observed_points,
    save_component_models,
    train_component_models,
)


def component_training_rows() -> pd.DataFrame:
    rows = []
    players = (
        ("Keeper", "Arsenal", "GK"),
        ("Defender", "Brighton", "DEF"),
        ("Midfielder", "Chelsea", "MID"),
        ("Forward", "Everton", "FWD"),
    )
    for season_index, season in enumerate(("2024/2025", "2025/2026")):
        for round_number in range(1, 9):
            for player_index, (player, team, position) in enumerate(players):
                if round_number % 4 == 0:
                    minutes = 0
                elif round_number % 4 == 1:
                    minutes = 30
                else:
                    minutes = 90
                played = minutes > 0
                defensive = position in {"GK", "DEF"}
                rows.append(
                    {
                        "player": player,
                        "team": team,
                        "season": season,
                        "round": round_number,
                        "opponent": "Fulham",
                        "is_home": round_number % 2,
                        "fdr": round_number % 5 + 1,
                        "position": position,
                        "n_prior_games": round_number - 1,
                        "avg_total_points": 1 + player_index + season_index,
                        "avg_minutes": 60 + round_number,
                        "y_goals_scored": int(
                            played and position == "FWD" and round_number == 2
                        ),
                        "y_assists": int(
                            played and position == "MID" and round_number == 3
                        ),
                        "y_minutes": minutes,
                        "y_bonus": 2 if played and round_number == 6 else 0,
                        "y_clean_sheets": int(
                            minutes >= 60 and round_number % 2 == 0
                        ),
                        "y_defcon_points": (
                            2 if played and round_number % 3 == 0 else 0
                        ),
                        "y_yellow_cards": int(played and round_number == 5),
                        "y_red_cards": int(
                            played and position == "MID" and round_number == 7
                        ),
                        "y_own_goals": int(
                            played and position == "DEF" and round_number == 3
                        ),
                        "y_penalties_missed": int(
                            played and position == "FWD" and round_number == 6
                        ),
                        "y_penalties_saved": int(
                            played and position == "GK" and round_number == 6
                        ),
                        "y_goals_conceded": (
                            2
                            if played and defensive and round_number in {3, 7}
                            else 0
                        ),
                        "y_saves": (
                            4
                            if played and position == "GK" and round_number in {2, 6}
                            else 0
                        ),
                    }
                )
    frame = pd.DataFrame(rows)
    frame["y_total_points"] = reconstruct_observed_points(frame)["component_total"]
    return frame


def test_reconstructs_official_defender_points() -> None:
    row = pd.DataFrame(
        [
            {
                "position": "DEF",
                "y_minutes": 65,
                "y_goals_scored": 1,
                "y_assists": 0,
                "y_clean_sheets": 1,
                "y_bonus": 2,
                "y_defcon_points": 2,
                "y_yellow_cards": 1,
                "y_red_cards": 0,
                "y_own_goals": 0,
                "y_penalties_missed": 0,
                "y_penalties_saved": 0,
                "y_goals_conceded": 2,
                "y_saves": 0,
            }
        ]
    )

    points = reconstruct_observed_points(row).iloc[0]

    assert points["appearance_points"] == 2
    assert points["goal_points"] == 6
    assert points["clean_sheet_points"] == 4
    assert points["conceded_points"] == -1
    assert points["component_total"] == 14


def test_reconstructs_rare_event_points() -> None:
    row = pd.DataFrame(
        [
            {
                "position": "GK",
                "y_minutes": 0,
                "y_goals_scored": 0,
                "y_assists": 0,
                "y_clean_sheets": 0,
                "y_bonus": 0,
                "y_defcon_points": 0,
                "y_yellow_cards": 0,
                "y_red_cards": 1,
                "y_own_goals": 1,
                "y_penalties_missed": 1,
                "y_penalties_saved": 1,
                "y_goals_conceded": 0,
                "y_saves": 0,
            }
        ]
    )

    points = reconstruct_observed_points(row).iloc[0]

    assert points["red_card_points"] == -3
    assert points["own_goal_points"] == -2
    assert points["penalty_missed_points"] == -2
    assert points["penalty_saved_points"] == 5
    assert points["component_total"] == -2


def test_poisson_threshold_expectation_is_not_floored_mean() -> None:
    expected = expected_poisson_floor(pd.Series([0.0, 2.0]), divisor=3)

    assert expected.iloc[0] == 0
    assert expected.iloc[1] == pytest.approx(0.340126, abs=0.000001)


def test_player_history_calibration_uses_prior_match_weight() -> None:
    component_total = pd.Series([2.0, 5.0])
    history = pd.DataFrame(
        {
            "n_prior_games": [0, 5],
            "avg_total_points": [10.0, 9.0],
        }
    )

    calibrated = calibrate_with_player_history(component_total, history)

    assert calibrated["player_history_weight"].tolist() == [0.0, 0.5]
    assert calibrated["history_adjustment_points"].tolist() == [0.0, 2.0]
    assert calibrated["component_total"].tolist() == [2.0, 7.0]


def test_train_save_load_and_predict_components(tmp_path: Path) -> None:
    history = component_training_rows()
    bundle = train_component_models(history)
    model_path = tmp_path / "components.joblib"
    save_component_models(bundle, model_path)
    loaded = load_component_models(model_path)

    recent = history.loc[
        history["season"].eq("2025/2026") & history["round"].eq(8)
    ].drop(columns=[column for column in history if column.startswith("y_")])
    fixtures = recent[["player", "team"]].copy()
    fixtures.loc[fixtures["player"].eq("Midfielder"), "team"] = "Man City"
    fixtures["price"] = [5.0, 5.5, 8.0, 9.0]
    fixtures["form"] = [3.0, 4.0, 5.0, 6.0]
    fixtures["availability"] = [100, 100, 100, 50]
    for horizon in range(1, 6):
        fixtures[f"fdr_{horizon}"] = horizon
        fixtures[f"is_home_{horizon}"] = horizon % 2

    predictions = predict_components_next_five(loaded, recent, fixtures)

    assert set(bundle["comparison"]) == {
        "component",
        "direct",
        "baseline_mae",
        "label_reconstruction",
    }
    assert bundle["comparison"]["label_reconstruction"]["exact_percentage"] == 100
    assert len(predictions) == 20
    assert predictions.groupby("player").size().eq(5).all()
    assert predictions["component_total"].notna().all()
    assert predictions["probability_play"].between(0, 1).all()
    assert predictions.loc[
        predictions["player"].eq("Midfielder"), "team"
    ].eq("Man City").all()
    forward = predictions.loc[predictions["player"].eq("Forward")]
    assert forward["expected_points"].to_numpy() == pytest.approx(
        forward["expected_points_raw"].to_numpy() * 0.5
    )
    next_match = predictions.loc[
        predictions["fixture_horizon"].eq(1), ["player", "expected_points"]
    ].set_index("player")["expected_points"]
    assert predictions["expected_points_next_match"].eq(
        predictions["player"].map(next_match)
    ).all()


def test_latest_round_component_backtest_is_leakage_safe() -> None:
    history = component_training_rows()

    predictions, metrics = backtest_latest_round_components(history)

    assert metrics["season"] == "2025/2026"
    assert metrics["round"] == 8
    assert metrics["train_rows"] == len(history) - 4
    assert metrics["test_rows"] == 4
    assert predictions["component_total"].eq(predictions["predicted_points"]).all()
    assert predictions["absolute_error"].notna().all()