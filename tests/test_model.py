from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fpl_bot.backtest import backtest_latest_round, latest_round_split
from fpl_bot.model import (
    chronological_split,
    load_model,
    predict_next_five,
    save_model,
    select_feature_columns,
    train_expected_points_model,
)


def training_rows() -> pd.DataFrame:
    rows = []
    for season_index, season in enumerate(("2024/2025", "2025/2026")):
        for round_number in range(1, 7):
            for player_index, (player, team, position) in enumerate(
                (("A", "Arsenal", "MID"), ("B", "Brighton", "DEF"))
            ):
                form = player_index + round_number / 10 + season_index
                rows.append(
                    {
                        "player": player,
                        "team": team,
                        "season": season,
                        "round": round_number,
                        "opponent": "Chelsea",
                        "is_home": round_number % 2,
                        "fdr": round_number % 5 + 1,
                        "position": position,
                        "n_prior_games": round_number - 1,
                        "avg_total_points": form,
                        "avg_minutes": 45 + form,
                        "y_total_points": round(form + player_index),
                        "y_goals_scored": 0,
                        "y_assists": 0,
                        "y_minutes": 60,
                        "y_bonus": 0,
                        "y_clean_sheets": 0,
                        "y_defcon_points": 0,
                        "y_yellow_cards": 0,
                        "y_goals_conceded": 0,
                        "y_saves": 0,
                    }
                )
    return pd.DataFrame(rows)


def test_features_exclude_all_targets_and_audit_identifiers() -> None:
    frame = training_rows()
    frame["y_future_target"] = 1
    features = select_feature_columns(frame)

    assert not any(column.startswith("y_") for column in features)
    assert "player" not in features
    assert "team" not in features
    assert "season" not in features
    assert "round" not in features
    assert "opponent" not in features
    assert {"position", "fdr", "is_home"} <= set(features)


def test_chronological_split_holds_out_latest_season() -> None:
    train, validation = chronological_split(training_rows())

    assert set(train["season"]) == {"2024/2025"}
    assert set(validation["season"]) == {"2025/2026"}


def test_latest_round_backtest_is_leakage_safe() -> None:
    history = training_rows()
    train, validation, season, round_number = latest_round_split(history)

    assert season == "2025/2026"
    assert round_number == 6
    assert len(validation) == 2
    assert not (
        train["season"].eq(season) & train["round"].eq(round_number)
    ).any()

    predictions, explanations, importance, metrics = backtest_latest_round(
        history, top_features=3
    )
    contaminated = history.copy()
    contaminated.loc[
        contaminated["season"].eq(season)
        & contaminated["round"].eq(round_number),
        "y_total_points",
    ] = 1_000
    contaminated_predictions, _, _, _ = backtest_latest_round(
        contaminated, top_features=3
    )

    np.testing.assert_allclose(
        predictions.sort_values("player")["predicted_points"],
        contaminated_predictions.sort_values("player")["predicted_points"],
    )
    assert len(explanations) == 6
    assert not importance.empty
    assert metrics["shap_reconstruction_max_error"] < 1e-6


def test_train_save_load_and_predict_next_five(tmp_path: Path) -> None:
    history = training_rows()
    bundle = train_expected_points_model(history)
    model_path = tmp_path / "model.joblib"
    save_model(bundle, model_path)
    loaded = load_model(model_path)

    recent = history.loc[
        history["season"].eq("2025/2026") & history["round"].eq(6)
    ].copy()
    recent = recent.drop(
        columns=[column for column in recent if column.startswith("y_")]
    )
    fixtures = recent[["player", "team"]].copy()
    fixtures.loc[fixtures["player"].eq("A"), "team"] = "Man City"
    fixtures["price"] = [9.0, 5.0]
    fixtures["form"] = [6.0, 4.0]
    fixtures["availability"] = [100, 50]
    for horizon in range(1, 6):
        fixtures[f"fdr_{horizon}"] = horizon
        fixtures[f"is_home_{horizon}"] = horizon % 2

    predictions = predict_next_five(loaded, recent, fixtures)

    assert len(predictions) == 10
    assert predictions.groupby("player").size().eq(5).all()
    assert predictions["expected_points"].notna().all()
    assert predictions.loc[predictions["player"].eq("A"), "team"].eq("Man City").all()
    player_b = predictions.loc[predictions["player"].eq("B")]
    assert player_b["expected_points"].eq(player_b["expected_points_raw"] * 0.5).all()
    next_match = predictions.loc[
        predictions["fixture_horizon"].eq(1), ["player", "expected_points"]
    ].set_index("player")["expected_points"]
    assert predictions["expected_points_next_match"].eq(
        predictions["player"].map(next_match)
    ).all()
    assert predictions.groupby("player")["expected_points_next_5"].nunique().eq(1).all()


def test_predict_rejects_misaligned_players() -> None:
    history = training_rows()
    bundle = train_expected_points_model(history)
    recent = history.tail(2).copy()
    fixtures = pd.DataFrame(
        {
            "player": ["missing", "B"],
            "team": ["Arsenal", "Brighton"],
            "price": [9.0, 5.0],
            "form": [6.0, 4.0],
            "availability": [100, 100],
            **{f"fdr_{horizon}": [2, 3] for horizon in range(1, 6)},
            **{f"is_home_{horizon}": [1, 0] for horizon in range(1, 6)},
        }
    )

    with pytest.raises(ValueError, match="do not align"):
        predict_next_five(bundle, recent, fixtures)
