from __future__ import annotations

from datetime import UTC, datetime
from math import exp, sqrt
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from fpl_bot.model import (
    CATEGORICAL_FEATURES,
    TARGET,
    _build_pipeline,
    _metrics,
    _required_columns,
    chronological_split,
    select_feature_columns,
)

COMPONENT_MODEL_VERSION = 3
PLAYER_HISTORY_PRIOR_GAMES = 5.0
COMPONENT_NAMES = (
    "plays",
    "sixty_given_play",
    "goals_given_play",
    "assists_given_play",
    "clean_sheet_given_sixty",
    "bonus_given_play",
    "defcon_given_play",
    "yellow_given_play",
    "red_cards_given_play",
    "own_goals_given_play",
    "penalties_missed_given_play",
    "penalties_saved_given_play",
    "conceded_given_play",
    "saves_given_play",
)
BINARY_COMPONENTS = {
    "plays",
    "sixty_given_play",
    "clean_sheet_given_sixty",
    "defcon_given_play",
    "yellow_given_play",
}


def reconstruct_observed_points(frame: pd.DataFrame) -> pd.DataFrame:
    """Compose available observed labels using official FPL point rules."""
    required = {
        "position",
        "y_minutes",
        "y_goals_scored",
        "y_assists",
        "y_clean_sheets",
        "y_bonus",
        "y_defcon_points",
        "y_yellow_cards",
        "y_red_cards",
        "y_own_goals",
        "y_penalties_missed",
        "y_penalties_saved",
        "y_goals_conceded",
        "y_saves",
    }
    _required_columns(frame, required, "component labels")
    goal_value = frame["position"].map({"GK": 6, "DEF": 6, "MID": 5, "FWD": 4})
    clean_sheet_value = frame["position"].map(
        {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
    )
    defensive = frame["position"].isin(["GK", "DEF"])
    goalkeeper = frame["position"].eq("GK")
    points = pd.DataFrame(index=frame.index)
    points["appearance_points"] = frame["y_minutes"].gt(0).astype(int) + frame[
        "y_minutes"
    ].ge(60).astype(int)
    points["goal_points"] = frame["y_goals_scored"] * goal_value
    points["assist_points"] = frame["y_assists"] * 3
    points["clean_sheet_points"] = frame["y_clean_sheets"] * clean_sheet_value
    points["bonus_points"] = frame["y_bonus"]
    points["defcon_points"] = frame["y_defcon_points"]
    points["yellow_points"] = -frame["y_yellow_cards"]
    points["red_card_points"] = -3 * frame["y_red_cards"]
    points["own_goal_points"] = -2 * frame["y_own_goals"]
    points["penalty_missed_points"] = -2 * frame["y_penalties_missed"]
    points["penalty_saved_points"] = 5 * frame["y_penalties_saved"] * goalkeeper
    points["conceded_points"] = -(frame["y_goals_conceded"] // 2) * defensive
    points["save_points"] = (frame["y_saves"] // 3) * goalkeeper
    points["component_total"] = points.sum(axis=1)
    return points


def _preprocessor(features: list[str]) -> ColumnTransformer:
    categorical = [column for column in CATEGORICAL_FEATURES if column in features]
    numeric = [column for column in features if column not in categorical]
    return ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )


def _component_estimator(name: str) -> Any:
    common = {
        "learning_rate": 0.05,
        "max_iter": 150,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "random_state": 42,
    }
    if name in BINARY_COMPONENTS:
        return HistGradientBoostingClassifier(**common)
    return HistGradientBoostingRegressor(loss="poisson", **common)


def _component_target(frame: pd.DataFrame, name: str) -> tuple[pd.Series, pd.Series]:
    played = frame["y_minutes"].gt(0)
    sixty = frame["y_minutes"].ge(60)
    if name == "plays":
        return pd.Series(True, index=frame.index), played.astype(int)
    if name == "sixty_given_play":
        return played, sixty.astype(int)
    if name == "goals_given_play":
        return played, frame["y_goals_scored"]
    if name == "assists_given_play":
        return played, frame["y_assists"]
    if name == "clean_sheet_given_sixty":
        return sixty, frame["y_clean_sheets"].astype(int)
    if name == "bonus_given_play":
        return played, frame["y_bonus"]
    if name == "defcon_given_play":
        return played, frame["y_defcon_points"].gt(0).astype(int)
    if name == "yellow_given_play":
        return played, frame["y_yellow_cards"].gt(0).astype(int)
    if name == "red_cards_given_play":
        return played, frame["y_red_cards"]
    if name == "own_goals_given_play":
        return played, frame["y_own_goals"]
    if name == "penalties_missed_given_play":
        return played, frame["y_penalties_missed"]
    if name == "penalties_saved_given_play":
        return played & frame["position"].eq("GK"), frame["y_penalties_saved"]
    if name == "conceded_given_play":
        return played & frame["position"].isin(["GK", "DEF"]), frame[
            "y_goals_conceded"
        ]
    if name == "saves_given_play":
        return played & frame["position"].eq("GK"), frame["y_saves"]
    raise ValueError(f"Unknown component: {name}")


def _fit_component_models(
    frame: pd.DataFrame, features: list[str]
) -> dict[str, Pipeline]:
    models = {}
    for name in COMPONENT_NAMES:
        eligible, target = _component_target(frame, name)
        if not eligible.any():
            raise ValueError(f"No eligible training rows for component: {name}")
        eligible_target = target.loc[eligible]
        if name in BINARY_COMPONENTS and eligible_target.nunique() < 2:
            raise ValueError(f"Component {name} requires both binary target classes")
        pipeline = Pipeline(
            [
                ("preprocessing", _preprocessor(features)),
                ("estimator", _component_estimator(name)),
            ]
        )
        pipeline.fit(frame.loc[eligible, features], eligible_target)
        models[name] = pipeline
    return models


def _positive_probability(model: Pipeline, frame: pd.DataFrame) -> pd.Series:
    probabilities = model.predict_proba(frame)
    classes = model.named_steps["estimator"].classes_
    positive_index = list(classes).index(1)
    return pd.Series(probabilities[:, positive_index], index=frame.index)


def _expected_rate(model: Pipeline, frame: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(frame), index=frame.index).clip(lower=0)


def _expected_poisson_floor_one(rate: float, divisor: int) -> float:
    if rate <= 0:
        return 0.0
    probability = exp(-rate)
    expectation = 0.0
    upper = max(50, int(rate + 10 * sqrt(rate + 1)))
    for count in range(1, upper + 1):
        probability *= rate / count
        expectation += (count // divisor) * probability
    return expectation


def expected_poisson_floor(rate: pd.Series, divisor: int) -> pd.Series:
    """Return E[floor(X/divisor)] for Poisson rates."""
    if divisor < 1:
        raise ValueError("divisor must be positive")
    return rate.map(lambda value: _expected_poisson_floor_one(float(value), divisor))


def calibrate_with_player_history(
    component_total: pd.Series,
    frame: pd.DataFrame,
    prior_games: float = PLAYER_HISTORY_PRIOR_GAMES,
) -> pd.DataFrame:
    """Shrink component totals toward leakage-safe pre-match player history."""
    if prior_games <= 0:
        raise ValueError("prior_games must be positive")
    _required_columns(
        frame,
        {"n_prior_games", "avg_total_points"},
        "player-history calibration data",
    )
    games = pd.to_numeric(frame["n_prior_games"], errors="coerce").fillna(0).clip(0)
    historical_points = pd.to_numeric(
        frame["avg_total_points"], errors="coerce"
    ).fillna(component_total)
    weight = games / (games + prior_games)
    adjustment = weight * (historical_points - component_total)
    return pd.DataFrame(
        {
            "player_history_weight": weight,
            "history_adjustment_points": adjustment,
            "component_total": component_total + adjustment,
        },
        index=frame.index,
    )


def _approach_metrics(
    validation: pd.DataFrame, predicted: pd.Series
) -> dict[str, Any]:
    actual = validation[TARGET]
    metrics: dict[str, Any] = _metrics(actual, predicted)
    absolute_error = actual.sub(predicted).abs()
    metrics.update(
        {
            "median_absolute_error": float(median_absolute_error(actual, predicted)),
            "within_one_point": float(absolute_error.le(1).mean()),
            "within_two_points": float(absolute_error.le(2).mean()),
            "within_three_points": float(absolute_error.le(3).mean()),
        }
    )
    ranked = validation[["season", "round", TARGET]].copy()
    ranked["predicted"] = predicted
    top_fifteen = (
        ranked.sort_values(
            ["season", "round", "predicted"], ascending=[True, True, False]
        )
        .groupby(["season", "round"], sort=False)
        .head(15)
    )
    by_round = top_fifteen.groupby(["season", "round"])[TARGET].mean()
    metrics["top_15_actual_mean"] = float(top_fifteen[TARGET].mean())
    metrics["top_15_actual_mean_by_round"] = {
        f"{season} GW{int(round_number)}": float(value)
        for (season, round_number), value in by_round.items()
    }
    return metrics


def predict_component_points(
    bundle: dict[str, Any], frame: pd.DataFrame
) -> pd.DataFrame:
    """Predict interpretable expected point components for fixture rows."""
    features = bundle["feature_columns"]
    _required_columns(frame, set(features), "component prediction data")
    models = bundle["models"]

    probability_play = _positive_probability(models["plays"], frame[features])
    probability_sixty_given_play = _positive_probability(
        models["sixty_given_play"], frame[features]
    )
    probability_sixty = probability_play * probability_sixty_given_play
    probability_clean_sheet_given_sixty = _positive_probability(
        models["clean_sheet_given_sixty"], frame[features]
    )
    probability_defcon_given_play = _positive_probability(
        models["defcon_given_play"], frame[features]
    )
    probability_yellow_given_play = _positive_probability(
        models["yellow_given_play"], frame[features]
    )

    goal_rate = _expected_rate(models["goals_given_play"], frame[features])
    assist_rate = _expected_rate(models["assists_given_play"], frame[features])
    bonus_rate = _expected_rate(models["bonus_given_play"], frame[features])
    red_card_rate = _expected_rate(models["red_cards_given_play"], frame[features])
    own_goal_rate = _expected_rate(models["own_goals_given_play"], frame[features])
    penalty_missed_rate = _expected_rate(
        models["penalties_missed_given_play"], frame[features]
    )
    penalty_saved_rate = _expected_rate(
        models["penalties_saved_given_play"], frame[features]
    )
    conceded_rate = _expected_rate(models["conceded_given_play"], frame[features])
    save_rate = _expected_rate(models["saves_given_play"], frame[features])

    goal_value = frame["position"].map({"GK": 6, "DEF": 6, "MID": 5, "FWD": 4})
    clean_sheet_value = frame["position"].map(
        {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
    )
    defensive = frame["position"].isin(["GK", "DEF"])
    goalkeeper = frame["position"].eq("GK")

    result = pd.DataFrame(index=frame.index)
    result["probability_play"] = probability_play
    result["probability_sixty"] = probability_sixty
    result["expected_goals"] = probability_play * goal_rate
    result["expected_assists"] = probability_play * assist_rate
    result["expected_clean_sheet"] = (
        probability_sixty * probability_clean_sheet_given_sixty
    )
    result["appearance_points"] = probability_play + probability_sixty
    result["goal_points"] = result["expected_goals"] * goal_value
    result["assist_points"] = result["expected_assists"] * 3
    result["clean_sheet_points"] = result["expected_clean_sheet"] * clean_sheet_value
    result["bonus_points"] = probability_play * bonus_rate
    result["defcon_points"] = probability_play * probability_defcon_given_play * 2
    result["yellow_points"] = -probability_play * probability_yellow_given_play
    result["red_card_points"] = -3 * probability_play * red_card_rate
    result["own_goal_points"] = -2 * probability_play * own_goal_rate
    result["penalty_missed_points"] = -2 * probability_play * penalty_missed_rate
    result["penalty_saved_points"] = (
        5 * probability_play * penalty_saved_rate * goalkeeper
    )
    result["conceded_points"] = (
        -probability_play * expected_poisson_floor(conceded_rate, 2) * defensive
    )
    result["save_points"] = (
        probability_play * expected_poisson_floor(save_rate, 3) * goalkeeper
    )
    point_columns = [column for column in result if column.endswith("_points")]
    result["component_model_total"] = result[point_columns].sum(axis=1)
    calibration = calibrate_with_player_history(result["component_model_total"], frame)
    result = result.join(calibration)
    return result


def train_component_models(frame: pd.DataFrame) -> dict[str, Any]:
    """Compare component and direct models chronologically, then refit components."""
    original_rows = len(frame)
    clean = frame.drop_duplicates().copy()
    if clean[TARGET].isna().any():
        raise ValueError(f"Training target {TARGET} contains null values")
    features = select_feature_columns(clean)
    train, validation = chronological_split(clean)

    evaluation_models = _fit_component_models(train, features)
    evaluation_bundle = {
        "models": evaluation_models,
        "feature_columns": features,
    }
    component_prediction = predict_component_points(evaluation_bundle, validation)
    component_metrics = _approach_metrics(
        validation, component_prediction["component_total"]
    )

    direct_model = _build_pipeline(train, features)
    direct_model.fit(train[features], train[TARGET])
    direct_metrics = _approach_metrics(
        validation,
        pd.Series(direct_model.predict(validation[features]), index=validation.index),
    )
    comparison = {
        "component": component_metrics,
        "direct": direct_metrics,
        "baseline_mae": float(
            mean_absolute_error(validation[TARGET], validation["avg_total_points"])
        ),
    }

    observed = reconstruct_observed_points(validation)
    comparison["label_reconstruction"] = {
        "exact_percentage": float(
            100 * observed["component_total"].eq(validation[TARGET]).mean()
        ),
        "mae": float(
            mean_absolute_error(validation[TARGET], observed["component_total"])
        ),
    }

    return {
        "version": COMPONENT_MODEL_VERSION,
        "type": "component",
        "models": _fit_component_models(clean, features),
        "feature_columns": features,
        "comparison": comparison,
        "training": {
            "rows": len(clean),
            "duplicates_removed": original_rows - len(clean),
            "seasons": sorted(clean["season"].astype(str).unique().tolist()),
            "validation_seasons": sorted(
                validation["season"].astype(str).unique().tolist()
            ),
            "validation_rounds": sorted(
                int(value) for value in validation["round"].unique()
            ),
            "trained_at_utc": datetime.now(UTC).isoformat(),
        },
    }


def save_component_models(bundle: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)


def load_component_models(path: str | Path) -> dict[str, Any]:
    bundle = joblib.load(path)
    if bundle.get("version") != COMPONENT_MODEL_VERSION or bundle.get("type") != "component":
        raise ValueError("Unsupported component model bundle")
    return bundle


def predict_components_next_five(
    bundle: dict[str, Any],
    recent_features: pd.DataFrame,
    fixtures: pd.DataFrame,
) -> pd.DataFrame:
    """Score all component contributions over five supplied fixture contexts."""
    features = bundle["feature_columns"]
    _required_columns(recent_features, set(features) | {"player", "team"}, "last_5")
    fixture_columns = {
        "player",
        "team",
        "price",
        "form",
        "availability",
        *{f"fdr_{horizon}" for horizon in range(1, 6)},
        *{f"is_home_{horizon}" for horizon in range(1, 6)},
    }
    _required_columns(fixtures, fixture_columns, "next_5")
    if recent_features.duplicated("player").any():
        raise ValueError("last_5 must contain one row per player")
    if fixtures.duplicated("player").any():
        raise ValueError("next_5 must contain one row per player")

    recent_columns = list(dict.fromkeys(["player", "position", *features]))
    merged = recent_features.loc[:, recent_columns].copy().merge(
        fixtures,
        on="player",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = merged.loc[merged["_merge"].ne("both"), ["player", "_merge"]]
    if not unmatched.empty:
        raise ValueError(
            f"last_5 and next_5 players do not align: {unmatched.to_dict('records')}"
        )
    if not merged["availability"].between(0, 100).all():
        raise ValueError("availability must be between 0 and 100")
    merged = merged.drop(columns="_merge")

    horizon_predictions = []
    for horizon in range(1, 6):
        scoring = merged.copy()
        scoring["fdr"] = scoring[f"fdr_{horizon}"]
        scoring["is_home"] = scoring[f"is_home_{horizon}"]
        components = predict_component_points(bundle, scoring)
        output = scoring[
            ["player", "team", "position", "price", "form", "availability"]
        ].copy()
        output["fixture_horizon"] = horizon
        output["fdr"] = scoring["fdr"]
        output["is_home"] = scoring["is_home"]
        output = pd.concat([output, components], axis=1)
        output["expected_points_raw"] = output["component_total"]
        output["expected_points"] = (
            output["expected_points_raw"] * output["availability"] / 100
        )
        horizon_predictions.append(output)

    predictions = pd.concat(horizon_predictions, ignore_index=True)
    next_match = predictions.loc[
        predictions["fixture_horizon"].eq(1), ["player", "team", "expected_points"]
    ].rename(columns={"expected_points": "expected_points_next_match"})
    totals = predictions.groupby(["player", "team"], as_index=False)[
        "expected_points"
    ].sum()
    totals = totals.rename(columns={"expected_points": "expected_points_next_5"})
    predictions = predictions.merge(
        next_match, on=["player", "team"], validate="many_to_one"
    ).merge(
        totals, on=["player", "team"], validate="many_to_one"
    )
    predictions["fixture_rank"] = (
        predictions.groupby("fixture_horizon")["expected_points"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    return predictions.sort_values(
        ["fixture_horizon", "expected_points"], ascending=[True, False]
    ).reset_index(drop=True)