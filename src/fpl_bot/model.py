from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "y_total_points"
TARGET_COLUMNS = (
    "y_total_points",
    "y_goals_scored",
    "y_assists",
    "y_minutes",
    "y_bonus",
    "y_clean_sheets",
    "y_defcon_points",
    "y_yellow_cards",
    "y_goals_conceded",
    "y_saves",
)
AUDIT_COLUMNS = ("player", "team", "season", "round", "opponent")
CATEGORICAL_FEATURES = ("position",)
MODEL_VERSION = 2


def _required_columns(frame: pd.DataFrame, columns: set[str], source: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def select_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return the explicit pre-match feature allow-list."""
    _required_columns(
        frame,
        {TARGET, "season", "round", "team", "position", "fdr", "is_home"},
        "training data",
    )
    excluded = set(AUDIT_COLUMNS) | set(TARGET_COLUMNS)
    features = [
        column
        for column in frame.columns
        if column not in excluded and not column.startswith("y_")
    ]
    unsupported = [
        column
        for column in features
        if column not in CATEGORICAL_FEATURES
        and not is_numeric_dtype(frame[column])
        and not is_bool_dtype(frame[column])
    ]
    if unsupported:
        raise ValueError(f"Unsupported non-numeric feature columns: {unsupported}")
    return features


def chronological_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the latest season, or the final 20% of rounds in one season."""
    _required_columns(frame, {"season", "round"}, "training data")
    seasons = sorted(frame["season"].astype(str).unique())
    if len(seasons) > 1:
        validation_mask = frame["season"].astype(str).eq(seasons[-1])
    else:
        rounds = sorted(frame["round"].unique())
        validation_round_count = max(1, (len(rounds) + 4) // 5)
        validation_mask = frame["round"].isin(rounds[-validation_round_count:])

    train = frame.loc[~validation_mask].copy()
    validation = frame.loc[validation_mask].copy()
    if train.empty or validation.empty:
        raise ValueError(
            "Chronological split requires non-empty train and validation sets"
        )
    return train, validation


def _build_pipeline(frame: pd.DataFrame, features: list[str]) -> Pipeline:
    categorical = [column for column in CATEGORICAL_FEATURES if column in features]
    numeric = [column for column in features if column not in categorical]
    preprocessing = ColumnTransformer(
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
    estimator = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=250,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
    )
    return Pipeline([("preprocessing", preprocessing), ("estimator", estimator)])


def _metrics(actual: pd.Series, predicted: Any) -> dict[str, float]:
    predictions = pd.Series(predicted, index=actual.index)
    spearman = 0.0
    if actual.nunique() > 1 and predictions.nunique() > 1:
        spearman = float(actual.corr(predictions, method="spearman"))
    return {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(mean_squared_error(actual, predictions) ** 0.5),
        "spearman": spearman,
    }


def train_expected_points_model(frame: pd.DataFrame) -> dict[str, Any]:
    """Evaluate chronologically, then refit an artifact on all labeled history."""
    original_rows = len(frame)
    clean = frame.drop_duplicates().copy()
    if clean[TARGET].isna().any():
        raise ValueError(f"Training target {TARGET} contains null values")

    features = select_feature_columns(clean)
    train, validation = chronological_split(clean)
    evaluation_model = _build_pipeline(clean, features)
    evaluation_model.fit(train[features], train[TARGET])
    predicted = evaluation_model.predict(validation[features])

    metrics = _metrics(validation[TARGET], predicted)
    if "avg_total_points" in validation:
        metrics["baseline_mae"] = float(
            mean_absolute_error(validation[TARGET], validation["avg_total_points"])
        )

    production_model = clone(evaluation_model)
    production_model.fit(clean[features], clean[TARGET])
    return {
        "version": MODEL_VERSION,
        "model": production_model,
        "target": TARGET,
        "feature_columns": features,
        "metrics": metrics,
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


def save_model(bundle: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)


def load_model(path: str | Path) -> dict[str, Any]:
    bundle = joblib.load(path)
    if bundle.get("version") != MODEL_VERSION:
        raise ValueError(f"Unsupported model bundle version: {bundle.get('version')}")
    return bundle


def predict_next_five(
    bundle: dict[str, Any],
    recent_features: pd.DataFrame,
    fixtures: pd.DataFrame,
) -> pd.DataFrame:
    """Score each player against each of the five supplied fixture contexts."""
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
    if not fixtures["availability"].between(0, 100).all():
        raise ValueError("availability must be between 0 and 100")

    recent_columns = list(dict.fromkeys(["player", "position", *features]))
    recent = recent_features.loc[:, recent_columns].copy()
    merged = recent.merge(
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
    merged = merged.drop(columns="_merge")

    horizon_predictions = []
    for horizon in range(1, 6):
        scoring = merged.copy()
        scoring["fdr"] = scoring[f"fdr_{horizon}"]
        scoring["is_home"] = scoring[f"is_home_{horizon}"]
        raw = bundle["model"].predict(scoring[features])
        scoring["fixture_horizon"] = horizon
        scoring["expected_points_raw"] = raw
        scoring["expected_points"] = raw * scoring["availability"] / 100
        horizon_predictions.append(
            scoring[
                [
                    "player",
                    "team",
                    "position",
                    "price",
                    "form",
                    "availability",
                    "fixture_horizon",
                    "fdr",
                    "is_home",
                    "expected_points_raw",
                    "expected_points",
                ]
            ]
        )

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
