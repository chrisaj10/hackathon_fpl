from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from fpl_bot.components import _fit_component_models, predict_component_points
from fpl_bot.model import TARGET, _build_pipeline, _metrics, select_feature_columns


def latest_round_split(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, str, int]:
    """Hold out only the latest round while retaining all earlier history."""
    clean = frame.drop_duplicates().copy()
    latest_season = max(clean["season"].astype(str).unique())
    latest_round = int(
        clean.loc[clean["season"].astype(str).eq(latest_season), "round"].max()
    )
    validation_mask = clean["season"].astype(str).eq(latest_season) & clean[
        "round"
    ].eq(latest_round)
    train = clean.loc[~validation_mask].copy()
    validation = clean.loc[validation_mask].copy()
    if train.empty or validation.empty:
        raise ValueError("Latest-round backtest requires non-empty train and test sets")
    return train, validation, latest_season, latest_round


def backtest_latest_round(
    frame: pd.DataFrame, top_features: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Predict the latest labeled round without training or preprocessing leakage."""
    if top_features < 1:
        raise ValueError("top_features must be at least 1")

    features = select_feature_columns(frame)
    train, validation, latest_season, latest_round = latest_round_split(frame)
    model = _build_pipeline(train, features)
    model.fit(train[features], train[TARGET])
    predicted = model.predict(validation[features])

    result_columns = [
        column
        for column in (
            "player",
            "team",
            "position",
            "season",
            "round",
            "opponent",
            "fdr",
            "is_home",
            "avg_minutes",
            "avg_total_points",
            "y_minutes",
            TARGET,
        )
        if column in validation
    ]
    predictions = validation[result_columns].copy()
    predictions["predicted_points"] = predicted
    predictions["residual"] = predictions[TARGET] - predictions["predicted_points"]
    predictions["absolute_error"] = predictions["residual"].abs()

    preprocessing = model.named_steps["preprocessing"]
    estimator = model.named_steps["estimator"]
    transformed = preprocessing.transform(validation[features])
    transformed_names = preprocessing.get_feature_names_out().tolist()
    explainer = shap.TreeExplainer(estimator)
    shap_values = np.asarray(
        explainer.shap_values(transformed, check_additivity=False)
    )
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    global_importance = pd.DataFrame(
        {
            "feature": transformed_names,
            "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
            "mean_shap": shap_values.mean(axis=0),
        }
    ).sort_values("mean_absolute_shap", ascending=False, ignore_index=True)

    explanation_rows: list[dict[str, Any]] = []
    explanation_count = min(top_features, len(transformed_names))
    for row_offset, (_, player_row) in enumerate(predictions.iterrows()):
        ranked_indices = np.argsort(np.abs(shap_values[row_offset]))[::-1][
            :explanation_count
        ]
        for rank, feature_index in enumerate(ranked_indices, start=1):
            explanation_rows.append(
                {
                    "player": player_row.get("player"),
                    "team": player_row.get("team"),
                    "actual_points": player_row[TARGET],
                    "predicted_points": player_row["predicted_points"],
                    "residual": player_row["residual"],
                    "base_value": base_value,
                    "rank": rank,
                    "feature": transformed_names[feature_index],
                    "feature_value": transformed[row_offset, feature_index],
                    "shap_value": shap_values[row_offset, feature_index],
                }
            )
    explanations = pd.DataFrame(explanation_rows)

    metrics: dict[str, Any] = _metrics(validation[TARGET], predicted)
    if "avg_total_points" in validation:
        metrics["baseline_mae"] = float(
            (validation[TARGET] - validation["avg_total_points"]).abs().mean()
        )
    played_mask = validation.get("y_minutes", pd.Series(1, index=validation.index)).gt(
        0
    )
    played_metrics = _metrics(
        validation.loc[played_mask, TARGET], predicted[played_mask.to_numpy()]
    )
    metrics.update({f"played_{name}": value for name, value in played_metrics.items()})
    metrics.update(
        {
            "season": latest_season,
            "round": latest_round,
            "train_rows": len(train),
            "test_rows": len(validation),
            "played_rows": int(played_mask.sum()),
            "shap_base_value": base_value,
            "shap_reconstruction_max_error": float(
                np.max(np.abs(base_value + shap_values.sum(axis=1) - predicted))
            ),
        }
    )
    return (
        predictions.sort_values("absolute_error", ascending=False),
        explanations,
        global_importance,
        metrics,
    )


def backtest_latest_round_components(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay the latest labeled round with decomposed expected-point models."""
    features = select_feature_columns(frame)
    train, validation, latest_season, latest_round = latest_round_split(frame)
    bundle = {
        "models": _fit_component_models(train, features),
        "feature_columns": features,
    }
    components = predict_component_points(bundle, validation)

    result_columns = [
        column
        for column in (
            "player",
            "team",
            "position",
            "season",
            "round",
            "opponent",
            "fdr",
            "is_home",
            "avg_minutes",
            "avg_total_points",
            "y_minutes",
            TARGET,
        )
        if column in validation
    ]
    predictions = validation[result_columns].copy()
    predictions = predictions.join(components)
    predictions["predicted_points"] = predictions["component_total"]
    predictions["residual"] = predictions[TARGET] - predictions["predicted_points"]
    predictions["absolute_error"] = predictions["residual"].abs()

    metrics: dict[str, Any] = _metrics(
        validation[TARGET], predictions["predicted_points"]
    )
    metrics["baseline_mae"] = float(
        (validation[TARGET] - validation["avg_total_points"]).abs().mean()
    )
    played = validation["y_minutes"].gt(0)
    if played.any():
        played_metrics = _metrics(
            validation.loc[played, TARGET], predictions.loc[played, "predicted_points"]
        )
        metrics.update(
            {f"played_{name}": value for name, value in played_metrics.items()}
        )
    metrics.update(
        {
            "season": latest_season,
            "round": latest_round,
            "train_rows": len(train),
            "test_rows": len(validation),
            "played_rows": int(played.sum()),
        }
    )
    return predictions.sort_values("absolute_error", ascending=False), metrics