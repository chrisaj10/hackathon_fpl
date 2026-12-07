from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import pandas as pd
from ortools.sat.python import cp_model

SQUAD_POSITION_COUNTS = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
REQUIRED_COLUMNS = {
    "player",
    "team",
    "position",
    "price",
    "fixture_horizon",
    "expected_points",
}


def _scaled_integer(value: float, scale: int) -> int:
    return int(
        (Decimal(str(value)) * scale).quantize(
            Decimal(1), rounding=ROUND_HALF_UP
        )
    )


def _player_projections(predictions: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing required columns: {sorted(missing)}")

    static_columns = ["team", "position", "price"]
    inconsistent = predictions.groupby("player")[static_columns].nunique().gt(1).any(axis=1)
    if inconsistent.any():
        players = inconsistent.index[inconsistent].tolist()
        raise ValueError(f"Player attributes vary across fixtures: {players[:5]}")

    next_match = predictions.loc[predictions["fixture_horizon"].eq(1)]
    next_match_counts = next_match.groupby("player").size()
    invalid_next_match = predictions["player"].drop_duplicates()[
        ~predictions["player"].drop_duplicates().isin(
            next_match_counts.index[next_match_counts.eq(1)]
        )
    ]
    if not invalid_next_match.empty:
        raise ValueError(
            "Each player must have exactly one fixture_horizon=1 prediction: "
            f"{invalid_next_match.head().tolist()}"
        )

    projections = (
        predictions.groupby("player", as_index=False)
        .agg(
            team=("team", "first"),
            position=("position", "first"),
            price=("price", "first"),
            expected_points_next_5_average=("expected_points", "mean"),
            expected_points_next_5_total=("expected_points", "sum"),
        )
        .merge(
            next_match[["player", "expected_points"]].rename(
                columns={"expected_points": "expected_points_next_match"}
            ),
            on="player",
            validate="one_to_one",
        )
        .sort_values("player")
        .reset_index(drop=True)
    )
    invalid_positions = set(projections["position"]) - set(SQUAD_POSITION_COUNTS)
    if invalid_positions:
        raise ValueError(f"Unknown positions: {sorted(invalid_positions)}")
    return projections


def optimize_team(
    predictions: pd.DataFrame,
    budget: float = 100.0,
    time_limit_seconds: float = 30.0,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    players = _player_projections(predictions)
    model = cp_model.CpModel()
    indexes = range(len(players))

    squad = [model.new_bool_var(f"squad_{index}") for index in indexes]
    start = [model.new_bool_var(f"start_{index}") for index in indexes]
    captain = [model.new_bool_var(f"captain_{index}") for index in indexes]
    vice = [model.new_bool_var(f"vice_{index}") for index in indexes]

    model.add(sum(squad) == 15)
    model.add(sum(start) == 11)
    for index in indexes:
        model.add(start[index] <= squad[index])
        model.add(captain[index] <= start[index])
        model.add(vice[index] <= start[index])
        model.add(captain[index] + vice[index] <= 1)

    model.add(sum(captain) == 1)
    model.add(sum(vice) == 1)

    for position, count in SQUAD_POSITION_COUNTS.items():
        position_indexes = players.index[players["position"].eq(position)]
        model.add(sum(squad[index] for index in position_indexes) == count)

    goalkeeper_indexes = players.index[players["position"].eq("GK")]
    defender_indexes = players.index[players["position"].eq("DEF")]
    forward_indexes = players.index[players["position"].eq("FWD")]
    model.add(sum(start[index] for index in goalkeeper_indexes) == 1)
    model.add(sum(start[index] for index in defender_indexes) >= 3)
    model.add(sum(start[index] for index in forward_indexes) >= 1)

    for club in players["team"].unique():
        club_indexes = players.index[players["team"].eq(club)]
        model.add(sum(squad[index] for index in club_indexes) <= 3)

    prices = [_scaled_integer(price, 10) for price in players["price"]]
    budget_units = _scaled_integer(budget, 10)
    model.add(sum(prices[index] * squad[index] for index in indexes) <= budget_units)

    expected_points_next_5_average = [
        _scaled_integer(value, 1000)
        for value in players["expected_points_next_5_average"]
    ]
    expected_points_next_match = [
        _scaled_integer(value, 1000)
        for value in players["expected_points_next_match"]
    ]
    starting_xi_score = sum(
        expected_points_next_5_average[index] * start[index] for index in indexes
    )
    squad_score = sum(
        expected_points_next_5_average[index] * squad[index] for index in indexes
    )
    squad_score_range = 2 * sum(
        abs(value) for value in expected_points_next_5_average
    )
    team_objective = starting_xi_score * (squad_score_range + 1) + squad_score
    model.maximize(team_objective)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 8
    team_status = solver.solve(model)
    if team_status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError(
            "No feasible FPL team found; "
            f"solver status: {solver.status_name(team_status)}"
        )

    for index in indexes:
        model.add(squad[index] == solver.value(squad[index]))
        model.add(start[index] == solver.value(start[index]))
    captain_score = sum(
        expected_points_next_match[index] * captain[index] for index in indexes
    )
    vice_score = sum(
        expected_points_next_match[index] * vice[index] for index in indexes
    )
    vice_score_range = 2 * max(abs(value) for value in expected_points_next_match)
    model.maximize(captain_score * (vice_score_range + 1) + vice_score)
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError(
            "No feasible captain assignment found; "
            f"solver status: {solver.status_name(status)}"
        )

    selected_indexes = [index for index in indexes if solver.value(squad[index])]
    result = players.loc[selected_indexes].copy()
    result["is_starting"] = [solver.value(start[index]) for index in selected_indexes]
    result["is_captain"] = [solver.value(captain[index]) for index in selected_indexes]
    result["is_vice_captain"] = [solver.value(vice[index]) for index in selected_indexes]
    result["role"] = "Bench"
    result.loc[result["is_starting"].eq(1), "role"] = "Starter"
    result.loc[result["is_vice_captain"].eq(1), "role"] = "Vice Captain"
    result.loc[result["is_captain"].eq(1), "role"] = "Captain"
    role_order = {"Captain": 0, "Vice Captain": 1, "Starter": 2, "Bench": 3}
    result["_role_order"] = result["role"].map(role_order)
    result = result.sort_values(
        ["_role_order", "position", "expected_points_next_5_average"],
        ascending=[True, True, False],
    ).drop(columns="_role_order")

    starters = result["is_starting"].eq(1)
    starter_players = result.loc[starters, "player"]
    starter_predictions = predictions.loc[predictions["player"].isin(starter_players)]
    xi_by_horizon = starter_predictions.groupby("fixture_horizon")[
        "expected_points"
    ].sum()
    best_captain_by_horizon = starter_predictions.groupby("fixture_horizon")[
        "expected_points"
    ].max()
    with_captain_by_horizon = xi_by_horizon + best_captain_by_horizon
    next_match_with_captain = float(with_captain_by_horizon.loc[1])
    five_gameweek_with_captain = float(with_captain_by_horizon.sum())
    summary: dict[str, float | int | str] = {
        "solver_status": solver.status_name(status),
        "squad_cost": round(float(result["price"].sum()), 1),
        "starting_xi_expected_points_next_5_average": round(
            float(result.loc[starters, "expected_points_next_5_average"].sum()), 3
        ),
        "captain_expected_points": round(
            float(
                result.loc[
                    result["is_captain"].eq(1), "expected_points_next_match"
                ].iloc[0]
            ),
            3,
        ),
        "next_match_expected_points_with_captain": round(
            next_match_with_captain, 3
        ),
        "next_5_expected_points_with_best_captain": round(
            five_gameweek_with_captain, 3
        ),
        "next_5_average_points_with_best_captain": round(
            five_gameweek_with_captain / len(with_captain_by_horizon), 3
        ),
    }
    return result.reset_index(drop=True), summary