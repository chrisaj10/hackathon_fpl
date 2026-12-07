import pandas as pd
import pytest

from fpl_bot.optimizer import SQUAD_POSITION_COUNTS, optimize_team


def player_pool() -> pd.DataFrame:
    rows = []
    positions = ["GK"] * 3 + ["DEF"] * 7 + ["MID"] * 7 + ["FWD"] * 5
    clubs = ["Arsenal", "Brighton", "Chelsea", "Everton", "Fulham", "Leeds"]
    for player_index, position in enumerate(positions):
        for horizon in range(1, 6):
            rows.append(
                {
                    "player": f"Player {player_index}",
                    "team": clubs[player_index % len(clubs)],
                    "position": position,
                    "price": 4.0 + (player_index % 4) * 0.5,
                    "fixture_horizon": horizon,
                    "expected_points": 2.0 + player_index / 10 + horizon / 100,
                }
            )
    return pd.DataFrame(rows)


def test_optimize_team_obeys_fpl_constraints() -> None:
    team, summary = optimize_team(player_pool())

    assert len(team) == 15
    assert team.groupby("position").size().to_dict() == SQUAD_POSITION_COUNTS
    assert team.groupby("team").size().le(3).all()
    assert team["price"].sum() <= 100.0
    assert team["is_starting"].sum() == 11
    starters = team.loc[team["is_starting"].eq(1)]
    assert starters["position"].eq("GK").sum() == 1
    assert starters["position"].eq("DEF").sum() >= 3
    assert starters["position"].eq("FWD").sum() >= 1
    assert team["is_captain"].sum() == 1
    assert team["is_vice_captain"].sum() == 1
    assert not team["is_captain"].eq(1).equals(team["is_vice_captain"].eq(1))
    assert summary["solver_status"] == "OPTIMAL"


def test_captain_projection_does_not_change_five_match_team() -> None:
    predictions = player_pool()
    baseline_team, _ = optimize_team(predictions)
    predictions.loc[
        predictions["player"].eq("Player 0")
        & predictions["fixture_horizon"].eq(1),
        "expected_points",
    ] = 4.0
    predictions.loc[
        predictions["player"].eq("Player 0")
        & predictions["fixture_horizon"].eq(2),
        "expected_points",
    ] = 0.03

    team, summary = optimize_team(predictions)

    assert team["expected_points_next_5_average"].sum() == pytest.approx(
        baseline_team["expected_points_next_5_average"].sum()
    )
    assert team.loc[
        team["is_starting"].eq(1), "expected_points_next_5_average"
    ].sum() == pytest.approx(
        baseline_team.loc[
            baseline_team["is_starting"].eq(1),
            "expected_points_next_5_average",
        ].sum()
    )
    starters = team.loc[team["is_starting"].eq(1)].sort_values(
        "expected_points_next_match", ascending=False
    )
    captain = team.loc[team["is_captain"].eq(1)].iloc[0]
    vice = team.loc[team["is_vice_captain"].eq(1)].iloc[0]
    assert captain["player"] == starters.iloc[0]["player"]
    assert vice["player"] == starters.iloc[1]["player"]
    assert summary["captain_expected_points"] == pytest.approx(
        captain["expected_points_next_match"]
    )


def test_summary_distinguishes_average_and_five_gameweek_total() -> None:
    team, summary = optimize_team(player_pool())
    starters = team.loc[team["is_starting"].eq(1)]

    assert summary["starting_xi_expected_points_next_5_average"] == round(
        starters["expected_points_next_5_average"].sum(), 3
    )
    assert summary["next_5_expected_points_with_best_captain"] > 5 * summary[
        "starting_xi_expected_points_next_5_average"
    ]
    assert summary["next_5_average_points_with_best_captain"] == round(
        summary["next_5_expected_points_with_best_captain"] / 5, 3
    )