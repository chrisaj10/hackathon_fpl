import pandas as pd
import pytest

from fpl_bot.features import LAST_FIVE_FEATURE_COLUMNS, build_last_five_features


def fixture_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": ["2025-26"] * 8,
            "fpl_fixture_id": range(1, 9),
            "fpl_player_id": [101] * 8,
            "kickoff_utc": pd.date_range("2025-08-01", periods=8, freq="7D", tz="UTC"),
            "row_status": ["complete"] * 6 + ["upcoming"] * 2,
            "fixture_fdr": [1, 2, 3, 4, 5, 1, 5, 2],
            "target_minutes": [90, 0, 45, 60, 90, 30, None, None],
            "target_started": [True, False, False, True, True, False, None, None],
            "target_goals": [1, 0, 2, 0, 1, 0, None, None],
            "target_assists": [0, 0, 1, 0, 0, 1, None, None],
        }
    )


def test_last_five_uses_club_fixtures_including_dnp() -> None:
    features = build_last_five_features(fixture_rows())
    upcoming = features.loc[features["fpl_fixture_id"] == 7].iloc[0]

    assert upcoming["fixture_fdr"] == 5
    assert upcoming["l5_fixture_count"] == 5
    assert upcoming["l5_fdr_avg"] == pytest.approx(3.0)
    assert upcoming["l5_appearance_count"] == 4
    assert upcoming["l5_start_count"] == 2
    assert upcoming["l5_minutes"] == pytest.approx(225.0)
    assert upcoming["l5_start_rate"] == pytest.approx(0.4)
    assert upcoming["l5_60_rate"] == pytest.approx(0.5)
    assert upcoming["l5_goals"] == pytest.approx(3.0)
    assert upcoming["l5_assists"] == pytest.approx(2.0)


def test_partial_windows_are_preserved() -> None:
    features = build_last_five_features(fixture_rows())
    first = features.loc[features["fpl_fixture_id"] == 1].iloc[0]
    third = features.loc[features["fpl_fixture_id"] == 3].iloc[0]

    assert first["l5_fixture_count"] == 0
    assert pd.isna(first["l5_fdr_avg"])
    assert third["l5_fixture_count"] == 2
    assert third["l5_fdr_avg"] == pytest.approx(1.5)
    assert third["l5_appearance_count"] == 1


def test_current_outcomes_cannot_change_current_features() -> None:
    rows = fixture_rows()
    original = build_last_five_features(rows)

    rows.loc[rows["fpl_fixture_id"] == 6, "target_minutes"] = 0
    rows.loc[rows["fpl_fixture_id"] == 6, "target_started"] = False
    rows.loc[rows["fpl_fixture_id"] == 6, "target_goals"] = 99
    mutated = build_last_five_features(rows)

    original_row = original.loc[
        original["fpl_fixture_id"] == 6, LAST_FIVE_FEATURE_COLUMNS
    ].reset_index(drop=True)
    mutated_row = mutated.loc[
        mutated["fpl_fixture_id"] == 6, LAST_FIVE_FEATURE_COLUMNS
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(original_row, mutated_row)


def test_upcoming_rows_do_not_enter_later_upcoming_history() -> None:
    features = build_last_five_features(fixture_rows())
    upcoming = features.loc[
        features["fpl_fixture_id"].isin([7, 8]), LAST_FIVE_FEATURE_COLUMNS
    ].reset_index(drop=True)

    pd.testing.assert_series_equal(
        upcoming.iloc[0], upcoming.iloc[1], check_names=False
    )
