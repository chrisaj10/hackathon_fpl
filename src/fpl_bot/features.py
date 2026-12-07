from collections import deque

import pandas as pd

KEY_COLUMNS = ["season", "fpl_fixture_id", "fpl_player_id"]
REQUIRED_COLUMNS = [
    *KEY_COLUMNS,
    "kickoff_utc",
    "row_status",
    "fixture_fdr",
    "target_minutes",
    "target_started",
    "target_goals",
    "target_assists",
]
LAST_FIVE_FEATURE_COLUMNS = [
    "l5_fixture_count",
    "l5_fdr_avg",
    "l5_appearance_count",
    "l5_start_count",
    "l5_minutes",
    "l5_start_rate",
    "l5_60_rate",
    "l5_goals",
    "l5_assists",
]


def _validate_input(frame: pd.DataFrame) -> None:
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    if frame.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"Duplicate player-fixture keys in {KEY_COLUMNS}")

    invalid_statuses = set(frame["row_status"].dropna().astype(str)) - {
        "complete",
        "upcoming",
    }
    if invalid_statuses:
        raise ValueError(f"Invalid row_status values: {sorted(invalid_statuses)}")

    fdr = pd.to_numeric(frame["fixture_fdr"], errors="coerce")
    if fdr.isna().any() or not fdr.between(1, 5).all():
        raise ValueError("fixture_fdr must contain integers from 1 to 5")

    complete = frame["row_status"].astype(str).eq("complete")
    completed_targets = [
        "target_minutes",
        "target_started",
        "target_goals",
        "target_assists",
    ]
    if frame.loc[complete, completed_targets].isna().any(axis=None):
        raise ValueError("Completed rows must contain all required targets")


def build_last_five_features(
    player_fixtures: pd.DataFrame,
    *,
    window: int = 5,
) -> pd.DataFrame:
    """Build pre-match features from each player's prior completed club fixtures.

    Input must contain one row for every player and club fixture, including
    zero-minute rows when the player did not appear.
    """
    if window < 1:
        raise ValueError("window must be at least 1")

    _validate_input(player_fixtures)
    frame = player_fixtures.copy()
    frame["kickoff_utc"] = pd.to_datetime(frame["kickoff_utc"], utc=True)
    if frame["kickoff_utc"].isna().any():
        raise ValueError("kickoff_utc contains invalid timestamps")

    frame = frame.sort_values(
        ["season", "fpl_player_id", "kickoff_utc", "fpl_fixture_id"],
        kind="stable",
    ).reset_index(drop=True)

    values: dict[str, list[float | int | None]] = {
        column: [None] * len(frame) for column in LAST_FIVE_FEATURE_COLUMNS
    }

    grouped_positions = frame.groupby(
        ["season", "fpl_player_id"], sort=False, observed=True
    ).indices
    for positions in grouped_positions.values():
        completed_history: deque[int] = deque(maxlen=window)
        for position in positions:
            history = frame.iloc[list(completed_history)]
            fixture_count = len(history)
            appearance_count = int((history["target_minutes"] > 0).sum())

            values["l5_fixture_count"][position] = fixture_count
            values["l5_fdr_avg"][position] = (
                float(history["fixture_fdr"].mean()) if fixture_count else None
            )
            values["l5_appearance_count"][position] = appearance_count
            values["l5_start_count"][position] = int(history["target_started"].sum())
            values["l5_minutes"][position] = float(history["target_minutes"].sum())
            values["l5_start_rate"][position] = (
                float(history["target_started"].sum() / fixture_count)
                if fixture_count
                else None
            )
            values["l5_60_rate"][position] = (
                float((history["target_minutes"] >= 60).sum() / appearance_count)
                if appearance_count
                else None
            )
            values["l5_goals"][position] = float(history["target_goals"].sum())
            values["l5_assists"][position] = float(history["target_assists"].sum())

            if frame.at[position, "row_status"] == "complete":
                completed_history.append(position)

    for column in ["l5_fixture_count", "l5_appearance_count", "l5_start_count"]:
        frame[column] = pd.array(values[column], dtype="Int8")
    for column in set(LAST_FIVE_FEATURE_COLUMNS) - {
        "l5_fixture_count",
        "l5_appearance_count",
        "l5_start_count",
    }:
        frame[column] = pd.array(values[column], dtype="Float32")

    return frame
