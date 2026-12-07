from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEAM_SHEETS = ("optimized_team", "gpt 5.5", "claude Opus 8", "gpt astra")
MODEL_LABELS = {
    "optimized_team": "CP-SAT optimizer",
    "gpt 5.5": "GPT 5.5",
    "claude Opus 8": "Claude Opus 8",
    "gpt astra": "GPT Astra",
}


def _save_figure(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def _find_player(explanations: pd.DataFrame, query: str) -> str:
    players = explanations["player"].dropna().drop_duplicates()
    exact = players.loc[players.str.casefold().eq(query.casefold())]
    if len(exact) == 1:
        return str(exact.iloc[0])
    matches = players.loc[players.str.contains(query, case=False, regex=False)]
    if len(matches) != 1:
        raise ValueError(
            f"Player query {query!r} matched {len(matches)} players: "
            f"{matches.head(10).tolist()}"
        )
    return str(matches.iloc[0])


def generate_player_explanation_chart(
    explanations: pd.DataFrame,
    player_query: str,
    output: str | Path,
) -> Path:
    """Chart the main SHAP contributions to one held-out player prediction."""
    player = _find_player(explanations, player_query)
    local = explanations.loc[explanations["player"].eq(player)].copy()
    local = local.sort_values("rank")
    first = local.iloc[0]
    base_value = float(first["base_value"])
    predicted = float(first["predicted_points"])
    actual = float(first["actual_points"])
    other_contribution = predicted - base_value - local["shap_value"].sum()

    labels = [
        f"{feature.removeprefix('num__').removeprefix('cat__')} = {value:.3g}"
        for feature, value in zip(local["feature"], local["feature_value"], strict=True)
    ]
    contributions = local["shap_value"].astype(float).tolist()
    labels.append("Other model features")
    contributions.append(other_contribution)

    figure, axis = plt.subplots(figsize=(11, 7))
    positions = np.arange(len(labels))
    colors = ["#167D8D" if value >= 0 else "#D95D4F" for value in contributions]
    bars = axis.barh(positions, contributions, color=colors)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.bar_label(bars, labels=[f"{value:+.2f}" for value in contributions], padding=3)
    axis.set_xlabel("Contribution to predicted FPL points")
    figure.suptitle(
        f"Why the model predicted {predicted:.2f} for {player}",
        x=0.12,
        y=0.98,
        ha="left",
        fontweight="bold",
    )
    figure.text(
        0.12,
        0.94,
        f"Baseline {base_value:.2f}  +  feature effects  =  predicted {predicted:.2f}  |  actual {actual:.0f}",
        color="#444444",
    )
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.grid(axis="x", alpha=0.18)
    figure.tight_layout(rect=(0, 0, 1, 0.91))

    path = Path(output)
    return _save_figure(figure, path)


def generate_component_player_chart(
    predictions: pd.DataFrame,
    player_query: str,
    output: str | Path,
) -> Path:
    """Chart one player's prediction as expected FPL scoring components."""
    players = predictions["player"].dropna().drop_duplicates()
    matches = players.loc[
        players.str.casefold().eq(player_query.casefold())
        | players.str.contains(player_query, case=False, regex=False)
    ].drop_duplicates()
    if len(matches) != 1:
        raise ValueError(
            f"Player query {player_query!r} matched {len(matches)} players: "
            f"{matches.head(10).tolist()}"
        )
    row = predictions.loc[predictions["player"].eq(matches.iloc[0])].iloc[0]
    point_columns = [
        "appearance_points",
        "goal_points",
        "assist_points",
        "clean_sheet_points",
        "bonus_points",
        "defcon_points",
        "yellow_points",
        "red_card_points",
        "own_goal_points",
        "penalty_missed_points",
        "penalty_saved_points",
        "conceded_points",
        "save_points",
        "history_adjustment_points",
    ]
    values = row[point_columns].astype(float)
    visible = values.loc[values.abs().gt(0.005)].sort_values()
    labels = [column.removesuffix("_points").replace("_", " ").title() for column in visible.index]

    figure, axis = plt.subplots(figsize=(10, 7))
    colors = ["#167D8D" if value >= 0 else "#D95D4F" for value in visible]
    bars = axis.barh(labels, visible, color=colors)
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.bar_label(bars, labels=[f"{value:+.2f}" for value in visible], padding=3)
    axis.set_xlabel("Expected FPL points")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.grid(axis="x", alpha=0.18)
    predicted = float(row["predicted_points"])
    actual = float(row["y_total_points"])
    figure.suptitle(
        f"Component forecast for {row['player']}",
        x=0.12,
        y=0.98,
        ha="left",
        fontweight="bold",
    )
    figure.text(
        0.12,
        0.94,
        f"Components sum to {predicted:.2f} expected points  |  actual {actual:.0f}",
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    return _save_figure(figure, Path(output))


def generate_global_explainability_charts(
    backtest: pd.DataFrame,
    importance: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Chart global SHAP importance and held-out prediction accuracy."""
    output = Path(output_dir)
    top = importance.head(15).sort_values("mean_absolute_shap")
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(top["feature"], top["mean_absolute_shap"], color="#167D8D")
    axis.set_title("What drives the model globally", loc="left", fontweight="bold")
    axis.set_xlabel("Mean absolute SHAP contribution (points)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", alpha=0.18)
    importance_path = _save_figure(figure, output / "global_feature_importance.png")

    actual_column = "y_total_points" if "y_total_points" in backtest else "total_points"
    played = backtest.get("y_minutes", pd.Series(1, index=backtest.index)).gt(0)
    figure, axis = plt.subplots(figsize=(8, 7))
    axis.scatter(
        backtest.loc[~played, "predicted_points"],
        backtest.loc[~played, actual_column],
        s=18,
        alpha=0.25,
        color="#999999",
        label="Did not play",
    )
    axis.scatter(
        backtest.loc[played, "predicted_points"],
        backtest.loc[played, actual_column],
        s=25,
        alpha=0.55,
        color="#167D8D",
        label="Played",
    )
    lower = min(backtest["predicted_points"].min(), backtest[actual_column].min())
    upper = max(backtest["predicted_points"].max(), backtest[actual_column].max())
    axis.plot([lower, upper], [lower, upper], "--", color="#333333", linewidth=1)
    axis.set_title("Held-out gameweek: predicted vs actual", loc="left", fontweight="bold")
    axis.set_xlabel("Predicted points")
    axis.set_ylabel("Actual points")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    accuracy_path = _save_figure(figure, output / "predicted_vs_actual.png")
    return [importance_path, accuracy_path]


def generate_team_comparison_charts(
    workbook: str | Path,
    output_dir: str | Path,
) -> tuple[list[Path], pd.DataFrame]:
    """Compare projected value, cost, and player overlap across workbook teams."""
    sheets = pd.read_excel(workbook, sheet_name=list(TEAM_SHEETS))
    rows = []
    for sheet_name in TEAM_SHEETS:
        team = sheets[sheet_name]
        starters = team.loc[team["is_starting"].eq(1)]
        rows.append(
            {
                "model": MODEL_LABELS[sheet_name],
                "starting_xi": starters["expected_points_next_5_average"].sum(),
                "full_squad": team["expected_points_next_5_average"].sum(),
                "cost": team["price"].sum(),
            }
        )
    metrics = pd.DataFrame(rows)
    output = Path(output_dir)

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = ["#167D8D", "#E07A2D", "#5865A6", "#8B6F47"]
    xi_bars = axes[0].bar(metrics["model"], metrics["starting_xi"], color=colors)
    axes[0].bar_label(xi_bars, fmt="%.2f", padding=3)
    axes[0].set_ylim(metrics["starting_xi"].min() - 2, metrics["starting_xi"].max() + 1)
    axes[0].set_title("Starting XI projection", loc="left", fontweight="bold")
    axes[0].set_ylabel("Five-fixture mean expected points")
    squad_bars = axes[1].bar(metrics["model"], metrics["full_squad"], color=colors)
    axes[1].bar_label(squad_bars, fmt="%.2f", padding=3)
    axes[1].set_ylim(metrics["full_squad"].min() - 2, metrics["full_squad"].max() + 1)
    axes[1].set_title("Full squad projection", loc="left", fontweight="bold")
    for axis in axes:
        axis.tick_params(axis="x", rotation=20)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("How the four selected teams compare", fontweight="bold", y=1.02)
    figure.tight_layout()
    value_path = _save_figure(figure, output / "team_projected_value.png")

    player_sets = {
        name: set(sheets[name]["player"].dropna()) for name in TEAM_SHEETS
    }
    overlap = np.array(
        [
            [len(player_sets[left] & player_sets[right]) for right in TEAM_SHEETS]
            for left in TEAM_SHEETS
        ]
    )
    labels = [MODEL_LABELS[name] for name in TEAM_SHEETS]
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(overlap, cmap="YlGnBu", vmin=0, vmax=15)
    axis.set_xticks(range(4), labels, rotation=25, ha="right")
    axis.set_yticks(range(4), labels)
    for row in range(4):
        for column in range(4):
            axis.text(column, row, overlap[row, column], ha="center", va="center")
    axis.set_title("Shared players between squads", loc="left", fontweight="bold")
    figure.colorbar(image, ax=axis, label="Shared players")
    overlap_path = _save_figure(figure, output / "team_player_overlap.png")
    return [value_path, overlap_path], metrics


def write_model_report(
    backtest_metrics: dict[str, object],
    team_metrics: pd.DataFrame,
    output: str | Path,
) -> Path:
    """Write high-signal interpretations of the generated report charts."""
    optimized = team_metrics.loc[team_metrics["model"].eq("CP-SAT optimizer")].iloc[0]
    alternatives = team_metrics.loc[team_metrics["model"].ne("CP-SAT optimizer")]
    lines = [
        "# FPL model report",
        "",
        "## Held-out backtest",
        "",
        f"- Round: {backtest_metrics['season']} GW{backtest_metrics['round']}",
        f"- MAE: {float(backtest_metrics['mae']):.3f} points",
        f"- Baseline MAE: {float(backtest_metrics['baseline_mae']):.3f} points",
        f"- Played-player MAE: {float(backtest_metrics['played_mae']):.3f} points",
        f"- Rank correlation: {float(backtest_metrics['spearman']):.3f}",
        "",
        "## Team comparison",
        "",
        (
            f"The optimizer's starting XI projects at {optimized['starting_xi']:.2f}, "
            f"which is {optimized['starting_xi'] - alternatives['starting_xi'].max():.2f} "
            "points above the strongest alternative."
        ),
        "",
        "| Model | Starting XI | Full squad | Cost |",
        "|---|---:|---:|---:|",
    ]
    for row in team_metrics.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.starting_xi:.2f} | {row.full_squad:.2f} | £{row.cost:.1f}m |"
        )
    lines.extend(
        [
            "",
            "All tabs use the same pasted expected-points values, so this comparison evaluates team selection rather than four independently calibrated forecast models.",
        ]
    )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path