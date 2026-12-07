from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from fpl_bot.backtest import backtest_latest_round, backtest_latest_round_components
from fpl_bot.components import (
    load_component_models,
    predict_components_next_five,
    save_component_models,
    train_component_models,
)
from fpl_bot.model import (
    load_model,
    predict_next_five,
    save_model,
    train_expected_points_model,
)
from fpl_bot.optimizer import optimize_team
from fpl_bot.refresh import refresh_files
from fpl_bot.reporting import (
    generate_component_player_chart,
    generate_global_explainability_charts,
    generate_player_explanation_chart,
    generate_team_comparison_charts,
    write_model_report,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fpl-bot")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser(
        "train", help="Train and evaluate an expected-points model"
    )
    train.add_argument("--input", default="data/training_data.csv")
    train.add_argument("--output", default="artifacts/expected_points.joblib")

    backtest = commands.add_parser(
        "backtest", help="Replay the latest labeled round and explain its forecasts"
    )
    backtest.add_argument("--input", default="data/training_data.csv")
    backtest.add_argument("--output", default="artifacts/latest_round_backtest.csv")
    backtest.add_argument(
        "--explanations", default="artifacts/latest_round_explanations.csv"
    )
    backtest.add_argument(
        "--importance", default="artifacts/latest_round_feature_importance.csv"
    )
    backtest.add_argument("--metrics", default="artifacts/latest_round_metrics.json")
    backtest.add_argument("--top-features", type=int, default=10)

    backtest_components = commands.add_parser(
        "backtest-components",
        help="Replay the latest labeled round with component models",
    )
    backtest_components.add_argument("--input", default="data/training_data.csv")
    backtest_components.add_argument(
        "--output", default="artifacts/latest_round_component_backtest.csv"
    )
    backtest_components.add_argument(
        "--metrics", default="artifacts/latest_round_component_metrics.json"
    )
    backtest_components.add_argument("--player", default="Erling Haaland")
    backtest_components.add_argument(
        "--player-chart",
        default="artifacts/charts/erling_haaland_component_forecast.png",
    )

    predict = commands.add_parser(
        "predict", help="Predict the supplied next five fixtures"
    )
    predict.add_argument("--features", default="data/last_5.csv")
    predict.add_argument("--fixtures", default="data/next_5.csv")
    predict.add_argument("--model", default="artifacts/expected_points.joblib")
    predict.add_argument("--output", default="artifacts/predictions.csv")
    predict.add_argument(
        "--summary-output", default="artifacts/next_5_average_predictions.csv"
    )

    refresh = commands.add_parser(
        "refresh",
        help="Fetch live FPL + FotMob data and rebuild last_5.csv and next_5.csv",
    )
    refresh.add_argument("--features", default="data/last_5.csv")
    refresh.add_argument("--fixtures", default="data/next_5.csv")
    refresh.add_argument("--training", default="data/training_data.csv")
    refresh.add_argument("--cache-dir", default="data/.cache/fotmob")

    train_components = commands.add_parser(
        "train-components",
        help="Train component models and compare them with the direct model",
    )
    train_components.add_argument("--input", default="data/training_data.csv")
    train_components.add_argument(
        "--output", default="artifacts/component_expected_points.joblib"
    )

    predict_components = commands.add_parser(
        "predict-components", help="Predict decomposed points for the next five fixtures"
    )
    predict_components.add_argument("--features", default="data/last_5.csv")
    predict_components.add_argument("--fixtures", default="data/next_5.csv")
    predict_components.add_argument(
        "--model", default="artifacts/component_expected_points.joblib"
    )
    predict_components.add_argument(
        "--output", default="artifacts/component_predictions.csv"
    )

    optimize = commands.add_parser(
        "optimize", help="Select an optimal FPL squad, starting XI, and captains"
    )
    optimize.add_argument("--predictions", default="artifacts/predictions.csv")
    optimize.add_argument("--output", default="artifacts/optimized_team.csv")
    optimize.add_argument("--budget", type=float, default=100.0)
    optimize.add_argument("--time-limit", type=float, default=30.0)

    explain_player = commands.add_parser(
        "explain-player", help="Chart the main feature effects for one backtest player"
    )
    explain_player.add_argument(
        "--explanations", default="artifacts/latest_round_explanations.csv"
    )
    explain_player.add_argument("--player", default="Erling Haaland")
    explain_player.add_argument(
        "--output", default="artifacts/charts/erling_haaland_explanation.png"
    )

    report = commands.add_parser(
        "report", help="Generate model explainability and team-comparison charts"
    )
    report.add_argument("--backtest", default="artifacts/latest_round_backtest.csv")
    report.add_argument(
        "--importance", default="artifacts/latest_round_feature_importance.csv"
    )
    report.add_argument("--metrics", default="artifacts/latest_round_metrics.json")
    report.add_argument("--teams", default="data/optimized_team.xlsx")
    report.add_argument("--output-dir", default="artifacts/charts")
    report.add_argument("--summary", default="artifacts/model_report.md")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "refresh":
        result = refresh_files(
            features_path=args.features,
            fixtures_path=args.fixtures,
            training_path=args.training,
            cache_dir=args.cache_dir,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "backtest-components":
        predictions, metrics = backtest_latest_round_components(
            pd.read_csv(args.input)
        )
        output = Path(args.output)
        metrics_output = Path(args.metrics)
        output.parent.mkdir(parents=True, exist_ok=True)
        metrics_output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(output, index=False, encoding="utf-8-sig")
        metrics_output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        chart = generate_component_player_chart(
            predictions, args.player, args.player_chart
        )
        print(
            json.dumps(
                {
                    "predictions": str(output),
                    "metrics": str(metrics_output),
                    "player_chart": str(chart),
                    **metrics,
                },
                indent=2,
            )
        )
        return

    if args.command == "explain-player":
        output = generate_player_explanation_chart(
            pd.read_csv(args.explanations), args.player, args.output
        )
        print(json.dumps({"player": args.player, "chart": str(output)}, indent=2))
        return

    if args.command == "report":
        charts = generate_global_explainability_charts(
            pd.read_csv(args.backtest),
            pd.read_csv(args.importance),
            args.output_dir,
        )
        team_charts, team_metrics = generate_team_comparison_charts(
            args.teams, args.output_dir
        )
        summary = write_model_report(
            json.loads(Path(args.metrics).read_text(encoding="utf-8")),
            team_metrics,
            args.summary,
        )
        print(
            json.dumps(
                {
                    "charts": [str(path) for path in charts + team_charts],
                    "summary": str(summary),
                },
                indent=2,
            )
        )
        return

    if args.command == "train":
        bundle = train_expected_points_model(pd.read_csv(args.input))
        save_model(bundle, args.output)
        print(json.dumps({"model": args.output, **bundle["metrics"]}, indent=2))
        return

    if args.command == "train-components":
        bundle = train_component_models(pd.read_csv(args.input))
        save_component_models(bundle, args.output)
        print(
            json.dumps(
                {"model": args.output, "comparison": bundle["comparison"]}, indent=2
            )
        )
        return

    if args.command == "backtest":
        predictions, explanations, importance, metrics = backtest_latest_round(
            pd.read_csv(args.input), top_features=args.top_features
        )
        outputs = {
            "predictions": Path(args.output),
            "explanations": Path(args.explanations),
            "importance": Path(args.importance),
            "metrics": Path(args.metrics),
        }
        for output in outputs.values():
            output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(outputs["predictions"], index=False, encoding="utf-8-sig")
        explanations.to_csv(
            outputs["explanations"], index=False, encoding="utf-8-sig"
        )
        importance.to_csv(outputs["importance"], index=False, encoding="utf-8-sig")
        outputs["metrics"].write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        print(
            json.dumps(
                {name: str(path) for name, path in outputs.items()} | metrics,
                indent=2,
            )
        )
        return

    if args.command == "optimize":
        team, summary = optimize_team(
            pd.read_csv(args.predictions),
            budget=args.budget,
            time_limit_seconds=args.time_limit,
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        team.to_csv(output, index=False, encoding="utf-8-sig")
        print(json.dumps({"team": str(output), **summary}, indent=2))
        return

    if args.command == "predict":
        bundle = load_model(args.model)
        predictions = predict_next_five(
            bundle,
            pd.read_csv(args.features),
            pd.read_csv(args.fixtures),
        )
    else:
        bundle = load_component_models(args.model)
        predictions = predict_components_next_five(
            bundle,
            pd.read_csv(args.features),
            pd.read_csv(args.fixtures),
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, index=False, encoding="utf-8-sig")
    result = {"predictions": str(output), "rows": len(predictions)}
    if args.command == "predict":
        summary = (
            predictions.groupby("player", as_index=False)
            .agg(
                team=("team", "first"),
                position=("position", "first"),
                price=("price", "first"),
                availability=("availability", "first"),
                expected_points_next_match=(
                    "expected_points_next_match",
                    "first",
                ),
                expected_points_next_5_average=("expected_points", "mean"),
                expected_points_next_5_total=("expected_points", "sum"),
            )
            .sort_values("player")
        )
        summary_output = Path(args.summary_output)
        summary_output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_output, index=False, encoding="utf-8-sig")
        result["summary"] = str(summary_output)
    print(json.dumps(result, indent=2))
