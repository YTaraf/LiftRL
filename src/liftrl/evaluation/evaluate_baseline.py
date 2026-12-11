"""Run historical recommendations without using future sessions."""

from collections import Counter
from pathlib import Path
import json

import pandas as pd

from liftrl.data.load_data import load_workout_data, prepare_workout_data
from liftrl.evaluation.chronological_split import chronological_split
from liftrl.features.exercise_history import build_exercise_sessions
from liftrl.models.baseline import ExerciseConfig, Recommendation, recommend_next_session


def load_configs(path: str | Path) -> dict[str, ExerciseConfig]:
    """Load a default baseline config and merge exercise-specific overrides.

    Args:
        path: JSON file containing ``default`` and optional ``exercises`` settings.

    Returns:
        Configurations keyed by exercise name, plus ``"*"`` for the default.

    Raises:
        KeyError: If the required default configuration is missing.
        TypeError: If the JSON fields do not match ``ExerciseConfig`` parameters.
        ValueError: If any configuration value fails ``ExerciseConfig`` validation.
    """
    payload = json.loads(Path(path).read_text())
    default_values = payload["default"]
    default = ExerciseConfig(**default_values)
    # Let each exercise override only the fields that differ from the default.
    return {"*": default, **{
        name: ExerciseConfig(**{**default_values, **values})
        for name, values in payload.get("exercises", {}).items()
    }}


def evaluate(frame: pd.DataFrame, configs: dict[str, ExerciseConfig]) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate recommendations on chronological test dates without future leakage.

    Args:
        frame: Prepared workout rows with a parsed ``Date`` column.
        configs: Exercise-specific configs and a required ``"*"`` fallback.

    Returns:
        A recommendation row per future exercise session and aggregate evaluation metadata.

    Raises:
        KeyError: If the default ``"*"`` config is missing.
        ValueError: If there are too few dated observations to split.
    """
    train, validation, test = chronological_split(frame)
    # History begins with pre-test data; add each test date only after its recommendations.
    prior = pd.concat([train, validation], ignore_index=True)
    rows: list[dict[str, object]] = []
    for date in sorted(test["Date"].dropna().unique()):
        day = test.loc[test["Date"] == date]
        future_sessions = day.dropna(subset=["Workout_ID", "Exercise"])[["Workout_ID", "Exercise"]].drop_duplicates()
        for workout_id, exercise_name in future_sessions.itertuples(index=False, name=None):
            exercise = str(exercise_name).strip()
            config = configs.get(exercise, configs["*"])
            sessions, warnings = build_exercise_sessions(
                prior,
                exercise,
                bodyweight_load=config.bodyweight_load,
                allow_zero_external_load=config.allow_zero_external_load,
            )
            recommendation = recommend_next_session(exercise, sessions, config)
            rows.append({"date": date, "workout_id": workout_id, **recommendation.to_dict(), "data_warnings": warnings})
        # Add this date only after recommendations for it, preventing same-date leakage.
        prior = pd.concat([prior, day], ignore_index=True)
    results = pd.DataFrame(rows)
    counts = Counter(results["action"]) if not results.empty else Counter()
    by_exercise = (
        results.groupby(["exercise", "action"]).size().unstack(fill_value=0).to_dict(orient="index")
        if not results.empty else {}
    )
    insufficient = int(results["reason"].astype(str).str.startswith("Need ").sum()) if not results.empty else 0
    review_count = int(results["action"].eq("review").sum()) if not results.empty else 0
    examples = results.head(5).drop(columns=["history_context", "data_warnings"], errors="ignore").to_dict(orient="records") if not results.empty else []
    partitions = {name: part for name, part in zip(("train", "validation", "test"), (train, validation, test))}
    partition_summary = {
        name: {"rows": len(part), "workout_sessions": int(part["Workout_ID"].nunique()),
               "dates": int(part["Date"].nunique()), "date_range": [str(part.Date.min()), str(part.Date.max())]}
        for name, part in partitions.items()
    }
    summary: dict[str, object] = {"partitions": partition_summary,
                                  "action_counts": dict(counts), "test_date_range": [str(test.Date.min()), str(test.Date.max())],
                                  "recommendations": len(results), "recommendations_by_exercise": by_exercise,
                                  "insufficient_history_cases": insufficient, "review_cases": review_count,
                                  "example_recommendations": examples}
    return results, summary


def main() -> None:
    """Run the chronological baseline evaluation from a selected workout file.

    Returns:
        None. Writes per-session recommendations and a JSON summary locally.

    Notes:
        The full private workbook is the default input. A smaller public-sample
        run must be selected explicitly with ``--data``; saved artifacts can
        contain private-history-derived recommendation details.

    Raises:
        FileNotFoundError: If the workbook or configuration file is missing.
        ValueError: If configured exercises are absent or input data cannot be split.
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/raw/Exercise_History.xlsx",
        help="Full local workout workbook (default); set explicitly for a smaller-scope demo.",
    )
    parser.add_argument("--config", default="experiments/configs/progression_baseline.json")
    parser.add_argument("--output", default="experiments/results/baseline_recommendations.csv")
    args = parser.parse_args()
    raw = load_workout_data(args.data)
    config_payload = json.loads(Path(args.config).read_text())
    exercise_scope = config_payload.get("exercise_scope")
    if exercise_scope is not None:
        # Keep off-routine historical exercises out of the configured evaluation.
        normalized_names = raw["Exercise"].astype("string").str.strip()
        available = set(normalized_names.dropna())
        missing_scope = set(exercise_scope) - available
        if missing_scope:
            raise ValueError(f"Configured exercises missing from workout history: {sorted(missing_scope)}")
        raw = raw.loc[normalized_names.isin(exercise_scope)].copy()
    frame, report = prepare_workout_data(raw)
    configs = load_configs(args.config)
    results, summary = evaluate(frame, configs)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Store per-session recommendations locally because they contain personal workout data.
    results.to_csv(output, index=False)
    summary["data_quality"] = report
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    scope_label = f" across {len(exercise_scope)} configured exercises" if exercise_scope is not None else ""
    print(f"Wrote {len(results)} recommendation rows{scope_label} to {output}; quality and evaluation summary: {summary_path}")


if __name__ == "__main__":
    main()
