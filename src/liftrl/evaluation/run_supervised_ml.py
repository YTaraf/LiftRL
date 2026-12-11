"""Train/evaluate supervised rep models and write local recommendation artifacts."""

import argparse
import json
from pathlib import Path

import pandas as pd
import joblib

from liftrl.data.load_data import load_workout_data, prepare_workout_data
from liftrl.evaluation.evaluate_baseline import load_configs
from liftrl.evaluation.supervised_ml import (
    build_examples,
    chronological_example_split,
    evaluate_models,
    recommend_loads,
)
from liftrl.features.exercise_history import build_exercise_sessions


def main() -> None:
    """Build temporal examples, compare predictors, and score exploratory candidates.

    Command-line inputs select the local workbook, exercise configuration, and
    output directory. Artifacts are written locally because they derive from
    private workout history.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/raw/Exercise_History.xlsx",
        help="Full local workout workbook (default); set explicitly for a smaller-scope demo.",
    )
    parser.add_argument("--config", default="experiments/configs/progression_baseline.json")
    parser.add_argument("--output-dir", default="experiments/results")
    args = parser.parse_args()
    raw = load_workout_data(args.data)
    payload = json.loads(Path(args.config).read_text())
    scope = payload.get("exercise_scope")
    if scope:
        raw = raw.loc[raw.Exercise.astype("string").str.strip().isin(scope)].copy()
    frame, _ = prepare_workout_data(raw)
    configs = load_configs(args.config)
    examples = build_examples(frame, configs)
    if examples.empty:
        raise ValueError("No set-level examples with sufficient prior history were constructed.")
    model, report = evaluate_models(examples)
    train, validation, _ = chronological_example_split(examples)
    development = pd.concat([train, validation], ignore_index=True)
    latest = {}
    for name in examples.exercise.unique():
        conf = configs.get(name, configs["*"])
        sessions, _ = build_exercise_sessions(
            frame,
            name,
            bodyweight_load=conf.bodyweight_load,
            allow_zero_external_load=conf.allow_zero_external_load,
        )
        latest[name] = sessions
    recs = recommend_loads(model, latest, configs, training_examples=development)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    examples.to_csv(out / "supervised_examples.csv", index=False)
    recs.to_csv(out / "ml_recommendations.csv", index=False)
    (out / "supervised_ml_report.json").write_text(json.dumps(report, indent=2, default=str))
    # Preserve the selected fitted pipeline locally for audit and reproducible reference.
    joblib.dump(model, out / "selected_supervised_model.joblib")
    print(
        f"Built {len(examples)} set examples; selected {report['selected_model']}; "
        f"report and recommendations saved under {out}."
    )


if __name__ == "__main__":
    main()
