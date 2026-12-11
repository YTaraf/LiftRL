"""Run reproducible simulation-only Q-learning experiments from workout history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from liftrl.data.load_data import load_workout_data, prepare_workout_data
from liftrl.evaluation.evaluate_baseline import load_configs
from liftrl.features.exercise_history import build_exercise_sessions
from liftrl.rl.environment import SimulatorConfig
from liftrl.rl.experiment import run_experiment


def main() -> None:
    """Train and compare simulated policies from the full local workout history.

    Command-line inputs select the workbook, config, output directory, and
    episode count. Saved policy and training artifacts remain local because
    they contain private-history-derived states and simulated results.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/raw/Exercise_History.xlsx",
        help="Full local workout workbook (default); set explicitly for a smaller-scope demo.",
    )
    parser.add_argument("--config", default="experiments/configs/progression_baseline.json")
    parser.add_argument("--output-dir", default="experiments/results/rl")
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()
    raw = load_workout_data(args.data)
    config_doc = json.loads(Path(args.config).read_text())
    scope = set(config_doc["exercise_scope"])
    raw = raw.loc[raw.Exercise.astype("string").str.strip().isin(scope)].copy()
    frame, _ = prepare_workout_data(raw)
    configs = load_configs(args.config)
    sessions = {}
    for exercise in scope:
        cfg = configs.get(exercise, configs["*"])
        sessions[exercise], _ = build_exercise_sessions(
            frame,
            exercise,
            bodyweight_load=cfg.bodyweight_load,
            allow_zero_external_load=cfg.allow_zero_external_load,
        )
    simulator = SimulatorConfig()
    agents, results, training = run_experiment(sessions, configs, args.episodes, range(5), simulator)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    policy_artifact = {
        "agents": agents,
        "simulator": simulator,
        "episodes": args.episodes,
        "seeds": list(range(5)),
        "simulated_only": True,
    }
    joblib.dump(policy_artifact, output / "q_learning_policy.joblib")
    results.to_csv(output / "policy_comparison_simulated.csv", index=False)
    training.to_csv(output / "training_rewards_simulated.csv", index=False)

    # Aggregate simulation metrics by policy for the saved comparison report.
    summary = (
        results.groupby("policy")
        .agg(
            mean_cumulative_reward=("cumulative_reward", "mean"),
            mean_rep_range_rate=("rep_range_rate", "mean"),
            mean_invalid_actions=("invalid_actions", "mean"),
            mean_load_changes=("load_changes", "mean"),
            episodes=("seed", "count"),
        )
        .reset_index()
    )
    summary.to_json(output/"summary_simulated.json",orient="records",indent=2)
    (output/"evaluation_metadata_simulated.json").write_text(json.dumps({
        "status": "simulated only",
        "matched_initial_states_and_transition_noise": True,
        "random_policy_action_stream_is_separate": True,
        "confound_discovered": "Earlier evaluation shared random-action and transition-noise streams, so policy action draws altered simulated disturbances.",
        "correction": "Initial-state, transition-noise, and policy-action random streams are separated; all policies use the same reset seeds and transition-noise stream.",
        "baseline_and_supervised_outputs_used_as_rewards": False,
        "seed_count": 5,
        "episodes_per_exercise": args.episodes,
    }, indent=2))
    print(f"Simulated {len(results)} policy episodes across {len(agents)} exercises; outputs: {output}")


if __name__ == "__main__":
    main()
