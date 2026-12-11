# LiftRL

LiftRL is a completed Part 1 educational research prototype for personalized workout progression. It investigates how set-level workout history can support an explainable progression baseline, whether supervised models predict recorded repetitions better than a simple persistence rule, and what tabular Q-learning does inside an explicitly assumed simulator.

The project is a research portfolio, not a validated training recommendation system. Its data records workouts performed, not direct muscle-growth outcomes or the results of untried loads.

The detailed academic manuscript is maintained in the local `docs/paper/` folder, which is intentionally excluded from Git. This repository summarizes its full-history findings below and in the notebooks without publishing the private workbook or individual set records.

## Dataset and preparation

The public dataset, [`data/public/workout_sample.csv`](data/public/workout_sample.csv), contains 1,221 set-level rows from 61 selected workouts, with 36 exercise names represented. It is a limited sample of personal workout records, not a synthetic dataset or a representation of the full 6,092-row, 305-workout source history. Public workout IDs are remapped; dates are shifted consistently to preserve ordering and intervals. The sample retains the fields needed for analysis, including exercise, load, repetitions, warm-up status, and muscle labels. See [the sample notes](data/public/README.md) and the [per-workout summary](data/public/selected_public_workouts.csv).

The original workbook is not included. Keep it locally at `data/raw/Exercise_History.xlsx`; Git ignores that path. All six research notebooks require this workbook and stop with a clear error if it is missing; they never silently substitute the public sample. Saved aggregate notebook outputs were generated from the complete local history, with dates shifted in memory. A public clone can use the limited sample for an explicitly selected smaller-scope demo, but it cannot reproduce the full-history findings without the private workbook.

The data pipeline validates the set-level schema, parses dates and numeric fields, checks duplicates and missing values, identifies inconsistent workout/set numbering, and excludes warm-ups from progression histories. It keeps exercise sessions and dates together for chronological evaluation. Per-exercise configuration records repetition targets, expected working sets, load increments, loading conventions, and history requirements. Targets are capped at 10 reps. Pull-Ups use the configured 170 lb bodyweight component plus recorded external load; Hanging Leg Raises use recorded external load only, with no bodyweight offset.

## Methods and findings

### Rule-based progression baseline

The baseline evaluates ordered working-set repetitions, recent history for the same exercise, and exercise-specific configuration. It returns increase, maintain, decrease, or review with a reason. Changes are bounded by configured increments; insufficient, inconsistent, or variable-weight histories receive review. The baseline is the transparent behavioral reference, not a proven hypertrophy prescription.

### Supervised prediction

Ridge Regression and Random Forest predict repetitions at a load that was actually used. Validation MAE selects the model; a chronological held-out test is compared with persistence, which predicts from the previous session's corresponding-set reps. On the corrected full-history evaluation, persistence had **0.165 test MAE** (0.438 RMSE), compared with **0.459 MAE** for Ridge and **0.383 MAE** (0.534 RMSE) for full-feature Random Forest. Feature ablation did not change the conclusion: persistence outperformed the learned models. The supervised models are retained as weak comparators, and candidate-load scores are not validated recommendations.

### Q-learning experiment

The RL prototype uses exercise-specific tabular Q-learning with decrease, maintain, and increase actions in a custom simulator initialized from historical sessions. Future transitions and rewards are simulated; assumed load response, drift, noise, and a short-horizon repetition-range reward drive the results. In the corrected matched-randomness full-history simulation, mean reward was **22.54 maintain-only**, **22.39 rule baseline**, **19.86 Q-learning**, and **16.36 random**. Q-learning did not outperform maintain-only or the rule baseline. The state table had sparse coverage and convergence was not demonstrated. These scores are simulated, not workout outcomes.

## Limitations

- The public sample contains only 61 of 305 source workouts; per-exercise history and public-sample metrics are smaller and may differ from full-data findings.
- Historical records show actions actually taken. They do not validate responses to untried loads or establish that a recommendation was followed.
- RPE/RIR, pain, recovery, adherence, and direct hypertrophy outcomes are not available.
- The supervised target is recorded reps at a known load; it is not a muscle-growth target.
- RL findings depend on simulator and reward assumptions and are not validated for real-world recommendations.

## Setup and reproduction

Use Python 3.10 or newer. From the repository root:

```bash
python3 -m pip install -e '.[notebooks,test]'
PYTHONPATH=src python3 -m pytest
```

Run the full-history pipelines with the workbook at `data/raw/Exercise_History.xlsx`:

```bash
PYTHONPATH=src python3 -m liftrl.evaluation.evaluate_baseline
PYTHONPATH=src python3 -m liftrl.evaluation.run_supervised_ml
PYTHONPATH=src python3 -m liftrl.rl.run_experiment
```

To run a smaller-scope demonstration explicitly, pass `--data data/public/workout_sample.csv`. Those outputs are not the full-history paper results.

Run all six Jupyter notebooks from a clean kernel, in numerical order:

1. [00 — Full data exploration](notebooks/00_full_data_exploration.ipynb)
2. [01 — Current-routine exploration](notebooks/01_routine_data_exploration.ipynb)
3. [02 — Baseline evaluation](notebooks/02_baseline_evaluation.ipynb)
4. [03 — Supervised ML evaluation and recommendation audit](notebooks/03_ml_evaluation_and_recommendation_audit.ipynb)
5. [04 — RL training and simulation evaluation](notebooks/04_rl_training_and_evaluation.ipynb)
6. [05 — Part 1 model findings](notebooks/05_model_findings.ipynb)

The saved outputs in all six notebooks are full-history results. To rerun them, place the private workbook at `data/raw/Exercise_History.xlsx`; without it, each notebook stops instead of falling back to `data/public/workout_sample.csv`.

## Acknowledgments

This project was developed with assistance from OpenAI Codex and ChatGPT as AI tools under human supervision. The author reviewed and is responsible for the project's data handling, analyses, interpretations, and final content.

## License

Original LiftRL project code and documentation are licensed under the [MIT License](LICENSE), copyright 2026 Yahia Taraf. Third-party dependencies and other materials with separate licensing requirements retain their own terms; the MIT License does not automatically apply to them or to the workout dataset.
