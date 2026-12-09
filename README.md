# LiftRL

LiftRL is an educational project for developing conservative, explainable strength-training recommendations. The current scope is the rule-based baseline for the user's current workout routine. It is not a medical application or a replacement for professional training guidance.

## Current status

- The private audit and working dataset cover the 34 exercises in the current routine; other historical exercises remain only in the untouched source workbook.
- Rep targets and loading conventions are recorded in the private reviewed settings. All 34 routine exercises now have a reviewed load increment, including 2.5 lb added-load steps for Pull-Ups and Hanging Leg Raises. Those movements use 170 lb bodyweight plus any recorded external load.
- Some plate-loaded machines have unknown starting resistance. Recorded per-side plate loads are retained without inventing a total machine load.
- The active configuration is specific to the current routine. Held-out results are available for review; data and configuration review cases remain, so the evaluation is not evidence of real-world effectiveness.
- Raw workout data, filtered personal records, and generated results are excluded from Git.

## Setup

```bash
python3 -m pip install -e '.[notebooks,test]'
python3 -m pytest
```

## Private routine audit

Keep the original workbook unchanged at `data/raw/Exercise_History.xlsx`. Regenerate the local routine-only inventory and configuration proposal with:

```bash
PYTHONPATH=src python3 -m liftrl.evaluation.exercise_config_audit
```

The audit command requires your local workbook and `user_reviewed_settings.json`; neither is committed. Outputs stay under the ignored `data/processed/exercise_config_audit/` directory. Run the routine-scoped held-out evaluation with `PYTHONPATH=src python3 -m liftrl.evaluation.evaluate_baseline`; its personal outputs go to ignored `experiments/results/`. Use [00 data exploration](notebooks/00_full_data_exploration.ipynb) for the full historical exercise list and [01 current routine review](notebooks/01_routine_data_exploration.ipynb) for your selected routine. See [methodology](docs/methodology.md) and the [baseline validation report](docs/baseline_validation.md) for progression rules and evaluation limits.
