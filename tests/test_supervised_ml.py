import numpy as np
import pandas as pd

from liftrl.evaluation.supervised_ml import build_examples, make_models, FEATURES, recommend_loads
from liftrl.models.baseline import ExerciseConfig


def _history():
    """Create twelve weekly two-set sessions plus warm-ups for feature tests."""
    rows = []
    for workout in range(12):
        date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=workout * 7)
        for set_number, reps in enumerate([10-workout//6, 9-workout//6], start=1):
            rows.append({"Workout_ID": workout, "Date": date, "Exercise": "Test Lift", "Muscle_Group": "Chest",
                         "Set_Number": set_number, "Weight": 50, "Reps": reps, "Is_Warmup": False})
        rows.append({"Workout_ID": workout, "Date": date, "Exercise": "Test Lift", "Muscle_Group": "Chest",
                     "Set_Number": 3, "Weight": 20, "Reps": 20, "Is_Warmup": True})
    return pd.DataFrame(rows)


def test_examples_use_prior_history_and_exclude_warmups():
    """Check that features use earlier sessions and omit warm-up targets."""
    config = ExerciseConfig(target_min_reps=6, target_max_reps=10, expected_working_sets=2,
                            weight_increment=2.5, min_history_sessions=3)
    examples = build_examples(_history(), {"Test Lift": config})
    assert examples.workout_id.min() == 3
    assert examples.groupby("workout_id").size().eq(2).all()
    assert examples.history_sessions.tolist()[:2] == [3, 3]
    assert examples.target_reps.max() < 20
    assert (examples.Date > pd.Timestamp("2024-01-01")).all()


def test_supervised_examples_use_each_bodyweight_exercise_load_convention():
    """Build Pull-Up features at total resistance and HLR features externally only.

    Returns:
        None; checks zero and positive external loads stay in their configured basis.
    """
    rows = []
    for workout in range(5):
        date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=workout * 7)
        for exercise, weight in (("Pull-Ups", 2.5), ("Hanging Leg Raises", 0.0)):
            for set_number, reps in enumerate((9, 8), start=1):
                rows.append({
                    "Workout_ID": workout,
                    "Date": date,
                    "Exercise": exercise,
                    "Muscle_Group": "Bodyweight",
                    "Set_Number": set_number,
                    "Weight": weight,
                    "Reps": reps,
                    "Is_Warmup": False,
                })
    configs = {
        "Pull-Ups": ExerciseConfig(6, 10, 2, 2.5, min_history_sessions=2,
                                   bodyweight_load=170, min_weight=170),
        "Hanging Leg Raises": ExerciseConfig(7, 10, 2, 2.5, min_history_sessions=2,
                                             allow_zero_external_load=True),
    }

    examples = build_examples(pd.DataFrame(rows), configs, minimum_history=2)

    pullup_loads = examples.loc[examples.exercise == "Pull-Ups", "candidate_load"]
    leg_raise_loads = examples.loc[examples.exercise == "Hanging Leg Raises", "candidate_load"]
    assert not pullup_loads.empty and pullup_loads.eq(172.5).all()
    assert not leg_raise_loads.empty and leg_raise_loads.eq(0).all()


def test_models_are_reproducibly_constructed():
    """Check the supervised model factory exposes both expected pipelines."""
    assert set(make_models(7)) == {"ridge", "random_forest"}
    assert FEATURES


def test_candidate_outside_exercise_training_load_support_returns_review():
    """Require review when every candidate is outside observed exercise loads."""
    rng = np.random.default_rng(3)
    train = pd.DataFrame({name: 0.0 for name in FEATURES}, index=range(30))
    train["exercise"] = "Test Lift"
    train["muscle_group"] = "Chest"
    train["candidate_load"] = np.linspace(45, 55, 30)
    train["target_reps"] = 8.0
    model = make_models()["random_forest"]
    model.fit(train[FEATURES], train.target_reps)
    session = pd.DataFrame({"Workout_ID": [99, 99], "Date": [pd.Timestamp("2025-01-01")]*2,
                            "Exercise": ["Test Lift"]*2, "Set_Number": [1, 2],
                            "Weight": [100.0, 100.0], "Reps": [8, 8], "Is_Warmup": [False, False]})
    session.attrs.update(workout_id=99, date=pd.Timestamp("2025-01-01"))
    config = ExerciseConfig(target_min_reps=6, target_max_reps=10, expected_working_sets=2,
                            weight_increment=5, min_history_sessions=1)
    result = recommend_loads(model, {"Test Lift": [session]}, {"Test Lift": config},
                             training_examples=train, minimum_training_examples=20)
    assert result.iloc[0].action == "review"
    assert "support" in result.iloc[0].reason


def test_recommendation_reviews_exercise_with_too_few_training_examples():
    """Require review when the exercise has fewer training examples than required."""
    train = pd.DataFrame({name: 0.0 for name in FEATURES}, index=range(3))
    train["exercise"] = "Test Lift"
    train["muscle_group"] = "Chest"
    train["target_reps"] = 8.0
    model = make_models()["random_forest"]
    model.fit(train[FEATURES], train.target_reps)
    config = ExerciseConfig(target_min_reps=6, target_max_reps=10, expected_working_sets=2,
                            weight_increment=5, min_history_sessions=1)
    result = recommend_loads(model, {"Test Lift": [_history().iloc[:2].assign(Weight=50)]},
                             {"Test Lift": config}, training_examples=train, minimum_training_examples=20)
    assert result.iloc[0].action == "review"
    assert "insufficient" in result.iloc[0].reason


def _recommendation_fixture():
    """Build a fitted forest, small training range, recent session, and config."""
    rng = np.random.default_rng(17)
    training = pd.DataFrame({feature: rng.normal(size=80) for feature in FEATURES})
    training["exercise"] = "Test Lift"
    training["muscle_group"] = "Chest"
    training["candidate_load"] = rng.uniform(45, 55, size=len(training))
    training["target_reps"] = rng.integers(7, 11, size=len(training)).astype(float)
    forest = make_models()["random_forest"]
    forest.fit(training[FEATURES], training.target_reps)
    session = pd.DataFrame({"Workout_ID": [99, 99], "Date": [pd.Timestamp("2025-01-01")]*2,
                            "Exercise": ["Test Lift"]*2, "Set_Number": [1, 2],
                            "Weight": [50.0, 50.0], "Reps": [10, 9], "Is_Warmup": [False, False]})
    session.attrs.update(workout_id=99, date=pd.Timestamp("2025-01-01"))
    config = ExerciseConfig(target_min_reps=6, target_max_reps=10, expected_working_sets=2,
                            weight_increment=5, min_history_sessions=1, max_weight_change_fraction=0.05)
    return forest, training, session, config


def test_high_prediction_uncertainty_returns_review():
    """Require review when forest tree disagreement exceeds the configured cap."""
    model, training, session, config = _recommendation_fixture()
    result = recommend_loads(model, {"Test Lift": [session]}, {"Test Lift": config},
                             training_examples=training, minimum_training_examples=20, max_tree_std=0)
    assert result.iloc[0].action == "review"
    assert "disagreement" in result.iloc[0].reason


def test_recommendation_respects_load_change_limit_and_ten_rep_cap():
    """Check returned candidate changes and set predictions stay within limits."""
    model, training, session, config = _recommendation_fixture()
    result = recommend_loads(model, {"Test Lift": [session]}, {"Test Lift": config},
                             training_examples=training, minimum_training_examples=20)
    if result.iloc[0].action != "review":
        assert abs(result.iloc[0].recommended_load - result.iloc[0].current_load) <= (
            abs(result.iloc[0].current_load) * config.max_weight_change_fraction
        )
        assert max(result.iloc[0].predicted_set_reps) <= 10
