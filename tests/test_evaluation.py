"""Checks that chronological evaluation avoids future-data leakage."""

import pandas as pd

from liftrl.evaluation.evaluate_baseline import evaluate
from liftrl.models.baseline import ExerciseConfig


def history_frame():
    """Create twenty weekly fixed-load sessions for evaluation checks.

    Returns:
        A set-level DataFrame with a stable 10/10/9 repetition sequence.
    """
    rows = []
    for index, date in enumerate(pd.date_range("2026-01-01", periods=20, freq="7D")):
        for set_number, reps in enumerate([10, 10, 9], start=1):
            rows.append({"Workout_ID":index, "Date":date, "Exercise":"Bench", "Set_Number":set_number,
                         "Is_Warmup":False, "Weight":100, "Reps":reps})
    return pd.DataFrame(rows)


def test_future_workouts_do_not_change_earlier_test_recommendation():
    """Check that future repetition changes do not leak into the first test result.

    Returns:
        None; asserts the earlier action, load, and history context stay unchanged.
    """
    frame = history_frame()
    config = ExerciseConfig(9, 10, 3, 2.5, min_history_sessions=2)
    configs = {"*":config}
    baseline, _ = evaluate(frame, configs)
    cutoff = pd.Timestamp(baseline["date"].min())
    changed = frame.copy()
    changed.loc[changed["Date"] > cutoff, "Reps"] = 1
    altered, _ = evaluate(changed, configs)
    first_baseline = baseline.loc[baseline["date"] == cutoff].iloc[0]
    first_altered = altered.loc[altered["date"] == cutoff].iloc[0]
    assert first_baseline["action"] == first_altered["action"]
    assert first_baseline["previous_weight"] == first_altered["previous_weight"]
    assert first_baseline["history_context"] == first_altered["history_context"]


def test_generates_one_recommendation_for_each_future_session():
    """Check that two workouts on one test date get separate recommendations.

    Returns:
        None; asserts both workout IDs appear once in the results.
    """
    frame = history_frame()
    test_date = frame["Date"].drop_duplicates().sort_values().iloc[-3]
    extra = frame.loc[frame["Date"] == test_date].copy()
    extra["Workout_ID"] = 1000
    frame = pd.concat([frame, extra], ignore_index=True)
    config = ExerciseConfig(9, 10, 3, 2.5, min_history_sessions=2)
    results, _ = evaluate(frame, {"*":config})
    same_date = results.loc[(results["date"] == test_date) & (results["exercise"] == "Bench")]
    assert same_date["workout_id"].nunique() == 2
    assert len(same_date) == 2
