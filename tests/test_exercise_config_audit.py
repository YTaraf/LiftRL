"""Checks for evidence-separated exercise configuration audits."""

import pandas as pd

from liftrl.evaluation.exercise_config_audit import build_exercise_audit


def test_audit_separates_observations_from_unconfirmed_settings():
    """Check that observed session data stays separate from proposed settings.

    Returns:
        None; asserts history counts, set mode, defaults, and unknown units.
    """
    frame = pd.DataFrame({
        "Workout_ID":[1,1,1,2,2,2], "Date":["2026-01-01"]*3+["2026-01-08"]*3,
        "Exercise":["Cable Row"]*6, "Set_Number":[1,2,3]*2,
        "Is_Warmup":[False]*6, "Weight":[50]*6, "Reps":[10,9,8,10,10,9],
    })
    inventory, possible_names, result = build_exercise_audit(frame)
    proposal = result["proposed_exercises"]["Cable Row"]
    assert inventory.iloc[0]["workout_sessions"] == 2
    assert proposal["expected_working_sets"] == 3
    assert proposal["target_min_reps"] == 6
    assert proposal["target_max_reps"] == 10
    assert proposal["weight_unit"] is None
    assert possible_names.empty


def test_name_similarity_is_flagged_but_not_merged():
    """Check that similar labels are reported while remaining distinct exercises.

    Returns:
        None; asserts both names remain and the pair is marked unmerged.
    """
    rows = []
    for exercise in ["Cable Row", "Cable Rows"]:
        for workout in [1, 2]:
            for number in range(1, 4):
                rows.append({"Workout_ID":workout, "Date":f"2026-01-0{workout}", "Exercise":exercise,
                             "Set_Number":number, "Is_Warmup":False, "Weight":50, "Reps":10})
    inventory, pairs, _ = build_exercise_audit(pd.DataFrame(rows))
    assert len(inventory) == 2
    assert len(pairs) == 1
    assert pairs.iloc[0]["action"] == "manual review; not merged"


def test_confirmed_bodyweight_zero_load_counts_as_valid_session():
    """Check that zero added weight is valid for a confirmed bodyweight exercise.

    Returns:
        None; asserts both sessions remain available for statistics.
    """
    rows = []
    for workout in [1, 2]:
        for number in range(1, 4):
            rows.append({"Workout_ID":workout, "Date":f"2026-01-0{workout}", "Exercise":"Pull-Ups",
                         "Set_Number":number, "Is_Warmup":False, "Weight":0, "Reps":8})
    inventory, _, _ = build_exercise_audit(pd.DataFrame(rows), bodyweight_exercises={"Pull-Ups"})
    assert inventory.iloc[0]["workout_sessions"] == 2
    assert inventory.iloc[0]["valid_sessions_for_statistics"] == 2
