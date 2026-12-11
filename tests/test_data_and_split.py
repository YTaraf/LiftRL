"""Checks for workout cleaning, ordered sessions, and chronological partitions."""

import pandas as pd
import pytest

from liftrl.data.load_data import prepare_workout_data
from liftrl.evaluation.chronological_split import chronological_split
from liftrl.features.exercise_history import build_exercise_sessions


def sample():
    """Create one workout with a warm-up followed by three working sets.

    Returns:
        A raw-format DataFrame suitable for loader and session tests.
    """
    return pd.DataFrame({"Workout_ID":[1,1,1,1], "Date":["2026-01-01"]*4,
                         "Exercise":["Lift"]*4, "Set_Number":[1,2,3,4],
                         "Is_Warmup":["yes","no","no","no"], "Weight":[50,100,100,100],
                         "Reps":[15,10,9,8]})


def test_prepare_reports_quality_without_dropping_rows():
    """Check that normalization reports quality without discarding rows.

    Returns:
        None; asserts the row count and parsed warm-up values.
    """
    frame, report = prepare_workout_data(sample())
    assert len(frame) == 4
    assert report["rows"] == 4
    assert frame["Is_Warmup"].sum() == 1


def test_weight_quality_separates_zero_and_negative_values():
    """Report zero, negative, and positive recorded weights separately.

    Returns:
        None; asserts each weight category has its own count.
    """
    frame = sample()
    frame.loc[1, "Weight"] = 0
    frame.loc[2, "Weight"] = -5

    _, report = prepare_workout_data(frame)

    assert report["zero_weights"] == 1
    assert report["negative_weights"] == 1
    assert report["positive_weights"] == 2


def test_warmups_removed_and_order_retained():
    """Check that session construction excludes warm-ups and orders sets.

    Returns:
        None; asserts only ordered working-set numbers and reps remain.
    """
    frame, _ = prepare_workout_data(sample())
    sessions, warnings = build_exercise_sessions(frame, "Lift")
    assert not warnings
    assert sessions[0]["Set_Number"].tolist() == [2,3,4]
    assert sessions[0]["Reps"].tolist() == [10,9,8]


def test_bodyweight_exercise_load_conventions_are_configurable():
    """Keep Pull-Ups as total resistance and Hanging Leg Raises external-only.

    Returns:
        None; asserts the two exercise-specific load representations.
    """
    frame = pd.DataFrame({
        "Workout_ID": [1, 1, 2, 2],
        "Date": pd.to_datetime(["2026-01-01"] * 2 + ["2026-01-08"] * 2),
        "Exercise": ["Pull-Ups"] * 2 + ["Hanging Leg Raises"] * 2,
        "Set_Number": [1, 2, 1, 2],
        "Is_Warmup": [False] * 4,
        "Weight": [0.0, 2.5, 0.0, 2.5],
        "Reps": [8, 7, 10, 9],
    })

    pullups, pullup_warnings = build_exercise_sessions(
        frame, "Pull-Ups", bodyweight_load=170.0
    )
    leg_raises, leg_raise_warnings = build_exercise_sessions(
        frame, "Hanging Leg Raises", allow_zero_external_load=True
    )

    assert not pullup_warnings and not leg_raise_warnings
    assert pullups[0]["Weight"].tolist() == [170.0, 172.5]
    assert pullups[0]["External_Load"].tolist() == [0.0, 2.5]
    assert leg_raises[0]["Weight"].tolist() == [0.0, 2.5]
    assert "External_Load" not in leg_raises[0]


def test_noncontiguous_numbering_flagged():
    """Check that a gap in working-set numbers excludes the session.

    Returns:
        None; asserts no valid session is returned and a warning is present.
    """
    frame, _ = prepare_workout_data(sample())
    frame.loc[3, "Set_Number"] = 5
    sessions, warnings = build_exercise_sessions(frame, "Lift")
    assert not sessions
    assert warnings


def test_missing_working_set_data_is_reported():
    """Check that missing reps invalidate the session and produce a warning.

    Returns:
        None; asserts the session is excluded and the warning identifies missing data.
    """
    frame, _ = prepare_workout_data(sample())
    frame.loc[2, "Reps"] = float("nan")
    sessions, warnings = build_exercise_sessions(frame, "Lift")
    assert not sessions
    assert any("missing required values" in warning for warning in warnings)


def test_chronological_split_keeps_same_date_and_workout_together():
    """Check that each date stays entirely inside one chronological partition.

    Returns:
        None; asserts the expected partition sizes and disjoint dates.
    """
    dates = pd.to_datetime(["2026-01-01"]*2 + ["2026-01-02"]*2 + ["2026-01-03"]*2 + ["2026-01-04"]*2)
    frame = pd.DataFrame({"Date":dates,"Workout_ID":[1,1,2,2,3,3,4,4],"Set_Number":[1,2]*4})
    parts = chronological_split(frame, .5, .25)
    assert [len(part) for part in parts] == [4,2,2]
    assert len(set().union(*(set(part.Date) for part in parts))) == 4
    assert not (set(parts[0].Date) & set(parts[1].Date))


def test_split_requires_valid_dates():
    """Check that too few distinct workout dates cannot be split.

    Returns:
        None; asserts ``chronological_split`` raises ``ValueError``.
    """
    with pytest.raises(ValueError):
        chronological_split(pd.DataFrame({"Date":pd.to_datetime(["2026-01-01"]*3)}))
