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
