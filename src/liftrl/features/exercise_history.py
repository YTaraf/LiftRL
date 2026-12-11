"""Exercise-specific chronological session construction."""

import pandas as pd


def build_exercise_sessions(
    frame: pd.DataFrame,
    exercise: str,
    bodyweight_load: float = 0.0,
    allow_zero_external_load: bool = False,
) -> tuple[list[pd.DataFrame], list[str]]:
    """Build validated, ordered working-set sessions for one exercise.

    Args:
        frame: Prepared workout rows with parsed dates and Boolean warm-up flags.
        exercise: Exact exercise name to select.
        bodyweight_load: Bodyweight offset in pounds; external load is added to it.
        allow_zero_external_load: Whether a recorded external load of zero is valid.

    Returns:
        Chronologically sorted session DataFrames and warnings for excluded data.

    Raises:
        ValueError: If ``bodyweight_load`` is negative.
        KeyError: If required workout columns are missing.
    """
    if bodyweight_load < 0:
        raise ValueError("Bodyweight load cannot be negative.")
    selected = frame.loc[frame["Exercise"].astype("string").str.strip() == exercise].copy()
    selected = selected.loc[selected["Is_Warmup"].fillna(True).eq(False)]
    warnings: list[str] = []
    required = ["Workout_ID", "Date", "Set_Number", "Weight", "Reps"]
    # If one working set is incomplete, exclude its whole session from recommendations.
    incomplete = selected[required].isna().any(axis=1)
    bad_sessions = set(
        map(tuple, selected.loc[incomplete, ["Workout_ID", "Date"]].dropna().drop_duplicates().to_numpy())
    )
    if incomplete.any():
        warnings.append(f"{int(incomplete.sum())} working-set rows have missing required values; affected sessions require review.")
    selected = selected.loc[~selected.apply(lambda row: (row["Workout_ID"], row["Date"]) in bad_sessions, axis=1)]
    selected = selected.dropna(subset=required)
    # Reject IDs assigned to multiple dates rather than mixing their sets.
    inconsistent_ids = selected.groupby("Workout_ID")["Date"].nunique()
    inconsistent_ids = set(inconsistent_ids[inconsistent_ids > 1].index)
    if inconsistent_ids:
        warnings.append(f"{len(inconsistent_ids)} workout IDs map to multiple dates; affected sessions require review.")
        selected = selected.loc[~selected["Workout_ID"].isin(inconsistent_ids)]
    sessions: list[pd.DataFrame] = []
    # Validate set order and convert added load to total resistance only when configured.
    for (workout_id, date), group in selected.groupby(["Workout_ID", "Date"], sort=False):
        ordered = group.sort_values("Set_Number", kind="stable").copy()
        invalid_zero_load = (
            bodyweight_load == 0
            and not allow_zero_external_load
            and (ordered["Weight"] == 0).any()
        )
        if (ordered["Weight"] < 0).any() or invalid_zero_load or (ordered["Reps"] <= 0).any():
            warnings.append(f"Workout {workout_id} has invalid load or nonpositive repetitions; review required.")
            continue
        if ordered["Set_Number"].duplicated().any():
            warnings.append(f"Workout {workout_id} has duplicate set numbers; review required.")
            continue
        numbers = ordered["Set_Number"].tolist()
        if any(float(number) != int(number) for number in numbers):
            warnings.append(f"Workout {workout_id} has non-integer set numbers; review required.")
            continue
        if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
            warnings.append(f"Workout {workout_id} has noncontiguous set numbers; review required.")
            continue
        ordered.attrs["workout_id"] = workout_id
        ordered.attrs["date"] = date
        if bodyweight_load:
            ordered["External_Load"] = ordered["Weight"]
            ordered["Weight"] = ordered["Weight"] + bodyweight_load
            ordered.attrs["bodyweight_load"] = bodyweight_load
        sessions.append(ordered)
    sessions.sort(key=lambda session: (session.attrs["date"], str(session.attrs["workout_id"])))
    return sessions, warnings
