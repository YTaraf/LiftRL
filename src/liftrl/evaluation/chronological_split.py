"""Chronological date-level splits that keep sessions intact."""

import pandas as pd


def chronological_split(
    frame: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by unique dates; all sessions and sets from a date stay together."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than one.")
    dates = pd.Index(frame["Date"].dropna().drop_duplicates().sort_values())
    if len(dates) < 3:
        raise ValueError("At least three distinct workout dates are required.")
    train_end = max(1, int(len(dates) * train_fraction))
    validation_end = max(train_end + 1, int(len(dates) * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, len(dates) - 1)
    train_dates, validation_dates = dates[:train_end], dates[train_end:validation_end]
    test_dates = dates[validation_end:]
    return tuple(frame.loc[frame["Date"].isin(part)].copy() for part in (train_dates, validation_dates, test_dates))
