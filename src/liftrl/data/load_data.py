"""Loading and quality checks for workout set records."""

from pathlib import Path
from typing import Any

import pandas as pd

# These fields are needed to group, order, and evaluate working sets.
REQUIRED_COLUMNS = {
    "Workout_ID", "Date", "Exercise", "Set_Number", "Is_Warmup", "Weight", "Reps"
}


def load_workout_data(path: str | Path, sheet_name: str | int = 0) -> pd.DataFrame:
    """Load set records from a CSV or Excel workbook.

    Args:
        path: Source file path. Supported formats are CSV, XLSX, and XLSM.
        sheet_name: Worksheet name or index for Excel input; defaults to the first sheet.

    Returns:
        A DataFrame with trimmed column names and all source columns preserved.

    Raises:
        ValueError: If the format is unsupported or a required column is missing.
        FileNotFoundError: If the source file does not exist.
    """
    path = Path(path)
    # Select the reader from the file extension so extra workbook columns survive.
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() in {".xlsx", ".xlsm"}:
        frame = pd.read_excel(path, sheet_name=sheet_name)
    else:
        raise ValueError("Supported input formats are CSV, XLSX, and XLSM.")
    # Normalize header whitespace before checking the required schema.
    frame.columns = frame.columns.astype(str).str.strip()
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required workout columns: {missing}")
    return frame


def _warmup_values(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse common warm-up values and identify values that need review.

    Args:
        series: Raw warm-up column values from the source file.

    Returns:
        A nullable Boolean Series and a Boolean mask of unrecognized nonmissing values.
    """
    normalized = series.astype("string").str.strip().str.lower()
    true_values = {"true", "1", "yes", "y"}
    false_values = {"false", "0", "no", "n"}
    parsed = normalized.map(lambda value: value in true_values if pd.notna(value) else pd.NA)
    invalid = normalized.notna() & ~normalized.isin(true_values | false_values)
    return parsed.astype("boolean"), invalid


def prepare_workout_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize key columns and report data-quality counts without changing row coverage.

    Args:
        frame: Raw set-level workout records containing all required columns.

    Returns:
        A normalized copy of the frame and a dictionary of quality counts.

    Raises:
        ValueError: If any required workout column is absent.
    """
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required workout columns: {missing}")
    # Keep the caller's data untouched while preparing a working copy.
    result = frame.copy()
    report: dict[str, Any] = {"rows": len(result), "exact_duplicate_rows": int(result.duplicated().sum())}
    # Invalid values become missing and are counted in the quality report.
    result["Date"] = pd.to_datetime(result["Date"], errors="coerce")
    report["invalid_dates"] = int(result["Date"].isna().sum())
    for column in ("Set_Number", "Weight", "Reps"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
        report[f"missing_or_invalid_{column.lower()}"] = int(result[column].isna().sum())
    result["Is_Warmup"], invalid_warmup = _warmup_values(result["Is_Warmup"])
    report["invalid_warmup_flags"] = int(invalid_warmup.sum())
    report["missing_workout_ids"] = int(result["Workout_ID"].isna().sum())
    report["missing_exercises"] = int(result["Exercise"].isna().sum())
    # Separate valid zero external loads from negative values that require review.
    report["zero_weights"] = int(result["Weight"].eq(0).sum())
    report["negative_weights"] = int(result["Weight"].lt(0).sum())
    report["positive_weights"] = int(result["Weight"].gt(0).sum())
    report["nonpositive_reps"] = int((result["Reps"] <= 0).fillna(False).sum())
    report["nonpositive_set_numbers"] = int((result["Set_Number"] <= 0).fillna(False).sum())
    # Flag workout IDs that would otherwise mix records from different dates.
    id_dates = result.groupby("Workout_ID", dropna=False)["Date"].nunique(dropna=True)
    report["workout_ids_with_multiple_dates"] = int((id_dates > 1).sum())
    valid = result.dropna(subset=["Workout_ID", "Exercise", "Set_Number"])
    groups = valid.groupby(["Workout_ID", "Exercise"])["Set_Number"].agg(
        rows="size", distinct="nunique", minimum="min", maximum="max"
    )
    report["duplicate_set_number_groups"] = int((groups["rows"] > groups["distinct"]).sum())
    report["noncontiguous_set_number_groups"] = int(
        ((groups["minimum"] != 1) | (groups["maximum"] != groups["distinct"])).sum()
    )
    return result, report
