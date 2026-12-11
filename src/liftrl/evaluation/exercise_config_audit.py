"""Build private, evidence-separated inventory and config proposal artifacts."""

from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

import pandas as pd

from liftrl.data.load_data import load_workout_data, prepare_workout_data


def _loading_type(name: str) -> tuple[str, bool | None]:
    """Infer a loading category and possible unilateral hint from an exercise label.

    Args:
        name: Exact exercise label from the workout history.

    Returns:
        A loading-category hypothesis and a unilateral flag; either may be unknown.
    """
    value = name.lower()
    unilateral = bool(re.search(r"\b(single arm|one arm|single leg|one leg|unilateral|bulgarian|split squat|lunge)\b", value))
    categories = [
        ("bodyweight_or_assisted", r"\b(pull.?ups?|chin.?ups?|dips?|push.?ups?|planks?)\b"),
        ("dumbbell", r"\b(dumbbell|db)\b"),
        ("barbell", r"\b(barbell|ez.?bar|olympic bar)\b"),
        ("machine_or_cable", r"\b(machine|cable|smith|selectorized)\b"),
        ("kettlebell", r"\b(kettlebell|kb)\b"),
        ("band", r"\b(band|resistance band)\b"),
    ]
    matches = [label for label, pattern in categories if re.search(pattern, value)]
    if not matches:
        return "unknown_from_name", True if unilateral else None
    if len(matches) > 1:
        return "mixed_or_ambiguous_from_name", True if unilateral else None
    return matches[0], True if unilateral else False


def _proposed_rep_target(name: str) -> tuple[int, int, str]:
    """Create a provisional rep-range suggestion from movement-name cues.

    Args:
        name: Exact exercise label to classify heuristically.

    Returns:
        Suggested minimum reps, maximum reps, and a rationale for human review.
    """
    value = name.lower()
    compound_terms = (
        "squat", "deadlift", "bench press", "chest press", "shoulder press", "overhead press",
        "row", "pulldown", "pull-up", "pull up", "chin-up", "chin up", "dip", "lunge",
        "hip thrust", "leg press", "push-up", "push up",
    )
    if any(term in value for term in compound_terms):
        return 6, 10, "Provisional multi-joint default (6–10); name-based, confirm before activation."
    if any(term in value for term in ("curl", "raise", "fly", "extension", "kickback", "pushdown", "calf")):
        return 7, 10, "Provisional accessory/isolation default (7–10); name-based, confirm before activation."
    return 7, 10, "Provisional general default (7–10); movement type unclear, confirm before activation."


def _session_summary(group: pd.DataFrame) -> dict[str, object]:
    """Summarize one validated workout session for inventory and step analysis.

    Args:
        group: One exercise's ordered, complete working sets from a workout.

    Returns:
        Session date, ID, set count, load range, constant-load flag, and reps.
    """
    weights = group["Weight"].astype(float)
    reps = group["Reps"].astype(float)
    return {"date": group["Date"].iloc[0], "workout_id": group["Workout_ID"].iloc[0],
            "set_count": len(group), "weight_median": float(weights.median()),
            "weight_min": float(weights.min()), "weight_max": float(weights.max()),
            "constant_weight": bool(weights.nunique() == 1), "reps": reps.astype(int).tolist()}


def build_exercise_audit(
    frame: pd.DataFrame, confirmed_weight_unit: str | None = None,
    bodyweight_exercises: set[str] | None = None,
    bodyweight_loads: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Build observed exercise statistics and separate, reviewable settings proposals.

    Args:
        frame: Raw set-level workout records.
        confirmed_weight_unit: User-confirmed workbook unit, if known.
        bodyweight_exercises: Names for which zero recorded load is valid external load.
        bodyweight_loads: Bodyweight offsets in pounds for total-resistance statistics.

    Returns:
        An exercise inventory, possible-name-match pairs, and a proposal payload.

    Raises:
        ValueError: If the frame is missing required workout columns.
    """
    clean, quality = prepare_workout_data(frame)
    bodyweight_exercises = bodyweight_exercises or set()
    bodyweight_loads = bodyweight_loads or {}
    clean["Exercise"] = clean["Exercise"].astype("string").str.strip()
    warmup = clean["Is_Warmup"].fillna(True)
    working = clean.loc[~warmup & clean["Exercise"].notna()].copy()
    # Count exposures separately from valid sessions so excluded data stays visible.
    performed_counts = (working.dropna(subset=["Workout_ID", "Date"])
                        .drop_duplicates(["Exercise", "Workout_ID", "Date"])
                        .groupby("Exercise").size().to_dict())
    # Exclude an entire session from statistics if any of its working rows are invalid.
    grouped_sessions: dict[str, list[dict[str, object]]] = {}
    valid_frames = []
    for (exercise, workout_id, date), group in working.groupby(["Exercise", "Workout_ID", "Date"], dropna=False, sort=False):
        required = ["Set_Number", "Weight", "Reps"]
        if pd.isna(workout_id) or pd.isna(date) or group[required].isna().any().any():
            continue
        bad_load = (group["Weight"] < 0).any() or (
            (group["Weight"] == 0).any() and str(exercise) not in bodyweight_exercises
        )
        if bad_load or (group["Reps"] <= 0).any() or group["Set_Number"].duplicated().any():
            continue
        ordered = group.sort_values("Set_Number", kind="stable")
        numbers = ordered["Set_Number"].astype(float).tolist()
        reps = ordered["Reps"].astype(float).tolist()
        if any(not value.is_integer() for value in numbers + reps) or numbers != list(range(int(numbers[0]), int(numbers[0]) + len(numbers))):
            continue
        valid_frames.append(ordered)
        summary = _session_summary(ordered)
        summary["weight_median"] += float(bodyweight_loads.get(str(exercise), 0))
        summary["weight_min"] += float(bodyweight_loads.get(str(exercise), 0))
        summary["weight_max"] += float(bodyweight_loads.get(str(exercise), 0))
        grouped_sessions.setdefault(str(exercise), []).append(summary)
    # Only complete, sequential sessions contribute to performance distributions.
    valid = pd.concat(valid_frames, ignore_index=True) if valid_frames else working.iloc[0:0].copy()

    all_labels = sorted(set(clean["Exercise"].dropna().astype(str).str.strip()) - {""})
    inventory_rows: list[dict[str, object]] = []
    proposal: dict[str, object] = {}
    # Build separate observed statistics and editable settings for every exact name.
    for exercise in all_labels:
        target_min, target_max, target_rationale = _proposed_rep_target(exercise)
        sessions = sorted(grouped_sessions.get(exercise, []), key=lambda s: (s["date"], str(s["workout_id"])))
        exercise_rows = valid.loc[valid["Exercise"] == exercise]
        reps = exercise_rows["Reps"].astype(float)
        effective_weights = exercise_rows["Weight"].astype(float) + float(bodyweight_loads.get(exercise, 0))
        session_counts = [int(s["set_count"]) for s in sessions]
        set_mode = Counter(session_counts).most_common(1)[0][0] if session_counts else None
        set_mode_share = (session_counts.count(set_mode) / len(session_counts)) if session_counts and set_mode else 0.0
        constant_sessions = [s for s in sessions if s["constant_weight"]]
        session_weights = [float(s["weight_median"]) for s in constant_sessions]
        weight_steps = [round(abs(b - a), 6) for a, b in zip(session_weights, session_weights[1:]) if abs(b - a) > 0]
        step_counts = Counter(weight_steps)
        total_step_observations = sum(step_counts.values())
        candidate_increment = None
        candidate_status = "insufficient or inconsistent step evidence; user choice needed"
        # Adjacent constant-load session differences are clues, not equipment specs.
        if total_step_observations >= 3:
            top_count = max(step_counts.values())
            most_common_step = min(step for step, occurrences in step_counts.items() if occurrences == top_count)
            if top_count / total_step_observations >= .25:
                candidate_increment = most_common_step
                candidate_status = "review candidate from most frequent adjacent-session difference"
        loading_type, unilateral = _loading_type(exercise)
        count = len(sessions)
        performed = int(performed_counts.get(exercise, 0))
        history_status = "below Q1 cutoff (<8 valid sessions)" if count < 8 else "at/above Q1 cutoff (>=8; not proof of reliability)"
        within_variable = sum(not bool(s["constant_weight"]) for s in sessions)
        unit_status = (f"user-confirmed: {confirmed_weight_unit}; not stored in source workbook"
                       if confirmed_weight_unit else "unknown; source has no unit field")
        inventory_rows.append({
            "exercise": exercise, "set_rows": int(len(exercise_rows)), "workout_sessions": performed,
            "valid_sessions_for_statistics": count,
            "first_date": str(sessions[0]["date"]) if sessions else None,
            "last_date": str(sessions[-1]["date"]) if sessions else None,
            "working_sets_mode": set_mode, "working_sets_mode_share": round(set_mode_share, 3),
            "working_sets_min": min(session_counts) if session_counts else None,
            "working_sets_max": max(session_counts) if session_counts else None,
            "reps_min": float(reps.min()) if len(reps) else None,
            "reps_p25": float(reps.quantile(.25)) if len(reps) else None,
            "reps_median": float(reps.median()) if len(reps) else None,
            "reps_p75": float(reps.quantile(.75)) if len(reps) else None,
            "reps_max": float(reps.max()) if len(reps) else None,
            "reps_by_set_number": json.dumps({str(int(n)): {"count": int(len(g)), "median": float(g["Reps"].median()),
                                                   "min": float(g["Reps"].min()), "max": float(g["Reps"].max())}
                                               for n, g in exercise_rows.groupby("Set_Number")}),
            "weight_min_observed": float(exercise_rows["Weight"].min()) if len(exercise_rows) else None,
            "weight_median_observed": float(exercise_rows["Weight"].median()) if len(exercise_rows) else None,
            "weight_max_observed": float(exercise_rows["Weight"].max()) if len(exercise_rows) else None,
            "effective_resistance_min_observed": float(effective_weights.min()) if len(effective_weights) else None,
            "effective_resistance_median_observed": float(effective_weights.median()) if len(effective_weights) else None,
            "effective_resistance_max_observed": float(effective_weights.max()) if len(effective_weights) else None,
            "distinct_working_weights": int(exercise_rows["Weight"].nunique()),
            "constant_weight_sessions": count - within_variable,
            "variable_weight_sessions": within_variable,
            "constant_weight_sessions_used_for_step_candidates": len(constant_sessions),
            "between_session_weight_step_candidates": json.dumps(dict(step_counts.most_common(10))),
            "proposed_weight_increment_candidate": candidate_increment,
            "weight_increment_candidate_status": candidate_status,
            "loading_type_name_hypothesis": loading_type, "unilateral_name_hint": unilateral,
            "weight_unit_status": unit_status, "history_sufficiency": history_status,
        })
        proposal[exercise] = {
            "target_min_reps": target_min,
            "target_max_reps": target_max,
            "rep_target_rationale": target_rationale,
            "rep_target_status": "provisional; awaiting exercise-by-exercise review",
            "expected_working_sets": set_mode,
            "expected_working_sets_rationale": (
                f"Observed mode {set_mode} in {set_mode_share:.0%} of valid sessions; provisional, confirm if set count varies."
                if set_mode is not None else "No valid working-set sessions; choose expected count manually."
            ),
            "weight_increment": candidate_increment,
            "weight_increment_candidate_status": candidate_status,
            "minimum_permitted_weight_change": 0 if candidate_increment is not None else None,
            "maximum_permitted_weight_change": None,
            "weight_change_proposal_rationale": (
                f"Candidate {candidate_increment} lb is the most frequent positive difference between consecutive constant-weight session medians; it may reflect skipped progression steps rather than equipment increment. Confirm before use; maximum permitted change remains unset."
                if candidate_increment is not None else "No sufficiently recurring observed step; choose manually after equipment review."
            ),
            "min_history_sessions": 8,
            "weight_unit": confirmed_weight_unit,
            "loading_type_name_hypothesis": loading_type,
            "unilateral_name_hint": unilateral,
            "loading_convention": "lb per dumbbell (user-confirmed)" if loading_type == "dumbbell" else loading_type,
            "loading_convention_status": "user-confirmed" if loading_type == "dumbbell" else "name-based hypothesis; confirm",
            "unilateral_status": "name-based hint" if unilateral is not None else "unknown",
            "configuration_status": "needs_user_confirmation",
            "evidence": {"observed_sessions": performed, "valid_sessions_for_statistics": count, "observed_working_set_mode": set_mode,
                          "working_set_mode_share": round(set_mode_share, 3),
                          "constant_weight_sessions_used_for_step_candidates": len(constant_sessions),
                          "observed_weight_step_candidates": step_counts.most_common(10),
                          "unilateral_name_hint": unilateral,
                          "note": "Observed repetitions are not treated as intended targets. Loading type is inferred from the name only."},
        }

    inventory = pd.DataFrame(inventory_rows).sort_values("exercise").reset_index(drop=True)
    # Similarity is for review only; no names are automatically consolidated.
    name_rows = []
    for i, left in enumerate(all_labels):
        for right in all_labels[i + 1:]:
            ratio = SequenceMatcher(None, re.sub(r"[^a-z0-9]", "", left.lower()),
                                    re.sub(r"[^a-z0-9]", "", right.lower())).ratio()
            if ratio >= .82:
                name_rows.append({"exercise_a": left, "exercise_b": right, "similarity": round(ratio, 3),
                                  "action": "manual review; not merged"})
    name_pairs = pd.DataFrame(name_rows, columns=["exercise_a", "exercise_b", "similarity", "action"])
    return inventory, name_pairs, {"quality": quality, "proposed_exercises": proposal,
                                   "unit_clarification_exercises": all_labels,
                                   "insufficient_history_exercises": [row["exercise"] for row in inventory_rows if row["valid_sessions_for_statistics"] < 8]}


def write_audit(input_path: str | Path, output_dir: str | Path) -> None:
    """Generate private inventory and configuration-review files for the routine.

    Args:
        input_path: Source workbook or CSV containing workout set records.
        output_dir: Local folder containing ``user_reviewed_settings.json`` and outputs.

    Returns:
        None. Writes the inventory, proposal, metadata, and filtered routine set rows.

    Raises:
        FileNotFoundError: If the source workbook or reviewed settings are absent.
        ValueError: If configured routine exercises or settings are invalid.
    """
    frame = load_workout_data(input_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Reviewed settings are local because they contain the user's routine and preferences.
    settings_path = output / "user_reviewed_settings.json"
    reviewed_settings = json.loads(settings_path.read_text())
    # Keep the working inventory scoped to the user's selected routine.
    routine_by_day = reviewed_settings["current_routine_by_day"]
    current_routine = {name for names in routine_by_day.values() for name in names}
    reviewed_conventions = reviewed_settings.get("loading_conventions", {})
    reviewed_conventions = {name: value for name, value in reviewed_conventions.items() if name in current_routine}
    reviewed_bodyweight = {name: float(value) for name, value in reviewed_settings.get("bodyweight_loads", {}).items()
                           if name in current_routine}
    reviewed_targets = reviewed_settings.get("rep_targets", {})
    reviewed_targets = {name: value for name, value in reviewed_targets.items() if name in current_routine}
    reviewed_set_counts = reviewed_settings.get("expected_working_sets", {})
    reviewed_set_counts = {name: value for name, value in reviewed_set_counts.items() if name in current_routine}
    reviewed_increments = reviewed_settings.get("weight_increments", {})
    reviewed_increments = {name: value for name, value in reviewed_increments.items() if name in current_routine}
    reviewed_max_changes = reviewed_settings.get("maximum_weight_changes", {})
    reviewed_max_changes = {name: value for name, value in reviewed_max_changes.items() if name in current_routine}
    max_policy = reviewed_settings.get("maximum_weight_change_policy", {})
    bodyweight_exercises = {name for name, convention in reviewed_conventions.items()
                            if convention.startswith("bodyweight-only")} | set(reviewed_bodyweight)
    # The user confirmed the workbook's weight unit as pounds.
    inventory, name_pairs, payload = build_exercise_audit(
        frame, confirmed_weight_unit="lb", bodyweight_exercises=bodyweight_exercises,
        bodyweight_loads=reviewed_bodyweight,
    )
    # Fail clearly if a configured routine label is absent from the source workbook.
    available = set(inventory["exercise"])
    unknown = current_routine - available
    if unknown:
        raise ValueError(f"Routine names not found in workout history: {sorted(unknown)}")
    inventory = inventory.loc[inventory["exercise"].isin(current_routine)].copy()
    name_pairs = name_pairs.loc[name_pairs["exercise_a"].isin(current_routine) & name_pairs["exercise_b"].isin(current_routine)].copy()
    payload["proposed_exercises"] = {name: item for name, item in payload["proposed_exercises"].items() if name in current_routine}
    payload["unit_clarification_exercises"] = [name for name in payload["unit_clarification_exercises"] if name in current_routine]
    payload["insufficient_history_exercises"] = [name for name in payload["insufficient_history_exercises"] if name in current_routine]

    def convention_status(name: str) -> str:
        """Describe whether the exercise's recorded loading convention was confirmed.

        Args:
            name: Exercise label being audited.

        Returns:
            A concise confirmation status for the audit table.
        """
        convention = reviewed_conventions.get(name, "")
        if "unresolved" in convention:
            return "partially confirmed; loading scale unresolved"
        if name in reviewed_conventions or payload["proposed_exercises"][name]["loading_type_name_hypothesis"] == "dumbbell":
            return "user-confirmed"
        return "name-based hypothesis; confirm"

    # Replace name-based defaults with the user's reviewed exercise settings.
    for exercise, config in payload["proposed_exercises"].items():
        if exercise in reviewed_increments:
            increment = float(reviewed_increments[exercise])
            if increment <= 0:
                raise ValueError(f"Weight increment must be positive for {exercise}.")
            config["weight_increment"] = increment
            config["minimum_permitted_weight_change"] = 0
            config["weight_change_proposal_rationale"] = "User-confirmed load increment; maximum change is one increment per session."
            config["weight_increment_status"] = "user-confirmed"
        else:
            config["weight_increment_status"] = config["weight_increment_candidate_status"]
        if exercise in reviewed_max_changes:
            maximum = float(reviewed_max_changes[exercise])
            if maximum < 0:
                raise ValueError(f"Maximum weight change must be nonnegative for {exercise}.")
            config["maximum_permitted_weight_change"] = maximum
            config["maximum_weight_change_status"] = "user-confirmed; delta from latest working weight"
        elif max_policy.get("maximum_steps_per_session") == 1 and exercise in reviewed_increments:
            config["maximum_permitted_weight_change"] = float(reviewed_increments[exercise])
            config["maximum_weight_change_status"] = "user-confirmed global rule; one configured increment per session"
        elif max_policy.get("maximum_steps_per_session") == 1:
            config["maximum_permitted_weight_change"] = None
            config["maximum_weight_change_status"] = "one-step global rule confirmed; awaiting increment confirmation"
        else:
            config["maximum_weight_change_status"] = "awaiting user decision"
        if exercise in bodyweight_exercises:
            bodyweight_load = reviewed_bodyweight.get(exercise, 0.0)
            config["bodyweight_load"] = bodyweight_load
            if bodyweight_load:
                config["weight_basis"] = "total resistance = bodyweight + recorded external load"
                config["minimum_total_resistance"] = bodyweight_load
                config["allow_zero_external_load"] = False
            else:
                config["weight_basis"] = "recorded external load only; no bodyweight offset"
                config["minimum_total_resistance"] = None
                config["allow_zero_external_load"] = True
            config["weight_increment"] = reviewed_increments.get(exercise)
            config["minimum_permitted_weight_change"] = 0 if exercise in reviewed_increments else None
            config["maximum_permitted_weight_change"] = None
            config["weight_increment_status"] = (
                "user-confirmed external-load increment" if exercise in reviewed_increments
                else "total resistance supported; external-load increment needs confirmation"
            )
            config["maximum_weight_change_status"] = (
                "one-step global rule confirmed; awaiting increment confirmation"
                if exercise not in reviewed_increments else
                "user-confirmed global rule; one external-load increment per session"
            )
            if exercise in reviewed_increments and max_policy.get("maximum_steps_per_session") == 1:
                config["maximum_permitted_weight_change"] = float(reviewed_increments[exercise])
        if exercise in reviewed_targets:
            target_min, target_max = reviewed_targets[exercise]["target_min_reps"], reviewed_targets[exercise]["target_max_reps"]
            if target_min < 1 or target_max < target_min or target_max > 10:
                raise ValueError(f"Invalid reviewed rep range for {exercise}: {target_min}–{target_max}")
            config["target_min_reps"] = target_min
            config["target_max_reps"] = target_max
            config["rep_target_rationale"] = "User-confirmed exercise-specific target."
            config["rep_target_status"] = "user-confirmed"
        if exercise in reviewed_set_counts:
            expected_sets = int(reviewed_set_counts[exercise])
            if expected_sets < 1:
                raise ValueError(f"Expected working-set count must be positive for {exercise}.")
            config["expected_working_sets"] = expected_sets
            config["expected_working_sets_rationale"] = "User-confirmed exercise-specific expected set count."
            config["expected_working_sets_status"] = "user-confirmed"
        else:
            config["expected_working_sets_status"] = "historical mode; user-reviewed default"
        config["configuration_status"] = "user-reviewed for current routine"
        config["in_current_routine"] = exercise in current_routine
        if exercise in reviewed_conventions:
            config["loading_convention"] = reviewed_conventions[exercise]
            config["loading_convention_status"] = convention_status(exercise)
            if "single-arm" in reviewed_conventions[exercise]:
                config["unilateral_name_hint"] = True
                config["unilateral_status"] = "user-confirmed single-arm"
        elif config["loading_convention"] == "lb per dumbbell (user-confirmed)":
            config["loading_convention_status"] = "user-confirmed"
    # Attach confirmed conventions after the historical metrics are calculated.
    inventory["loading_convention"] = inventory["exercise"].map(
        lambda name: reviewed_conventions.get(name, "lb per dumbbell (user-confirmed)"
                                              if payload["proposed_exercises"][name]["loading_type_name_hypothesis"] == "dumbbell"
                                              else payload["proposed_exercises"][name]["loading_type_name_hypothesis"])
    )
    inventory["loading_convention_status"] = inventory["exercise"].map(
        convention_status
    )
    inventory["unilateral_name_hint"] = inventory["exercise"].map(
        lambda name: payload["proposed_exercises"][name]["unilateral_name_hint"]
    )
    inventory["unilateral_status"] = inventory["exercise"].map(
        lambda name: "user-confirmed single-arm" if "single-arm" in reviewed_conventions.get(name, "")
        else "name-based hint" if pd.notna(payload["proposed_exercises"][name]["unilateral_name_hint"])
        else "unknown"
    )
    inventory["in_current_routine"] = inventory["exercise"].isin(current_routine)
    inventory["user_confirmed_weight_increment"] = inventory["exercise"].map(reviewed_increments)
    # Export the private routine slice and review tables separately from source data.
    inventory.to_csv(output / "exercise_inventory.csv", index=False)
    exercise_names = frame["Exercise"].astype("string").str.strip()
    frame.loc[exercise_names.isin(current_routine)].to_csv(output / "current_routine_sets.csv", index=False)
    (output / "exercise_configuration_proposal.json").write_text(json.dumps(payload["proposed_exercises"], indent=2))
    proposal_rows = []
    for exercise, config in payload["proposed_exercises"].items():
        evidence = config.pop("evidence")
        proposal_rows.append({"exercise": exercise, **config,
                              "observed_sessions": evidence["observed_sessions"],
                              "valid_sessions_for_statistics": evidence["valid_sessions_for_statistics"],
                              "observed_working_set_mode": evidence["observed_working_set_mode"],
                              "working_set_mode_share": evidence["working_set_mode_share"],
                              "observed_weight_step_candidates": json.dumps(evidence["observed_weight_step_candidates"]),
                              "unilateral_name_hint": evidence["unilateral_name_hint"]})
        config["evidence"] = evidence
    pd.DataFrame(proposal_rows).to_csv(output / "proposed_exercise_configuration.csv", index=False)
    # Keep unknown machine base resistance explicit instead of estimating it.
    starting_resistance_rows = []
    for exercise, value in reviewed_settings.get("machine_starting_resistance_lb", {}).items():
        convention = reviewed_settings.get("loading_conventions", {}).get(exercise, "")
        per_side = "per-side" in convention.lower()
        starting_resistance_rows.append({
            "exercise": exercise,
            "recorded_load": "added plates per side (lb)" if per_side else "machine displayed/total resistance (lb)",
            "current_total_load_formula": (f"2 × recorded per-side load + {value:g} lb machine starting resistance"
                                           if per_side else f"recorded total/displayed load; starting resistance {value:g} lb"),
            "machine_starting_resistance_lb": value,
            "status": "user-confirmed",
        })
    for exercise, convention in reviewed_conventions.items():
        if "unknown machine starting resistance" in convention:
            starting_resistance_rows.append({
                "exercise": exercise, "recorded_load": "added plates per side (lb)",
                "current_total_load_formula": "2 × recorded per-side load + machine starting resistance",
                "machine_starting_resistance_lb": None, "status": "unknown; may be updated when identified",
            })
    starting_resistance = pd.DataFrame(starting_resistance_rows)
    starting_resistance.to_csv(output / "machine_starting_resistance_needed.csv", index=False)
    exercise_labels = frame["Exercise"].astype("string").str.strip()
    zero_bodyweight_rows = {
        exercise: int(frame.loc[exercise_labels.eq(exercise), "Weight"].eq(0).sum())
        for exercise in bodyweight_exercises
    }
    # Store concise audit metadata alongside the CSV inventory and configuration.
    report = {"quality_report": payload["quality"],
              "exercise_count": len(inventory),
              "ambiguous_name_pair_count": len(name_pairs),
              "confirmed_weight_unit": "lb",
              "within_session_variable_weight_policy": reviewed_settings.get("within_session_variable_weight_policy", "review"),
              "future_session_loading_policy": reviewed_settings.get("future_session_loading_policy", {}),
              "bodyweight_resistance": {
                  exercise: {"bodyweight_lb": load, "external_load_source_column": "Weight",
                             "zero_external_load_rows": zero_bodyweight_rows.get(exercise, 0),
                             "effective_resistance": "bodyweight + external load"}
                  for exercise, load in reviewed_bodyweight.items()
              },
              "confirmed_loading_conventions": {"dumbbell": "lb per dumbbell", **reviewed_conventions},
              "loading_convention_clarification_exercises": [
                  name for name in payload["unit_clarification_exercises"]
                  if payload["proposed_exercises"][name]["loading_convention_status"] != "user-confirmed"
              ],
              "machine_starting_resistance_needed": [row["exercise"] for row in starting_resistance_rows],
              "current_routine_exercises": sorted(current_routine),
              "insufficient_history_exercises": payload["insufficient_history_exercises"],
                  "loading_type_name_hypotheses": inventory[["exercise", "loading_type_name_hypothesis", "unilateral_name_hint"]].to_dict(orient="records"),
              "proposal_notes": [
                  "Rep targets are exercise-specific and user-confirmed. Completed repetitions were not used to infer intended targets; no maximum exceeds 10.",
                  "Expected working sets use the observed mode where valid sessions exist; low mode share is flagged for review.",
                  "Historical weight-step candidates came from adjacent constant-load sessions and may reflect skipped steps. The user reviewed an increment for every current-routine exercise; the configured maximum is one increment per session.",
                  "The user-selected minimum history cutoff is eight valid sessions (the exercise-count Q1); it is not a reliability guarantee.",
                  "Within-session variable working weights remain review cases, per user decision.",
                  "Pull-Ups use 170 lb bodyweight plus recorded external load as the total-resistance convention. Hanging Leg Raises retain recorded external load only; no bodyweight offset is added. Both use a confirmed 2.5 lb external-load increment.",
                  "Name similarity pairs are review prompts; no names were merged.",
              ]}
    report["current_routine_exercises"] = len(current_routine)
    report["historical_nonroutine_exercises_excluded_from_proposal"] = len(available - current_routine)
    (output / "exercise_configuration_audit.json").write_text(json.dumps(report, indent=2, default=str))
    decisions = [
        "# Current routine audit", "",
        f"This private audit covers the **{len(inventory)} exercises** in the current routine. The source workbook is preserved unchanged; historical exercises outside the routine are excluded from these outputs.", "",
        "## Review notes", "",
        "- Completed repetitions are observations, not intended targets. Rep targets are user-specific, capped at 10, and remain separate from the historical statistics.",
        "- The user confirmed all weights are in pounds, including dumbbell weight per dumbbell. Loading conventions are recorded per exercise; do not compare loads across different conventions.",
        "- Expected set counts use the observed mode unless the user supplied an exercise-specific count; the forearm curl target is two sets.",
        "- The eight-session Q1 cutoff is a screening threshold, not a guarantee that a recommendation is reliable. See `exercise_inventory.csv` for valid and total session counts.",
        "- Historical increment candidates can represent skipped steps. The user reviewed a load increment for every current-routine exercise; at most one configured increment is allowed per session.",
        "- Sessions with different working weights across sets remain review cases, as confirmed by the user.",
        "- Cable Lateral Raises, Machine Pec Deck, and Machine Belt Squat should use one working weight across sets in future sessions; historical variable-weight sessions remain review cases.",
        "- Per-side machine plate loads are kept as recorded. Where a machine's starting resistance is unknown, total load remains unresolved and is listed in `machine_starting_resistance_needed.csv`.",
        "- Pull-Ups use total resistance = 170 lb bodyweight + recorded external load. Hanging Leg Raises retain recorded external load only; zero is a valid recorded load and no 170 lb offset is added. Both use a confirmed 2.5 lb increment, with at most one increment per session.", "",
        "## Files", "",
        "- `current_routine_sets.csv`: private set-level rows for current-routine exercises only.",
        "- `exercise_inventory.csv`: historical counts, distributions, and loading notes.",
        "- `proposed_exercise_configuration.csv` and `.json`: routine-only settings with historical evidence; the active baseline settings are in `experiments/configs/progression_baseline.json`.",
        "- `machine_starting_resistance_needed.csv`: unresolved machine base resistance, kept editable for later updates.",
        "- `exercise_configuration_audit.json`: audit quality and coverage summary.",
        "- `user_reviewed_settings.json`: source of the current routine and user-confirmed decisions.", "",
        "All files in this directory are private local data and are excluded from Git.",
    ]
    (output / "README.md").write_text("\n".join(decisions) + "\n")
    # Remove obsolete all-exercise review exports left by earlier audit versions.
    for obsolete in ("ambiguous_exercise_names.csv", "weight_unit_clarification.csv", "insufficient_history.csv"):
        (output / obsolete).unlink(missing_ok=True)


def main() -> None:
    """Run the audit command with user-selectable source and output paths.

    Returns:
        None. Writes routine audit artifacts to the selected output directory.

    Raises:
        FileNotFoundError: If the source workbook or local reviewed settings are missing.
        ValueError: If the source schema or saved settings are invalid.
    """
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/Exercise_History.xlsx")
    parser.add_argument("--output-dir", default="data/processed/exercise_config_audit")
    args = parser.parse_args()
    write_audit(args.data, args.output_dir)
    print(f"Private exercise audit written to {args.output_dir}")


if __name__ == "__main__":
    main()
