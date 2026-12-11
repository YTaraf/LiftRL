"""Transparent, exercise-specific progression baseline."""

from dataclasses import asdict, dataclass
import math
from typing import Literal

import pandas as pd

Action = Literal["increase", "maintain", "decrease", "review"]


@dataclass(frozen=True)
class ExerciseConfig:
    """Validated progression thresholds and load bounds for one exercise.

    Args:
        target_min_reps: Lower bound of the exercise's target range.
        target_max_reps: Upper bound of the exercise's target range.
        expected_working_sets: Required working-set count for a recommendation.
        weight_increment: Full load step used for any increase or decrease.
        min_history_sessions: Minimum valid historical sessions required.
        history_window: Number of recent sessions considered for a decision.
        permitted_final_set_decline: Allowed first-to-last rep drop for progression.
        substantial_decline: Rep drop threshold supporting a reduction decision.
        max_weight_change_fraction: Largest single increment relative to current load.
        min_weight: Minimum allowed recommended load.
        max_weight: Optional maximum allowed recommended load.
        bodyweight_load: Bodyweight component added to recorded external load.
        allow_zero_external_load: Whether zero recorded external load is valid.

    Raises:
        ValueError: If targets, limits, increments, or bodyweight are invalid.
    """
    target_min_reps: int
    target_max_reps: int
    expected_working_sets: int
    weight_increment: float
    min_history_sessions: int = 2
    history_window: int = 4
    permitted_final_set_decline: int = 1
    substantial_decline: int = 4
    max_weight_change_fraction: float = 0.05
    min_weight: float = 0.0
    max_weight: float | None = None
    bodyweight_load: float = 0.0
    allow_zero_external_load: bool = False

    def __post_init__(self) -> None:
        """Validate targets and bounds after dataclass fields are initialized.

        Returns:
            None.

        Raises:
            ValueError: If any configuration value is outside its valid range.
        """
        if self.target_min_reps < 1 or self.target_max_reps < self.target_min_reps:
            raise ValueError("Repetition target range must be positive and ordered.")
        if self.expected_working_sets < 1 or self.weight_increment <= 0:
            raise ValueError("Expected sets and weight increment must be positive.")
        if self.min_history_sessions < 1 or self.history_window < 1:
            raise ValueError("History requirements must be positive.")
        if not 0 < self.max_weight_change_fraction <= 1:
            raise ValueError("Maximum weight-change fraction must be in (0, 1].")
        if self.min_weight < 0 or (self.max_weight is not None and self.max_weight < self.min_weight):
            raise ValueError("Weight bounds are invalid.")
        if self.bodyweight_load < 0:
            raise ValueError("Bodyweight load cannot be negative.")
        if self.bodyweight_load and self.min_weight < self.bodyweight_load:
            raise ValueError("Minimum total resistance cannot be below bodyweight load.")


@dataclass
class Recommendation:
    """One action with the load basis and historical evidence used to choose it.

    Attributes:
        exercise: Exercise receiving the recommendation.
        action: Increase, maintain, decrease, or review.
        previous_weight: Current recorded load or total resistance.
        recommended_weight: Proposed recorded load or total resistance.
        target_reps: Configured repetition interval.
        set_reps: Ordered reps from the latest session.
        reason: Plain-language explanation for the action.
        history_context: Recent session-level decisions and evidence.
        weight_basis: Whether loads mean recorded weight or total resistance.
        previous_external_load: Added load for a bodyweight exercise, if applicable.
        recommended_external_load: Proposed added load for a bodyweight exercise.
    """
    exercise: str
    action: Action
    previous_weight: float | None
    recommended_weight: float | None
    target_reps: tuple[int, int] | None
    set_reps: list[int]
    reason: str
    history_context: list[dict[str, object]]
    weight_basis: str = "recorded working load"
    previous_external_load: float | None = None
    recommended_external_load: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize all recommendation fields for reports or an application API.

        Returns:
            A dictionary containing the action, load basis, explanation, and evidence.
        """
        return asdict(self)


def _session_decision(reps: list[int], config: ExerciseConfig) -> tuple[Action, str]:
    """Classify one ordered set sequence using target hits and fatigue rules.

    Args:
        reps: Whole-number repetitions in set order.
        config: Exercise-specific target and decline thresholds.

    Returns:
        The session action and a user-facing explanation.
    """
    if not reps:
        return "review", "No valid working-set repetitions are available."
    # Compare the sets in sequence; session averages would hide late-set fatigue.
    below = sum(value < config.target_min_reps for value in reps)
    first_to_last_decline = reps[0] - reps[-1]
    modest_final_decline = first_to_last_decline <= config.permitted_final_set_decline
    all_in_range = all(config.target_min_reps <= value <= config.target_max_reps for value in reps)
    reaches_top = reps[-1] >= config.target_max_reps - config.permitted_final_set_decline

    # A large decline across several low sets is stronger evidence to reduce load.
    if below >= 2 and first_to_last_decline >= config.substantial_decline:
        return "decrease", "Multiple sets were below target with a substantial first-to-last decline."
    # A modest final-set drop is allowed when every set still reaches the target.
    if all_in_range and modest_final_decline and reaches_top:
        return "increase", "All sets reached the target range; the final-set decline was modest."
    if below >= 2 and min(reps) <= config.target_min_reps - 2 and first_to_last_decline >= 2:
        return "decrease", "Several working sets were low and performance declined across the set sequence."
    return "maintain", "Set performance is mixed, below the progression threshold, or shows expected fatigue."


def _weight_for(action: Action, previous: float, config: ExerciseConfig) -> tuple[float | None, str | None]:
    """Apply one configured increment and enforce load limits.

    Args:
        action: Session-level increase, maintain, decrease, or review decision.
        previous: Latest valid working load or total resistance.
        config: Increment, percentage cap, and absolute load bounds.

    Returns:
        Proposed load and no error, or ``None`` with a review explanation.
    """
    if action == "maintain":
        return previous, None
    if action not in {"increase", "decrease"}:
        return None, None
    reference_weight = previous
    if config.allow_zero_external_load and previous == 0:
        reference_weight = config.weight_increment
    permitted_change = reference_weight * config.max_weight_change_fraction
    # Never invent a smaller step when the configured increment does not fit.
    steps = math.floor((permitted_change + 1e-12) / config.weight_increment)
    if steps < 1:
        return None, "The configured increment exceeds the permitted change limit; review configuration."
    change = config.weight_increment
    proposed = previous + change if action == "increase" else previous - change
    if action == "increase" and config.max_weight is not None and proposed > config.max_weight:
        return None, "The next configured increment exceeds the maximum weight; review configuration."
    if action == "decrease" and proposed < config.min_weight:
        return None, "The next configured decrement exceeds the minimum weight; review configuration."
    proposed = round(proposed, 4)
    if proposed == previous:
        return None, "Configured weight bounds prevent a change; review configuration."
    return proposed, None


def recommend_next_session(
    exercise: str,
    exercise_history: list[pd.DataFrame],
    config: ExerciseConfig | None,
) -> Recommendation:
    """Recommend one next-session action from recent ordered working-set sessions.

    Args:
        exercise: Exact exercise name being evaluated.
        exercise_history: Chronological session DataFrames from the session builder.
        config: Exercise configuration, or ``None`` when it is missing.

    Returns:
        An explained recommendation; incomplete or inconsistent evidence yields review.
    """
    if config is None:
        return Recommendation(exercise, "review", None, None, None, [], "Exercise target configuration is required.", [])
    basis = (
        f"total resistance ({config.bodyweight_load:g} lb bodyweight + external load)"
        if config.bodyweight_load
        else "recorded external load only"
        if config.allow_zero_external_load
        else "recorded working load"
    )
    if len(exercise_history) < config.min_history_sessions:
        return Recommendation(exercise, "review", None, None, (config.target_min_reps, config.target_max_reps), [],
                              f"Need {config.min_history_sessions} valid sessions; found {len(exercise_history)}.", [],
                              weight_basis=basis)
    # Evaluate only the recent configured window, ordered by workout date.
    history = sorted(exercise_history, key=lambda s: (s.attrs.get("date"), str(s.attrs.get("workout_id"))))[-config.history_window:]
    contexts: list[dict[str, object]] = []
    decisions: list[Action] = []
    for session in history:
        raw_numbers = session["Set_Number"].astype(float).tolist()
        raw_reps = session["Reps"].astype(float).tolist()
        raw_weights = session["Weight"].astype(float).tolist()
        if any(not value.is_integer() for value in raw_numbers + raw_reps):
            return Recommendation(exercise, "review", None, None,
                                  (config.target_min_reps, config.target_max_reps), [],
                                  "Set numbers and repetitions must be whole numbers; review data before recommending.", contexts, weight_basis=basis)
        invalid_weight = any(
            value < 0 or (value == 0 and not config.allow_zero_external_load)
            for value in raw_weights
        )
        if any(value <= 0 for value in raw_numbers + raw_reps) or invalid_weight:
            return Recommendation(exercise, "review", None, None,
                                  (config.target_min_reps, config.target_max_reps), [],
                                  "Working-set data contains nonpositive set numbers, repetitions, or weight; review before recommending.", contexts, weight_basis=basis)
        set_numbers = [int(value) for value in raw_numbers]
        if set_numbers != list(range(set_numbers[0], set_numbers[0] + len(set_numbers))):
            return Recommendation(exercise, "review", None, None,
                                  (config.target_min_reps, config.target_max_reps), [],
                                  "Working-set numbering is duplicated or noncontiguous; review data before recommending.", contexts, weight_basis=basis)
        weights = raw_weights
        reps = [int(value) for value in raw_reps]
        if len(reps) != config.expected_working_sets:
            return Recommendation(exercise, "review", None, None,
                                  (config.target_min_reps, config.target_max_reps), reps,
                                  f"Found {len(reps)} working sets; configuration expects {config.expected_working_sets}. Review before recommending.", contexts, weight_basis=basis)
        if len(set(weights)) != 1:
            return Recommendation(exercise, "review", None, None, (config.target_min_reps, config.target_max_reps), reps,
                                  "Working-set weights vary within the latest history; review loading scheme before recommending one weight.", contexts, weight_basis=basis)
        action, reason = _session_decision(reps, config)
        context = {"date": str(session.attrs.get("date")), "weight": weights[0], "reps": reps,
                   "decision": action, "reason": reason}
        if "External_Load" in session:
            context["external_load"] = float(session["External_Load"].iloc[-1])
        contexts.append(context)
        decisions.append(action)
    latest = history[-1]
    latest_reps = latest["Reps"].astype(int).tolist()
    latest_weight = float(latest["Weight"].iloc[-1])
    # Require repeat evidence before increasing, and repeated poor performance before reducing.
    if decisions[-1] == "increase" and len(decisions) >= 2 and decisions[-2] == "increase":
        action: Action = "increase"
        reason = contexts[-1]["reason"]
    elif decisions[-1] == "decrease" and decisions.count("decrease") >= 2:
        action = "decrease"
        reason = "Poor sequential performance has recurred across recent sessions. " + str(contexts[-1]["reason"])
    else:
        action = "maintain"
        reason = str(contexts[-1]["reason"])
        if decisions[-1] in {"increase", "decrease"}:
            reason += " Recent history does not yet confirm a change, so maintain for now."
    recommended, bounds_reason = _weight_for(action, latest_weight, config)
    if bounds_reason:
        action, reason = "review", bounds_reason
    previous_external = (
        float(latest["External_Load"].iloc[-1])
        if "External_Load" in latest
        else latest_weight if config.allow_zero_external_load
        else None
    )
    recommended_external = (
        round(recommended - config.bodyweight_load, 4)
        if recommended is not None and config.bodyweight_load
        else round(recommended, 4)
        if recommended is not None and config.allow_zero_external_load
        else None
    )
    return Recommendation(exercise, action, latest_weight, recommended,
                          (config.target_min_reps, config.target_max_reps), latest_reps, reason, contexts,
                          basis, previous_external, recommended_external)
