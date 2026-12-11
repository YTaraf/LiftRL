"""Regression checks for the rule-based progression decisions."""

import pandas as pd
import pytest

from liftrl.models.baseline import ExerciseConfig, recommend_next_session


@pytest.fixture
def config():
    """Provide the common three-set configuration used by progression tests.

    Returns:
        A 9–10 rep ``ExerciseConfig`` requiring two valid sessions.
    """
    return ExerciseConfig(9, 10, 3, 2.5, min_history_sessions=2)


def session(reps, weight=100, date="2026-01-01", exercise="Bench"):
    """Build a dated exercise session for baseline tests.

    Args:
        reps: Ordered repetitions, one value per working set.
        weight: Shared load or one load per set.
        date: Session date in a pandas-compatible format.
        exercise: Exercise label attached to the sets.

    Returns:
        A set-level DataFrame carrying workout ID and date in its attributes.
    """
    frame = pd.DataFrame({"Exercise": exercise, "Set_Number": range(1, len(reps) + 1),
                          "Weight": weight if isinstance(weight, list) else [weight] * len(reps),
                          "Reps": reps})
    frame.attrs["date"] = pd.Timestamp(date)
    frame.attrs["workout_id"] = date
    return frame


@pytest.mark.parametrize("pattern,action", [
    ([10, 10, 10], "increase"), ([10, 10, 9], "increase"),
    ([10, 9, 7], "maintain"), ([10, 7, 5], "decrease"),
    ([7, 6, 5], "decrease"), ([8, 8, 8], "maintain"),
    ([7, 7, 7], "maintain"), ([6, 6, 6], "maintain"),
])
def test_sequential_patterns(pattern, action, config):
    """Check the expected action for each ordered set pattern.

    Args:
        pattern: Repetitions to evaluate in working-set order.
        action: Expected session classification.
        config: Shared progression configuration fixture.

    Returns:
        None; assertions compare the decision, reps, and explanation.
    """
    result = recommend_next_session("Bench", [session(pattern, date="2026-01-01"), session(pattern, date="2026-01-08")], config)
    assert result.action == action
    assert result.set_reps == pattern
    assert result.reason


def test_requires_history_and_configuration(config):
    """Check that missing history or configuration yields review.

    Args:
        config: Shared progression configuration fixture.

    Returns:
        None; assertions check both review cases.
    """
    insufficient = recommend_next_session("Bench", [session([10, 10, 10])], config)
    unconfigured = recommend_next_session("Bench", [session([10, 10, 10])], None)
    assert insufficient.action == "review"
    assert unconfigured.action == "review"


def test_one_successful_set_does_not_trigger_increase(config):
    """Check that one strong set among weaker sets does not trigger an increase.

    Args:
        config: Shared progression configuration fixture.

    Returns:
        None; asserts the result is maintain.
    """
    rows = [session([10, 8, 8], date="2026-01-01"), session([10, 8, 8], date="2026-01-08")]
    assert recommend_next_session("Bench", rows, config).action == "maintain"


def test_recommendation_is_deterministic(config):
    """Check that identical inputs serialize to the same recommendation.

    Args:
        config: Shared progression configuration fixture.

    Returns:
        None; asserts both serialized recommendations are equal.
    """
    rows = [session([10, 10, 9], date="2026-01-01"), session([10, 10, 9], date="2026-01-08")]
    first = recommend_next_session("Bench", rows, config).to_dict()
    second = recommend_next_session("Bench", rows, config).to_dict()
    assert first == second


def test_increase_requires_two_successful_sessions(config):
    """Check that an increase needs repeated recent successful sessions.

    Args:
        config: Shared progression configuration fixture.

    Returns:
        None; asserts the mixed sequence maintains load.
    """
    rows = [session([10, 10, 10], date="2026-01-01"), session([10, 9, 8], date="2026-01-08")]
    assert recommend_next_session("Bench", rows, config).action == "maintain"


def test_exercise_specific_rep_target():
    """Check that a custom target range controls the session decision.

    Returns:
        None; asserts the two-set custom-target history qualifies to increase.
    """
    cfg = ExerciseConfig(6, 8, 2, 2.5, min_history_sessions=2)
    rows = [session([8, 8], date="2026-01-01", exercise="Row"), session([8, 8], date="2026-01-08", exercise="Row")]
    assert recommend_next_session("Row", rows, cfg).action == "increase"


def test_variable_working_weights_require_review(config):
    """Check that changing load between working sets yields review.

    Args:
        config: Shared progression configuration fixture.

    Returns:
        None; asserts review and its variable-weight explanation.
    """
    result = recommend_next_session("Bench", [session([10, 10, 10], [95, 100, 100], "2026-01-01"), session([10, 10, 10], date="2026-01-08")], config)
    assert result.action == "review"
    assert "vary" in result.reason


def test_weight_change_is_bounded():
    """Check that an increment above the percentage cap yields review.

    Returns:
        None; asserts the proposed load change is blocked.
    """
    cfg = ExerciseConfig(9, 10, 3, 10, min_history_sessions=2, max_weight_change_fraction=.05)
    result = recommend_next_session("Bench", [session([10,10,10]), session([10,10,10], date="2026-01-08")], cfg)
    assert result.action == "review"
    assert "increment exceeds" in result.reason


def test_weight_change_uses_configured_increment():
    """Check that a permitted increase uses one full configured increment.

    Returns:
        None; asserts the new load is exactly one increment higher.
    """
    cfg = ExerciseConfig(9, 10, 3, 2.5, min_history_sessions=2, max_weight_change_fraction=.05)
    result = recommend_next_session("Bench", [session([10,10,10]), session([10,10,10], date="2026-01-08")], cfg)
    assert result.recommended_weight == 102.5


def test_weight_change_does_not_create_fractional_increment():
    """Check that a fractional substitute is not created when the step is too large.

    Returns:
        None; asserts review when the configured increment cannot fit the cap.
    """
    cfg = ExerciseConfig(9, 10, 3, 2.5, min_history_sessions=2, max_weight_change_fraction=.05)
    rows = [session([10,10,10],49.5), session([10,10,10],49.5,"2026-01-08")]
    result = recommend_next_session("Bench", rows, cfg)
    assert result.action == "review"
    assert "increment exceeds" in result.reason


def test_inconsistent_set_numbers_are_not_silently_used(config):
    """Check that a numbering gap in the latest session yields review.

    Args:
        config: Shared progression configuration fixture.

    Returns:
        None; asserts the data issue is named in the explanation.
    """
    broken = session([10, 10, 10]); broken.loc[2, "Set_Number"] = 4
    broken.attrs.update(date=pd.Timestamp("2026-01-08"), workout_id="broken")
    result = recommend_next_session("Bench", [session([10,10,10]), broken], config)
    assert result.action == "review"
    assert "numbering" in result.reason


def test_fractional_repetitions_require_review(config):
    """Check that fractional repetitions are rejected for recommendation use.

    Args:
        config: Shared progression configuration fixture.

    Returns:
        None; asserts review explains the whole-number requirement.
    """
    invalid = session([10, 9.5, 9], date="2026-01-08")
    result = recommend_next_session("Bench", [session([10,10,10]), invalid], config)
    assert result.action == "review"
    assert "whole numbers" in result.reason


def test_hanging_leg_raise_zero_external_load_can_increase_by_one_step():
    """Allow zero external load without adding bodyweight or blocking progression.

    Returns:
        None; checks the stored and recommended load remain external-load values.
    """
    cfg = ExerciseConfig(
        7, 10, 3, 2.5, min_history_sessions=2,
        max_weight_change_fraction=1.0, allow_zero_external_load=True,
    )
    rows = [
        session([10, 10, 10], weight=0, date="2026-01-01", exercise="Hanging Leg Raises"),
        session([10, 10, 10], weight=0, date="2026-01-08", exercise="Hanging Leg Raises"),
    ]

    result = recommend_next_session("Hanging Leg Raises", rows, cfg)

    assert result.action == "increase"
    assert result.weight_basis == "recorded external load only"
    assert result.previous_weight == result.previous_external_load == 0.0
    assert result.recommended_weight == result.recommended_external_load == 2.5
