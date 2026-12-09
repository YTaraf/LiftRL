import pandas as pd
import pytest

from liftrl.models.baseline import ExerciseConfig, recommend_next_session


@pytest.fixture
def config():
    return ExerciseConfig(9, 10, 3, 2.5, min_history_sessions=2)


def session(reps, weight=100, date="2026-01-01", exercise="Bench"):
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
    result = recommend_next_session("Bench", [session(pattern, date="2026-01-01"), session(pattern, date="2026-01-08")], config)
    assert result.action == action
    assert result.set_reps == pattern
    assert result.reason


def test_requires_history_and_configuration(config):
    insufficient = recommend_next_session("Bench", [session([10, 10, 10])], config)
    unconfigured = recommend_next_session("Bench", [session([10, 10, 10])], None)
    assert insufficient.action == "review"
    assert unconfigured.action == "review"


def test_one_successful_set_does_not_trigger_increase(config):
    rows = [session([10, 8, 8], date="2026-01-01"), session([10, 8, 8], date="2026-01-08")]
    assert recommend_next_session("Bench", rows, config).action == "maintain"


def test_recommendation_is_deterministic(config):
    rows = [session([10, 10, 9], date="2026-01-01"), session([10, 10, 9], date="2026-01-08")]
    first = recommend_next_session("Bench", rows, config).to_dict()
    second = recommend_next_session("Bench", rows, config).to_dict()
    assert first == second


def test_increase_requires_two_successful_sessions(config):
    rows = [session([10, 10, 10], date="2026-01-01"), session([10, 9, 8], date="2026-01-08")]
    assert recommend_next_session("Bench", rows, config).action == "maintain"


def test_exercise_specific_rep_target():
    cfg = ExerciseConfig(6, 8, 2, 2.5, min_history_sessions=2)
    rows = [session([8, 8], date="2026-01-01", exercise="Row"), session([8, 8], date="2026-01-08", exercise="Row")]
    assert recommend_next_session("Row", rows, cfg).action == "increase"


def test_variable_working_weights_require_review(config):
    result = recommend_next_session("Bench", [session([10, 10, 10], [95, 100, 100], "2026-01-01"), session([10, 10, 10], date="2026-01-08")], config)
    assert result.action == "review"
    assert "vary" in result.reason


def test_weight_change_is_bounded():
    cfg = ExerciseConfig(9, 10, 3, 10, min_history_sessions=2, max_weight_change_fraction=.05)
    result = recommend_next_session("Bench", [session([10,10,10]), session([10,10,10], date="2026-01-08")], cfg)
    assert result.action == "review"
    assert "increment exceeds" in result.reason


def test_weight_change_uses_configured_increment():
    cfg = ExerciseConfig(9, 10, 3, 2.5, min_history_sessions=2, max_weight_change_fraction=.05)
    result = recommend_next_session("Bench", [session([10,10,10]), session([10,10,10], date="2026-01-08")], cfg)
    assert result.recommended_weight == 102.5


def test_weight_change_does_not_create_fractional_increment():
    cfg = ExerciseConfig(9, 10, 3, 2.5, min_history_sessions=2, max_weight_change_fraction=.05)
    rows = [session([10,10,10],49.5), session([10,10,10],49.5,"2026-01-08")]
    result = recommend_next_session("Bench", rows, cfg)
    assert result.action == "review"
    assert "increment exceeds" in result.reason


def test_inconsistent_set_numbers_are_not_silently_used(config):
    broken = session([10, 10, 10]); broken.loc[2, "Set_Number"] = 4
    broken.attrs.update(date=pd.Timestamp("2026-01-08"), workout_id="broken")
    result = recommend_next_session("Bench", [session([10,10,10]), broken], config)
    assert result.action == "review"
    assert "numbering" in result.reason


def test_fractional_repetitions_require_review(config):
    invalid = session([10, 9.5, 9], date="2026-01-08")
    result = recommend_next_session("Bench", [session([10,10,10]), invalid], config)
    assert result.action == "review"
    assert "whole numbers" in result.reason
