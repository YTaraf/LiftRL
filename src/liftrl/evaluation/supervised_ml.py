"""Leakage-safe supervised rep prediction and conservative load recommendations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from liftrl.evaluation.chronological_split import chronological_split
from liftrl.features.exercise_history import build_exercise_sessions

NUMERIC_FEATURES = [
    "candidate_load", "previous_load", "load_delta", "relative_load_delta",
    "previous_set_reps", "previous_total_reps", "previous_average_reps",
    "recent_rep_trend", "history_sessions", "previous_working_sets",
    "days_since_previous", "session_index", "target_min_reps", "target_max_reps",
    "expected_working_sets", "set_number",
]
CATEGORICAL_FEATURES = ["exercise", "muscle_group"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_examples(frame: pd.DataFrame, configs: dict, minimum_history: int = 3) -> pd.DataFrame:
    """Create one set-level rep target using only earlier exercise sessions.

    Args:
        frame: Prepared set rows; warm-ups and invalid sessions are filtered by session builder.
        configs: Exercise configs, keyed by name, with optional ``*`` fallback.
        minimum_history: Number of past sessions required before emitting examples.

    Returns:
        Rows containing prior-session features, the actually observed reps target,
        and internal workout/date keys used for leakage-safe splitting.
    """
    rows = []
    names = frame["Exercise"].dropna().astype(str).str.strip().unique()
    for name in names:
        config = configs.get(name, configs.get("*"))
        if config is None:
            continue
        sessions, _ = build_exercise_sessions(
            frame,
            name,
            bodyweight_load=float(getattr(config, "bodyweight_load", 0.0)),
            allow_zero_external_load=bool(getattr(config, "allow_zero_external_load", False)),
        )
        prior: list[pd.DataFrame] = []
        for session in sessions:
            if len(prior) >= minimum_history:
                current_loads = session["Weight"].to_numpy(dtype=float)
                prior_loads = np.concatenate([item["Weight"].to_numpy(dtype=float) for item in prior])
                prev = prior[-1]
                prev_reps = prev["Reps"].astype(float).tolist()
                prev_avg = float(np.mean(prev_reps))
                older_avg = float(np.mean(prior[-2]["Reps"])) if len(prior) > 1 else prev_avg
                days = (session.attrs["date"] - prior[-1].attrs["date"]).days
                muscle = session["Muscle_Group"].iloc[0] if "Muscle_Group" in session else "unknown"
                for idx, (weight, reps) in enumerate(zip(current_loads, session["Reps"].astype(float))):
                    same_idx = prev_reps[idx] if idx < len(prev_reps) else np.nan
                    rows.append({
                        "Date": session.attrs["date"], "workout_id": session.attrs["workout_id"],
                        "exercise": name, "muscle_group": str(muscle), "target_reps": float(reps),
                        "candidate_load": weight, "previous_load": float(prev["Weight"].iloc[min(idx, len(prev)-1)]),
                        "load_delta": weight - float(prev["Weight"].iloc[min(idx, len(prev)-1)]),
                        "relative_load_delta": (weight / float(prev["Weight"].iloc[min(idx, len(prev)-1)]) - 1) if float(prev["Weight"].iloc[min(idx, len(prev)-1)]) else np.nan,
                        "previous_set_reps": same_idx, "previous_total_reps": float(sum(prev_reps)),
                        "previous_average_reps": prev_avg, "recent_rep_trend": prev_avg - older_avg,
                        "history_sessions": len(prior), "previous_working_sets": len(prev),
                        "days_since_previous": days, "session_index": len(prior),
                        "target_min_reps": config.target_min_reps, "target_max_reps": config.target_max_reps,
                        "expected_working_sets": config.expected_working_sets,
                        "set_number": float(session["Set_Number"].iloc[idx]),
                    })
            prior.append(session)
    return pd.DataFrame(rows)


def chronological_example_split(examples: pd.DataFrame):
    """Split set examples chronologically without separating a workout date.

    Args:
        examples: Set-level targets with a date column.

    Returns:
        Training, validation, and test DataFrames in chronological order.
    """
    return chronological_split(examples)


def make_models(seed: int = 42, features: list[str] | None = None) -> dict[str, Pipeline]:
    """Build Ridge and Random Forest pipelines for a selected feature set.

    Args:
        seed: Random Forest seed for reproducible fitting.
        features: Optional subset of :data:`FEATURES` to include.

    Returns:
        Pipelines with imputation, encoding/scaling, and estimator steps. The
        preprocessing objects are fitted only when the pipeline is trained.
    """
    features = features or FEATURES
    numeric_columns = [column for column in NUMERIC_FEATURES if column in features]
    categorical_columns = [column for column in CATEGORICAL_FEATURES if column in features]
    transformers = []
    if numeric_columns:
        numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
        transformers.append(("num", numeric, numeric_columns))
    if categorical_columns:
        categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))])
        transformers.append(("cat", categorical, categorical_columns))
    prep = ColumnTransformer(transformers)
    return {
        "ridge": Pipeline([("prep", prep), ("model", Ridge(alpha=10.0))]),
        "random_forest": Pipeline([("prep", prep), ("model", RandomForestRegressor(n_estimators=250, min_samples_leaf=4, max_features=0.8, random_state=seed, n_jobs=-1))]),
    }


def evaluate_feature_ablations(examples: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Compare predeclared feature groups on the same chronological split.

    Args:
        examples: Causal set-level examples from :func:`build_examples`.
        seed: Random Forest seed.

    Returns:
        Validation/test MAE table for Ridge and Forest variants plus persistence.
    """
    train, validation, test = chronological_example_split(examples)
    groups = {
        "full": FEATURES,
        "history_only": ["previous_set_reps", "previous_total_reps", "previous_average_reps", "recent_rep_trend", "history_sessions", "previous_working_sets", "days_since_previous", "session_index", "set_number"],
        "history_and_load": ["candidate_load", "previous_load", "load_delta", "relative_load_delta", "previous_set_reps", "previous_total_reps", "previous_average_reps", "recent_rep_trend", "history_sessions", "previous_working_sets", "days_since_previous", "session_index", "set_number"],
        "without_candidate_load": [feature for feature in FEATURES if feature not in {"candidate_load", "load_delta", "relative_load_delta"}],
    }
    rows = []
    for group_name, features in groups.items():
        for model_name, model in make_models(seed, features).items():
            model.fit(train[features], train.target_reps)
            validation_pred = model.predict(validation[features])
            test_pred = model.predict(test[features])
            rows.append({"feature_group": group_name, "model": model_name,
                         "validation_mae": mean_absolute_error(validation.target_reps, validation_pred),
                         "test_mae": mean_absolute_error(test.target_reps, test_pred),
                         "test_rmse": float(np.sqrt(mean_squared_error(test.target_reps, test_pred))),
                         "test_examples": len(test)})
    persistence = test.previous_set_reps.fillna(test.previous_average_reps).to_numpy()
    rows.append({"feature_group": "persistence", "model": "persistence",
                 "validation_mae": mean_absolute_error(validation.target_reps,
                     validation.previous_set_reps.fillna(validation.previous_average_reps)),
                 "test_mae": mean_absolute_error(test.target_reps, persistence),
                 "test_rmse": float(np.sqrt(mean_squared_error(test.target_reps, persistence))),
                 "test_examples": len(test)})
    return pd.DataFrame(rows)


def evaluate_models(examples: pd.DataFrame, seed: int = 42):
    """Compare both regressors and persistence on one chronological split.

    Args:
        examples: Set-level examples with historical features and observed reps.
        seed: Random Forest seed.

    Returns:
        The selected pipeline refitted on train plus validation, and a report
        containing split sizes/dates, validation selection scores, and test metrics.

    Notes:
        Test outcomes are read only for final evaluation. Validation MAE selects
        the estimator; test data is not used to fit or select it.
    """
    train, validation, test = chronological_example_split(examples)
    models = make_models(seed)
    reports = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train["target_reps"])
        val = model.predict(validation[FEATURES])
        pred = model.predict(test[FEATURES])
        baseline = test["previous_set_reps"].fillna(test["previous_average_reps"]).to_numpy()
        reports[name] = {"validation_mae": mean_absolute_error(validation.target_reps, val),
                         "test_examples": len(test), "test_mae": mean_absolute_error(test.target_reps, pred),
                         "test_rmse": float(np.sqrt(mean_squared_error(test.target_reps, pred))),
                         "baseline_previous_session_mae": mean_absolute_error(test.target_reps, baseline),
                         "by_exercise": _by_exercise(test, pred)}
    selected = min(models, key=lambda key: reports[key]["validation_mae"])
    # Final deployable model refit uses train+validation; test is not used for fitting or selection.
    fitted = make_models(seed)[selected]
    development = pd.concat([train, validation], ignore_index=True)
    fitted.fit(development[FEATURES], development.target_reps)
    dates = {key: [str(part.Date.min()), str(part.Date.max())] for key, part in
             zip(("train", "validation", "test"), (train, validation, test))}
    return fitted, {"selected_model": selected, "models": reports, "split_dates": dates,
                    "split_examples": {"train": len(train), "validation": len(validation), "test": len(test)}}


def _by_exercise(test: pd.DataFrame, predicted: np.ndarray) -> dict:
    """Calculate held-out MAE by exercise for groups with at least five sets.

    Args:
        test: Held-out examples with exercise names and observed rep targets.
        predicted: Model predictions aligned with ``test`` rows.

    Returns:
        Per-exercise example counts and MAE values.
    """
    scored = test[["exercise", "target_reps"]].copy()
    scored["prediction"] = predicted
    return {name: {"n": len(group), "mae": mean_absolute_error(group.target_reps, group.prediction)}
            for name, group in scored.groupby("exercise") if len(group) >= 5}


def recommend_loads(model: Pipeline, latest_sessions: dict[str, list[pd.DataFrame]], configs: dict,
                    max_reps: int = 10, training_examples: pd.DataFrame | None = None,
                    minimum_training_examples: int = 20, max_tree_std: float = 1.0) -> pd.DataFrame:
    """Score adjacent loads and require training support and low forest disagreement.

    Args:
        model: Fitted random forest pipeline.
        latest_sessions: Ordered valid sessions by exercise.
        configs: Exercise-specific configuration.
        max_reps: Hard upper prediction bound.
        training_examples: Development-only examples used for exercise load support ranges.
        minimum_training_examples: Per-exercise example count required for a recommendation.
        max_tree_std: Maximum standard deviation across trees, in predicted reps.

    Returns:
        Exercise recommendations with review flags and evaluated candidate diagnostics.

    Notes:
        This layer checks configuration limits and model support. Its candidate
        scores are counterfactual diagnostics, not validated recommendations.
    """
    results = []
    for name, sessions in latest_sessions.items():
        config = configs.get(name, configs.get("*"))
        if config is None or len(sessions) < config.min_history_sessions:
            results.append({"exercise": name, "action": "review", "reason": "insufficient history"})
            continue
        recent = sessions[-1]
        ex_training = training_examples.loc[training_examples.exercise == name] if training_examples is not None else pd.DataFrame()
        if training_examples is not None and len(ex_training) < minimum_training_examples:
            results.append({"exercise": name, "action": "review", "reason": "insufficient exercise-specific training examples",
                            "training_examples": len(ex_training)})
            continue
        base = float(recent.Weight.median())
        step = float(config.weight_increment)
        candidates = sorted({base-step, base, base+step})
        reference_load = base
        if config.allow_zero_external_load and base == 0:
            reference_load = step
        max_delta = abs(reference_load) * config.max_weight_change_fraction
        candidates = [x for x in candidates if x >= config.min_weight and abs(x-base) <= max_delta + 1e-9]
        # Session weights already use their configured model convention: total resistance
        # for Pull-Ups and recorded external load for Hanging Leg Raises.
        model_previous_load = base
        candidate_model_loads = candidates
        preds = []
        candidate_audit = []
        for candidate, model_load in zip(candidates, candidate_model_loads):
            inputs = []
            prev = sessions[-1]
            for i in range(int(config.expected_working_sets)):
                prev_reps = prev.Reps.astype(float).tolist()
                inputs.append({"candidate_load": model_load, "previous_load": model_previous_load,
                    "load_delta": model_load-model_previous_load,
                    "relative_load_delta": (model_load/model_previous_load-1) if model_previous_load else np.nan,
                    "previous_set_reps": prev_reps[i] if i < len(prev_reps) else np.nan,
                    "previous_total_reps": sum(prev_reps), "previous_average_reps": np.mean(prev_reps),
                    "recent_rep_trend": 0.0, "history_sessions": len(sessions), "previous_working_sets": len(prev),
                    "days_since_previous": 0, "session_index": len(sessions), "target_min_reps": config.target_min_reps,
                    "target_max_reps": min(config.target_max_reps, max_reps), "expected_working_sets": config.expected_working_sets,
                    "set_number": i+1, "exercise": name, "muscle_group": "unknown"})
            input_frame = pd.DataFrame(inputs)[FEATURES]
            predicted = np.clip(model.predict(input_frame), 1, max_reps)
            # Tree-to-tree spread is a rough disagreement diagnostic, not a calibrated interval.
            if hasattr(model.named_steps["model"], "estimators_"):
                transformed = model.named_steps["prep"].transform(input_frame)
                tree_predictions = np.vstack([tree.predict(transformed) for tree in model.named_steps["model"].estimators_])
                uncertainty = np.std(tree_predictions, axis=0)
            else:
                uncertainty = np.full(len(predicted), np.inf)
            supported = True
            if training_examples is not None:
                supported = bool(len(ex_training) and ex_training.candidate_load.min() <= model_load <= ex_training.candidate_load.max())
            candidate_audit.append({"load": candidate, "supported": supported,
                                    "max_tree_std": round(float(uncertainty.max()), 3),
                                    "predicted_set_reps": [round(float(v), 2) for v in predicted]})
            if not supported or uncertainty.max() > max_tree_std:
                continue
            preds.append((candidate, predicted))
        valid = [(load, p) for load, p in preds if np.all((p >= config.target_min_reps) & (p <= min(config.target_max_reps, max_reps)))]
        if not valid:
            results.append({"exercise": name, "action": "review", "reason": "no candidate passes target, training-support, and tree-disagreement checks",
                            "candidate_audit": candidate_audit, "training_examples": len(ex_training) if training_examples is not None else None})
            continue
        # Conservative tie-break: choose the smallest valid load, limiting extrapolation.
        chosen, set_predictions = min(valid, key=lambda item: item[0])
        action = "increase" if chosen > base else "decrease" if chosen < base else "maintain"
        results.append({"exercise": name, "action": action, "current_load": base, "recommended_load": chosen,
                        "predicted_set_reps": [round(float(v), 2) for v in set_predictions], "candidate_audit": candidate_audit,
                        "training_examples": len(ex_training) if training_examples is not None else None,
                        "reason": "all predicted working sets pass target, support, and tree-disagreement checks"})
    return pd.DataFrame(results)
