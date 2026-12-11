"""Custom exercise progression environment with explicit simulated transitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from liftrl.models.baseline import ExerciseConfig, _session_decision

ACTION_NAMES = ("decrease", "maintain", "increase")


@dataclass(frozen=True)
class SimulatorConfig:
    """Explicit assumptions that determine simulated transitions and rewards.

    The load-response slope, drift, noise, and reward weights are design inputs;
    none is estimated as a physiological effect from the historical workbook.
    """

    load_sensitivity: float = 0.5  # rep change per configured load increment (assumed)
    noise_sd: float = 0.8  # assumed per-set simulated rep noise; not calibrated
    drift_per_session: float = 0.0  # assumed progression independent of load
    max_sessions: int = 16
    invalid_action_penalty: float = 1.0
    in_range_reward: float = 1.0
    below_target_penalty: float = 0.5
    consistency_bonus: float = 0.25
    load_change_penalty: float = 0.2
    reversal_penalty: float = 0.5
    repeated_maintain_penalty: float = 0.05


class ExerciseProgressionEnv:
    """Finite-horizon, exercise-specific simulated progression environment.

    Args:
        exercise: Exercise name.
        config: Its active exercise configuration.
        initial_sessions: Real valid sessions used only as episode starting states.
        load_support: Allowed observed load interval (min, max) in the stored convention.
        simulator: Explicit transition/reward assumption parameters.
        seed: Reproducible random generator seed.
    """
    def __init__(
        self,
        exercise: str,
        config: ExerciseConfig,
        initial_sessions: list[pd.DataFrame],
        load_support: tuple[float, float],
        simulator: SimulatorConfig | None = None,
        seed: int = 0,
    ):
        """Set exercise configuration, historical starting sessions, constraints, and RNGs.

        Args:
            exercise: Exercise name used for reporting.
            config: Exercise-specific progression targets and load rules.
            initial_sessions: Valid observed sessions used only to initialize episodes.
            load_support: Supported historical load interval in the stored convention.
            simulator: Explicit simulated transition and reward assumptions.
            seed: Seed for initial-state and transition-noise streams.

        Raises:
            ValueError: If no valid starting sessions are supplied.
        """
        if not initial_sessions:
            raise ValueError("At least one valid historical session is required.")
        self.exercise, self.config = exercise, config
        self.initial_sessions = initial_sessions
        self.load_support = load_support
        self.simulator = simulator or SimulatorConfig()
        self.init_rng = np.random.default_rng(seed)
        self.transition_rng = np.random.default_rng(seed + 10_003)
        self.reset()

    def reset(self, seed: int | None = None) -> tuple[tuple, dict]:
        """Initialize an episode from one observed session and return its state.

        Args:
            seed: Optional seed resetting the initial-state and transition streams.

        Returns:
            A discrete starting state and metadata containing starting load,
            initial repetitions, and a simulated-result flag.
        """
        if seed is not None:
            self.init_rng = np.random.default_rng(seed)
            self.transition_rng = np.random.default_rng(seed + 10_003)
        session = self.initial_sessions[int(self.init_rng.integers(len(self.initial_sessions)))]
        self.load = float(session.Weight.median())
        reps = session.sort_values("Set_Number").Reps.astype(int).to_numpy()
        self.reps = reps[-self.config.expected_working_sets:]
        self.recent_mean = float(np.mean(self.reps))
        self.previous_mean = self.recent_mean
        self.previous_direction = 0
        self.maintain_streak = 0
        self.change_streak = 0
        self.elapsed = 0
        self.invalid_actions = 0
        return self.state(), {
            "load": self.load,
            "initial_reps": self.reps.tolist(),
            "simulated": True,
        }

    def state(self) -> tuple:
        """Discretize recent performance, load support, and episode context.

        Returns:
            A hashable tuple of per-set rep bins, recent trend, consistency,
            action history, load-support position, and remaining-horizon bin.
        """
        bins = []
        for rep in self.reps:
            if rep < self.config.target_min_reps:
                bins.append(0)
            elif rep == self.config.target_min_reps:
                bins.append(1)
            elif rep < self.config.target_max_reps:
                bins.append(2)
            else:
                bins.append(3)
        spread = int(np.ptp(self.reps))
        delta = self.recent_mean - self.previous_mean
        trend = -1 if delta < -0.5 else 1 if delta > 0.5 else 0
        width = max(self.load_support[1] - self.load_support[0], self.config.weight_increment)
        load_position = int(np.clip((self.load - self.load_support[0]) / width * 3, 0, 2))
        horizon_bin = min(2, int(3 * self.elapsed / max(self.simulator.max_sessions, 1)))
        return (
            tuple(bins),
            trend,
            int(spread <= 1),
            min(self.maintain_streak, 2),
            int(np.sign(self.previous_direction)),
            load_position,
            horizon_bin,
        )

    def valid_action(self, action: int) -> bool:
        """Check an action against load bounds and observed support.

        Args:
            action: Index for decrease, maintain, or increase.

        Returns:
            Whether the one-increment target load is allowed by configuration
            and falls within the exercise's historical load-support interval.
        """
        if action not in (0, 1, 2):
            return False
        delta = (-1 if action == 0 else 0 if action == 1 else 1) * self.config.weight_increment
        target = self.load + delta
        reference_load = self.load
        if self.config.allow_zero_external_load and self.load == 0:
            reference_load = self.config.weight_increment
        if delta and abs(delta) > reference_load * self.config.max_weight_change_fraction:
            return False
        if target < self.config.min_weight or (
            self.config.max_weight is not None and target > self.config.max_weight
        ):
            return False
        return self.load_support[0] <= target <= self.load_support[1]

    def step(self, action: int) -> tuple[tuple, float, bool, dict]:
        """Apply a load action and simulate one next-session transition.

        Args:
            action: Index for decrease, maintain, or increase.

        Returns:
            Next state, proxy reward, finite-horizon termination flag, and
            details marking reps/reward components as simulated.
        """
        if action not in (0, 1, 2):
            raise ValueError("Action must be 0, 1, or 2.")
        old_load = self.load
        valid = self.valid_action(action)
        if valid:
            self.load += (-1 if action == 0 else 0 if action == 1 else 1) * self.config.weight_increment
            self.load = round(self.load, 4)
        else:
            self.invalid_actions += 1
        # This response model is an explicit counterfactual assumption, never observed data.
        load_steps = (self.load - old_load) / self.config.weight_increment
        prior_reps = self.reps.copy()
        simulated = (
            prior_reps
            - self.simulator.load_sensitivity * load_steps
            + self.simulator.drift_per_session
        )
        simulated = np.rint(
            simulated
            + self.transition_rng.normal(0, self.simulator.noise_sd, len(self.reps))
        ).astype(int)
        self.previous_mean = float(np.mean(prior_reps))
        self.reps = np.clip(simulated, 1, 20)
        self.recent_mean = float(np.mean(self.reps))
        in_range = (self.reps >= self.config.target_min_reps) & (
            self.reps <= min(self.config.target_max_reps, 10)
        )
        range_reward = float(
            self.simulator.in_range_reward * in_range.sum()
            - self.simulator.below_target_penalty
            * np.maximum(self.config.target_min_reps - self.reps, 0).sum()
        )
        consistency_reward = self.simulator.consistency_bonus if in_range.all() and np.ptp(self.reps) <= 1 else 0.0
        change_cost = -self.simulator.load_change_penalty if action != 1 and valid else 0.0
        direction = -1 if action == 0 else 1 if action == 2 else 0
        reversal_cost = (
            -self.simulator.reversal_penalty
            if direction and self.previous_direction and direction != self.previous_direction
            else 0.0
        )
        self.change_streak = self.change_streak + 1 if direction else 0
        self.maintain_streak = self.maintain_streak + 1 if direction == 0 else 0
        maintain_cost = -self.simulator.repeated_maintain_penalty * min(self.maintain_streak, 3)
        invalid_cost = -self.simulator.invalid_action_penalty if not valid else 0.0
        reward = range_reward + consistency_reward + change_cost + reversal_cost + maintain_cost + invalid_cost
        if direction:
            self.previous_direction = direction
        self.elapsed += 1
        done = self.elapsed >= self.simulator.max_sessions
        return self.state(), reward, done, {
            "action": ACTION_NAMES[action] if valid else "review",
            "valid": valid,
            "load": self.load,
            "reps": self.reps.tolist(),
            "simulated": True,
            "reward_components": {
                "rep_range": range_reward,
                "consistency": consistency_reward,
                "change_cost": change_cost,
                "reversal_cost": reversal_cost,
                "repeated_maintain_cost": maintain_cost,
                "invalid_action_cost": invalid_cost,
            },
        }


def baseline_action(reps: list[int], config: ExerciseConfig) -> int:
    """Map one ordered rep sequence to a simulator comparison action.

    Args:
        reps: Repetition outcomes ordered by working set.
        config: Exercise-specific target and set-count rules.

    Returns:
        Decrease, maintain, or increase action index. A one-session review is
        mapped to maintain because this simulation comparator has no review action.
    """
    action, _ = _session_decision(reps, config)
    return {"decrease": 0, "maintain": 1, "increase": 2, "review": 1}[action]
