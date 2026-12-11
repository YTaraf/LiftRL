"""Tabular Q-learning with epsilon-greedy exploration."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def _empty_action_values():
    """Create a zero-initialized Q vector for the three progression actions.

    Returns:
        A float array ordered as decrease, maintain, and increase.
    """
    return np.zeros(3, dtype=float)


class QLearningAgent:
    """Reproducible tabular Q learner for discrete environment states/actions."""
    def __init__(
        self,
        n_actions: int = 3,
        learning_rate: float = 0.12,
        discount: float = 0.9,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int = 0,
    ):
        """Initialize Q values, learning parameters, exploration, and a seeded RNG.

        Args:
            n_actions: Number of discrete actions.
            learning_rate: Fraction of each TD error applied to the stored Q value.
            discount: Future reward multiplier.
            epsilon: Initial probability of exploring.
            epsilon_min: Lower bound for exploration probability.
            epsilon_decay: Per-episode multiplier applied to epsilon.
            seed: Random seed for reproducible action choices.
        """
        self.n_actions, self.learning_rate, self.discount = n_actions, learning_rate, discount
        self.epsilon, self.epsilon_min, self.epsilon_decay = epsilon, epsilon_min, epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q = defaultdict(_empty_action_values)
        self.update_count = 0
        self.visit_counts = defaultdict(int)
        self.exploration_actions = 0
        self.exploitation_actions = 0

    def act(self, state: tuple, valid_actions: list[int] | None = None, explore: bool = True) -> int:
        """Choose a valid action by epsilon-greedy exploration or Q value.

        Args:
            state: Discrete state key used to look up action values.
            valid_actions: Optional action indices allowed by the environment.
            explore: Whether to use the current epsilon exploration probability.

        Returns:
            An action index, with random exploration and greedy selection counts updated.
        """
        choices = valid_actions or list(range(self.n_actions))
        if explore and self.rng.random() < self.epsilon:
            self.exploration_actions += 1
            return int(self.rng.choice(choices))
        self.exploitation_actions += 1
        values = self.q[state].copy()
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[choices] = True
        values[~mask] = -np.inf
        return int(np.argmax(values))

    def update(
        self,
        state: tuple,
        action: int,
        reward: float,
        next_state: tuple,
        done: bool,
        next_valid_actions: list[int] | None = None,
    ) -> None:
        """Apply a tabular temporal-difference update to one state-action pair.

        Args:
            state: State before the action.
            action: Selected action index.
            reward: Simulated reward returned by the environment.
            next_state: State after the transition.
            done: Whether the finite episode has ended.
            next_valid_actions: Actions allowed from ``next_state``; when supplied,
                bootstrapping is restricted to this set.

        Returns:
            None. Updates the Q table, visit counts, and total update counter.
        """
        next_values = self.q[next_state]
        if next_valid_actions is not None:
            next_values = next_values[next_valid_actions] if next_valid_actions else np.zeros(1)
        # Terminal transitions have no future value to bootstrap from.
        bootstrap = 0.0 if done else self.discount * float(np.max(next_values))
        target = reward + bootstrap
        delta = target - self.q[state][action]
        self.q[state][action] += self.learning_rate * delta
        self.update_count += 1
        self.visit_counts[(state, action)] += 1

    def decay_exploration(self) -> None:
        """Apply the configured per-episode epsilon decay with a minimum floor.

        Returns:
            None. Updates the agent's exploration probability in place.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
