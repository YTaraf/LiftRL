"""Train and compare Q-learning and simple policies in the assumed simulator."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from liftrl.rl.environment import ACTION_NAMES, ExerciseProgressionEnv, SimulatorConfig, baseline_action
from liftrl.rl.q_learning import QLearningAgent


def train_policy(exercise, config, sessions, support, simulator=None, episodes=500, seed=0):
    """Train one exercise-specific Q table using simulator-generated episodes.

    Args:
        exercise: Exercise name used to build the environment.
        config: Its active progression configuration.
        sessions: Valid observed sessions used only as episode starting states.
        support: Minimum and maximum historical loads in the stored convention.
        simulator: Explicit transition and reward assumptions.
        episodes: Number of finite simulated episodes to train.
        seed: Random seed for reproducible starting states, noise, and actions.

    Returns:
        The trained agent and episode-level simulated reward/coverage logs.
    """
    env = ExerciseProgressionEnv(exercise, config, sessions, support, simulator, seed)
    agent = QLearningAgent(seed=seed)
    history = []
    for _ in range(episodes):
        state, _ = env.reset()
        rewards = 0.0
        for _ in range(env.simulator.max_sessions):
            valid = [a for a in range(3) if env.valid_action(a)] or [1]
            action = agent.act(state, valid)
            next_state, reward, done, _ = env.step(action)
            next_valid = [a for a in range(3) if env.valid_action(a)]
            agent.update(state, action, reward, next_state, done, next_valid)
            state, rewards = next_state, rewards + reward
            if done: break
        agent.decay_exploration()
        history.append(
            {
                "reward": rewards,
                "epsilon": agent.epsilon,
                "q_states": len(agent.q),
                "updates": agent.update_count,
                "visited_state_actions": len(agent.visit_counts),
                "exploration_actions": agent.exploration_actions,
                "exploitation_actions": agent.exploitation_actions,
                "mean_abs_q": (
                    float(np.mean(np.abs(np.concatenate(list(agent.q.values())))))
                    if agent.q
                    else 0.0
                ),
            }
        )
    return agent, history


def evaluate_policies(exercise, config, sessions, support, q_agent, simulator=None, seeds=range(5)):
    """Compare four policies under matched simulated initial states and noise.

    Args:
        exercise: Exercise name used to build the environment.
        config: Its active progression configuration.
        sessions: Observed valid sessions available for episode initialization.
        support: Observed load interval allowed by the simulator.
        q_agent: Trained exercise-specific tabular policy.
        simulator: Explicit transition and reward assumptions.
        seeds: Evaluation seeds shared across policies.

    Returns:
        Episode-level simulated policy outcomes and action/reward summaries.

    Notes:
        Random-action choices use a separate random stream from matched
        transition noise so policy decisions cannot alter simulated disturbances.
    """
    rows = []
    for seed in seeds:
        for policy in ("q_learning", "rule_baseline", "maintain", "random"):
            env = ExerciseProgressionEnv(exercise, config, sessions, support, simulator, seed)
            state, info = env.reset(seed)
            policy_rng = np.random.default_rng(seed + 30_007)
            total = 0.0
            counts = Counter()
            inrange = sets = invalid = 0
            loads = [env.load]
            reward_totals = Counter()
            baseline_candidates = []
            for _ in range(env.simulator.max_sessions):
                valid = [a for a in range(3) if env.valid_action(a)]
                if policy == "q_learning":
                    action = q_agent.act(state, valid or [1], explore=False)
                elif policy == "rule_baseline":
                    candidate = baseline_action(env.reps.tolist(), config)
                    baseline_candidates.append(candidate)
                    if candidate == 2 and baseline_candidates[-2:] == [2, 2]:
                        action = 2
                    elif candidate == 0 and baseline_candidates[-2:] == [0, 0]:
                        action = 0
                    else:
                        action = 1
                elif policy == "maintain":
                    action = 1
                else:
                    action = int(policy_rng.choice(valid)) if valid else 1
                state, reward, done, info = env.step(action)
                total += reward
                counts[info["action"]] += 1
                invalid += int(not info["valid"])
                reward_totals.update(info["reward_components"])
                arr = np.array(info["reps"])
                inrange += int(
                    (
                        (arr >= config.target_min_reps)
                        & (arr <= min(config.target_max_reps, 10))
                    ).sum()
                )
                sets += len(arr)
                loads.append(info["load"])
                if done: break
            rows.append(
                {
                    "exercise": exercise,
                    "seed": seed,
                    "policy": policy,
                    "cumulative_reward": total,
                    "rep_range_rate": inrange / sets if sets else 0,
                    "invalid_actions": invalid,
                    "load_changes": sum(
                        a != b for a, b in zip(loads, loads[1:])
                    ),
                    "load_range": max(loads) - min(loads),
                    "actions": dict(counts),
                    "reward_components": dict(reward_totals),
                    "simulated": True,
                    "matched_initial_and_transition_seeds": True,
                }
            )
    return pd.DataFrame(rows)


def run_experiment(session_map, configs, episodes=500, seeds=range(5), simulator=None):
    """Train and evaluate one Q policy per eligible configured exercise.

    Args:
        session_map: Exercise names mapped to valid observed starting sessions.
        configs: Exercise-specific configs plus the ``"*"`` default.
        episodes: Training episodes per eligible exercise.
        seeds: Evaluation seeds used for each policy.
        simulator: Shared transition/reward assumptions for all comparisons.

    Returns:
        Exercise-specific agents, episode-level policy results, and training logs.
        All transitions and rewards in these outputs are simulated.
    """
    all_rows = []
    training = []
    agents = {}
    for exercise, sessions in session_map.items():
        config = configs.get(exercise, configs.get("*"))
        if config is None or len(sessions) < config.min_history_sessions:
            continue
        weights = np.concatenate([s.Weight.to_numpy(float) for s in sessions])
        support = (float(weights.min()), float(weights.max()))
        agent, rewards = train_policy(
            exercise, config, sessions, support, simulator, episodes, seed=17
        )
        agents[exercise] = agent
        training.extend(
            {
                "exercise": exercise,
                "episode": i + 1,
                **value,
                "simulated": True,
            }
            for i, value in enumerate(rewards)
        )
        all_rows.append(
            evaluate_policies(exercise, config, sessions, support, agent, simulator, seeds)
        )
    return (
        agents,
        pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame(),
        pd.DataFrame(training),
    )
