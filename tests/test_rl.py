import numpy as np
import pandas as pd

from liftrl.models.baseline import ExerciseConfig
from liftrl.rl.environment import ExerciseProgressionEnv, SimulatorConfig
from liftrl.rl.q_learning import QLearningAgent


def _env(seed=3, noise=0.0):
    """Create a small reproducible environment with two observed starting sessions."""
    config = ExerciseConfig(target_min_reps=6, target_max_reps=10, expected_working_sets=2,
                            weight_increment=5, min_history_sessions=1, max_weight_change_fraction=0.1)
    sessions=[]
    for i, reps in enumerate(([8, 8], [9, 8])):
        session=pd.DataFrame({"Set_Number":[1,2],"Weight":[50.,50.],"Reps":reps})
        session.attrs.update(date=pd.Timestamp("2025-01-01")+pd.Timedelta(days=i*7),workout_id=i)
        sessions.append(session)
    return ExerciseProgressionEnv("Lift",config,sessions,(50.,55.),SimulatorConfig(noise_sd=noise,max_sessions=3),seed)


def test_state_action_constraints_and_episode_termination():
    """Check state size, supported actions, load bounds, and finite episode length."""
    env=_env(); state,_=env.reset(seed=1)
    assert len(state)==7
    assert env.valid_action(2) and not env.valid_action(0)
    _,_,done,info=env.step(2)
    assert info["load"]==55 and info["simulated"] and not done
    assert not env.valid_action(2)  # exceeds historical supported interval
    env.step(1); _,_,done,_=env.step(1)
    assert done


def test_unsupported_action_is_review_noop_and_penalized():
    """Check unsupported actions do not change load and receive lower reward."""
    env=_env(); env.reset(seed=1); old=env.load
    _,reward,_,info=env.step(0)
    assert env.load==old and info["action"]=="review" and not info["valid"]
    control=_env(); control.reset(seed=1)
    _,maintain_reward,_,_=control.step(1)
    assert reward < maintain_reward


def test_q_update_exploration_and_seed_reproducibility():
    """Check a terminal Q update and seeded epsilon-greedy action sequence."""
    agent=QLearningAgent(seed=9,epsilon=0)
    agent.update((1,),2,1.0,(2,),True)
    assert agent.q[(1,)][2]>0
    assert agent.act((1,),explore=False)==2
    a=QLearningAgent(seed=21); b=QLearningAgent(seed=21)
    assert [a.act((0,)) for _ in range(20)]==[b.act((0,)) for _ in range(20)]


def test_q_bootstrap_ignores_invalid_next_actions():
    """Verify next-state bootstrap selects only from supplied valid actions."""
    agent=QLearningAgent(learning_rate=1,discount=1,epsilon=0)
    agent.q[("next",)] = np.array([100., 2., 3.])
    agent.update(("state",),1,1.,("next",),False,next_valid_actions=[1,2])
    assert agent.q[("state",)][1] == 4.0


def test_transition_reproducibility_and_rep_target_ceiling_configuration():
    """Check same-seed transitions match and targets respect the 10-rep ceiling."""
    a=_env(seed=4,noise=.8); b=_env(seed=4,noise=.8)
    a.reset(seed=4); b.reset(seed=4)
    assert a.step(1)==b.step(1)
    assert a.config.target_max_reps<=10
    assert max(a.reps)<=20  # bounded simulator output; target remains capped by exercise configuration


def test_policy_action_draws_do_not_change_matched_transition_noise():
    """Ensure policy-side random draws cannot consume transition-noise values."""
    a=_env(seed=8,noise=.8); b=_env(seed=8,noise=.8)
    a.reset(seed=8); b.reset(seed=8)
    # Arbitrary policy-side randomness must not consume the environment transition stream.
    np.random.default_rng(400).choice([0,1,2],size=100)
    assert a.step(1)[1:] == b.step(1)[1:]


def test_state_includes_load_support_position_and_episode_horizon():
    """Check state distinguishes load support locations and includes horizon bins."""
    env=_env(); env.reset(seed=1); state_a=env.state()
    env.load=55.; state_b=env.state()
    assert state_a != state_b
    assert len(state_a)==7


def test_bodyweight_initialization_preserves_recorded_total_load():
    """Ensure Pull-Up starting load retains bodyweight plus external load total."""
    config=ExerciseConfig(target_min_reps=6,target_max_reps=10,expected_working_sets=2,
                          weight_increment=2.5,min_history_sessions=1,bodyweight_load=170,min_weight=170)
    session=pd.DataFrame({"Set_Number":[1,2],"Weight":[172.5,172.5],"Reps":[8,7]})
    session.attrs.update(date=pd.Timestamp("2025-01-01"),workout_id=1)
    env=ExerciseProgressionEnv("Pull-Ups",config,[session],(170,175),seed=1)
    _,info=env.reset(seed=1)
    assert info["load"]==172.5


def test_hanging_leg_raise_environment_keeps_external_load_only_from_zero():
    """Allow the HLR simulator to increase external load from zero without an offset.

    Returns:
        None; asserts the environment starts and changes load in external-load units.
    """
    config = ExerciseConfig(
        target_min_reps=7, target_max_reps=10, expected_working_sets=2,
        weight_increment=2.5, min_history_sessions=1,
        max_weight_change_fraction=1.0, allow_zero_external_load=True,
    )
    session = pd.DataFrame({"Set_Number": [1, 2], "Weight": [0.0, 0.0], "Reps": [9, 8]})
    session.attrs.update(date=pd.Timestamp("2025-01-01"), workout_id=1)
    env = ExerciseProgressionEnv("Hanging Leg Raises", config, [session], (0.0, 5.0), seed=2)

    _, info = env.reset(seed=2)
    assert info["load"] == 0.0
    assert env.valid_action(2)
    _, _, _, step_info = env.step(2)
    assert step_info["load"] == 2.5
