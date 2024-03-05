"""
Check that TD3 and PPO actually learn, without AirSim.

The navigation environment needs a simulator, but the algorithms do not. This
trains both agents on a trivial but real control problem so that the update
rules are exercised end to end:

    target: drive a 6-D state towards the origin
    reward: -||state||

A working agent should raise the mean return over training. The thresholds are
deliberately loose - this proves the code learns, it does not claim the paper's
numbers.

    python tests/test_learning.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from uav_navigation.algorithms.ppo_agent import PPOAgent  # noqa: E402
from uav_navigation.algorithms.td3_agent import TD3Agent  # noqa: E402

STATE_DIM = 6
ACTION_DIM = 3


def episode_td3(agent, episodes=6, steps=40, train=True):
    """Roll out the TD3 policy; the state shrinks when the action opposes it."""
    total = 0.0
    for _ in range(episodes):
        state = np.random.uniform(-1, 1, STATE_DIM).astype(np.float32)
        ep = 0.0
        for _ in range(steps):
            action = agent.select_action(state, training=train)
            next_state = np.clip(state + 0.05 * action[:STATE_DIM % ACTION_DIM + 1].mean() * np.sign(-state),
                                 -2, 2).astype(np.float32)
            reward = -float(np.linalg.norm(next_state))
            if train:
                agent.remember(state, action, reward, next_state, False)
                agent.train()
            state = next_state
            ep += reward
        total += ep
    return total / episodes


def episode_ppo(agent, episodes=3, steps=256, train=True):
    """
    Roll out the PPO policy for `steps` transitions, then update once.

    PPO is an on-policy method: a rollout has to be long enough to fill the
    buffer before the advantage estimates mean anything. Short rollouts (64
    steps) are dominated by noise and make the policy look like it is
    degrading when it is not.
    """
    total = 0.0
    for _ in range(episodes):
        state = np.random.uniform(-1, 1, STATE_DIM).astype(np.float32)
        ep = 0.0
        last_value = 0.0
        for _ in range(steps):
            action, log_prob, value = agent.select_action(state)
            next_state = np.clip(state - 0.08 * np.tanh(action).mean() * np.sign(state),
                                 -2, 2).astype(np.float32)
            reward = -float(np.linalg.norm(next_state))
            if train:
                agent.remember(state, action, reward, value, log_prob, False)
            state = next_state
            last_value = value
            ep += reward
        if train:
            agent.train(last_value=last_value)
        total += ep
    return total / episodes


def main():
    results = []

    def check(ok, label):
        results.append(bool(ok))
        print(("PASS  " if ok else "FAIL  ") + label)

    # ------------------------------------------------------------------ TD3
    print("TD3")
    td3 = TD3Agent(state_dim=STATE_DIM, action_dim=ACTION_DIM)
    # warm the buffer so train() has a full batch
    for _ in range(200):
        s = np.random.uniform(-1, 1, STATE_DIM).astype(np.float32)
        a = td3.select_action(s)
        td3.remember(s, a, -1.0, np.random.uniform(-1, 1, STATE_DIM).astype(np.float32), False)

    before = episode_td3(td3, train=False)
    for _ in range(60):
        episode_td3(td3, episodes=1, train=True)
    after = episode_td3(td3, train=False)

    print("     return before=%8.2f  after=%8.2f" % (before, after))
    check(np.isfinite(before) and np.isfinite(after), "TD3 returns finite returns")
    check(after > before, "TD3 return improves with training")
    check(td3.total_it > 0, "TD3 performed %d updates" % td3.total_it)

    # ------------------------------------------------------------------ PPO
    print("\nPPO")
    ppo = PPOAgent(state_dim=STATE_DIM, action_dim=ACTION_DIM)
    before = episode_ppo(ppo, train=False)
    for _ in range(14):
        episode_ppo(ppo, episodes=1, train=True)
    after = episode_ppo(ppo, train=False)

    print("     return before=%8.2f  after=%8.2f" % (before, after))
    check(np.isfinite(before) and np.isfinite(after), "PPO returns finite returns")
    check(after > before, "PPO return improves with training")

    # -------------------------------------------------------------- shapes
    act = td3.select_action(np.zeros(STATE_DIM, dtype=np.float32), training=False)
    check(act.shape == (ACTION_DIM,), "TD3 action shape is (3,)")
    check(np.all(np.abs(act) <= 1.0), "TD3 action respects max_action")

    action, log_prob, value = ppo.select_action(np.zeros(STATE_DIM, dtype=np.float32))
    check(action.shape == (ACTION_DIM,), "PPO action shape is (3,)")
    check(np.isfinite(log_prob) and np.isfinite(value), "PPO returns finite log_prob and value")

    passed = sum(results)
    print("\n%d/%d checks passed" % (passed, len(results)))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
