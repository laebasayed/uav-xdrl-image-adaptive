# Autonomous Navigation of Drones using Explainable Deep Reinforcement Learning in Foggy Environment

**2023–2024** · Deep Reinforcement Learning · AirSim / Unreal Engine · Image adaptation · Explainable AI

B.Tech final-year project, Department of Mechanical Engineering, Visvesvaraya National
Institute of Technology (VNIT), Nagpur.

| | |
| --- | --- |
| **Authors** | Laeba Jeelani Sayed (BT20MEC059), Pawan Kumar Souripalli (BT20MEC103) |
| **Supervisor** | Dr. Shital S. Chiddarwar |
| **Year** | 2023–2024 |
| **Published as** | *Autonomous Navigation of Drones Using Explainable Deep Reinforcement Learning in Foggy Environment*, IEEE Students Conference on Engineering and Systems (SCES), June 2024 |

A drone learns to navigate a cluttered 3D environment on its own, using depth images and
its own kinematic state. Fog is handled by an **image-adaptive defogging module** placed in
front of the navigation policy, and the trained policy is then made interpretable with
**LIME** and **SHAP**.

![Customized landscape environment](figures/fig_4_5_landscape_environment.png)

## Problem

Autonomous flight in complex environments is hard: the drone must avoid obstacles, reach a
goal, and do so with only what it can perceive. Fog makes this worse — visibility drops, the
depth signal degrades, and a policy trained in clear conditions starts crashing.

The project addresses three things:

1. Compare **TD3** and **PPO** for continuous-control drone navigation in a simulated 3D
   environment.
2. Recover performance in fog by integrating an **image-adaptive defogging** front-end
   (CNN-PP + differentiable image processing) with the learned policy.
3. Open the black box: explain the trained TD3 agent's **state → action** mapping with
   **SHAP** and **LIME**.

## Method overview

![Project methodology](figures/fig_3_1_methodology.png)

## System

The simulation is built on **AirSim** over **Unreal Engine**, with a customized
landscape-mountains environment of 256 × 256 m. Each episode starts the quadrotor at a
random position; the goal is placed at a random bearing roughly 90 m away, and the episode
ends on reaching the goal (within the accept radius), crashing, leaving the workspace, or
running out of steps.

| Simulation parameter | Value |
| --- | --- |
| Time step | 0.1 s |
| Max acceleration, horizontal | 2.0 m/s² |
| Max velocity, horizontal | 5.0 m/s |
| Min velocity, horizontal | 0.5 m/s |
| Max velocity, vertical | 2.0 m/s |
| Max yaw rate | 50 °/s |
| Crash distance | 2 m |
| Accept radius | 2 m |

![AirSim and Unreal Engine connection](figures/fig_4_4_airsim_connection.png)

### State and action

The observation is six-dimensional; the action is three-dimensional and continuous.

| State component | Meaning |
| --- | --- |
| `x`, `y` | Horizontal position |
| `distance` | Distance state — taken from the **defogged depth** image in the code, with a GPS fallback |
| `v_xy` | Horizontal velocity magnitude |
| `v_z` | Vertical velocity |
| `omega` | Yaw rate / angular velocity |

| Action component | Meaning | Range |
| --- | --- | --- |
| `a_forward` | Horizontal velocity command | ±5.0 m/s |
| `a_vertical` | Vertical velocity command | ±2.0 m/s |
| `a_yaw` | Yaw rate command | ±50 °/s |

Each component is normalised to `[-1, 1]` before it reaches the network.

### Reward

The reward combines progress toward the goal, penalisation of the gap between desired and
actual state, obstacle clearance, and control smoothness:

```
R_dist   = d_g(t-1) - d_g(t)                       progress toward the goal
R_state  = |d_xy,desired - d_xy| + |d_z,desired - d_z|
R_obs    = 1 - clip[(d - d_crash) / 5, 0, 1]       clearance from obstacles
R_action = R_velocity + R_yaw_error                smoothness of control

R_t = K1·R_dist + K2·R_state + K3·R_obs + K4·R_action
```

Terminal rewards: **+10** on reaching the goal, **−20** on a crash, **−10** on leaving the
workspace.

The implementation in `code/environment/airsim_env.py` reduces this to a three-term
weighted sum — distance, an attitude/aggressiveness penalty and an action penalty — rather
than the four components above; the weights and terminal values are unchanged.

## Algorithms

TD3 and PPO were both trained on an MLP policy and compared on success rate, crash rate,
mean episode reward and convergence — the selection route is summarised below.

![Algorithm selection](figures/fig_4_1_algorithm_selection.png)

TD3's actor/critic structure, with its target networks and delayed policy updates:

![TD3 networks](figures/fig_4_2_td3_networks.png)

| Evaluation metric | TD3 | PPO |
| --- | --- | --- |
| Mean episode reward | 78 | 72 |
| Crash rate | 16 % | 22 % |
| Convergence time | 2400 episodes | 3300 episodes |
| Success rate | 77 % | 68 % |

TD3 was selected for the rest of the work: faster convergence, fewer crashes, higher
success rate.

| Hyperparameter | Value |
| --- | --- |
| Discount factor γ | 0.99 |
| Learning rate | 1e-3 |
| Learning starts | 1000 |
| Replay buffer | 50 000 |
| Batch size | 128 |
| Train frequency | 100 |
| Gradient steps | 200 |
| Action noise σ | 0.1 |

![DRL framework](figures/fig_4_3_drl_framework.png)

## Image adaptation (defogging)

The image-adaptive module has two parts, following the Image-Adaptive YOLO formulation:

- **CNN-PP** — a convolutional parameter predictor that looks at the downsampled
  (256 × 256) foggy image and predicts the hyperparameters for the filters. Five
  convolutional blocks (3 × 3, stride 2, leaky ReLU) followed by two fully-connected layers.
- **DIP** — six differentiable filters applied in sequence with those predicted
  parameters: **Defog, White Balance, Gamma, Contrast, Tone, Sharpen**.

```
foggy image → CNN-PP (predict parameters) → DIP filters → clear image → depth → policy
```

The clarity of the input is what the agent navigates on: the defogged image is used to
derive the visibility distance that forms part of the state.

| Foggy landscape being processed | CNN-PP architecture |
| --- | --- |
| ![Foggy landscape](figures/fig_5_2_foggy_image_processing.png) | ![CNN-PP](figures/fig_5_3_cnn_pp.png) |

## Explainability

The trained TD3 agent's state→action relationship was analysed with Random-Forest surrogate
models and explained with two model-agnostic methods — **SHAP** (global feature importance)
and **LIME** (local, per-instance contributions). Three actions were studied: forward speed,
vertical speed and yaw rate.

**SHAP** — forward speed (Vxy), vertical speed (Vz), yaw rate:

| Vxy | Vz | Yaw |
| --- | --- | --- |
| ![SHAP Vxy](figures/fig_6_1_shap_vxy.png) | ![SHAP Vz](figures/fig_6_1_shap_vz.png) | ![SHAP Yaw](figures/fig_6_1_shap_yaw.png) |

**LIME** — same three actions:

| Vxy | Vz | Yaw |
| --- | --- | --- |
| ![LIME Vxy](figures/fig_6_1_lime_vxy.png) | ![LIME Vz](figures/fig_6_1_lime_vz.png) | ![LIME Yaw](figures/fig_6_1_lime_yaw.png) |

Main contributors found for each action:

| Action | Dominant state features |
| --- | --- |
| Forward speed (Vxy) | Angular velocity, linear velocity in XY |
| Vertical speed (Vz) | Vertical distance, relative yaw, linear velocity in Z |
| Yaw rate | Linear velocity in Z, vertical distance, angular velocity |

## Results

Four conditions were evaluated: TD3 in the simple environment, TD3 in fog without
adaptation, and TD3 in fog with the image-adaptive module integrated.

| Evaluation metric | Simple environment | Conventional TD3 in fog | Image-adaptive integrated in fog |
| --- | --- | --- | --- |
| Mean episode reward | 78 | 42 | 64 |
| Crash rate | 16 % | 38 % | 24 % |
| Success rate | 77 % | 44 % | 62 % |

Integrating the defogging module raised the success rate in 40 % fog from 44 % to 62 %,
cut the crash rate from 38 % to 24 %, and increased mean episode reward from 42 to 64 —
recovering most of the performance lost to fog.

| Reward per episode | Cumulative reward | Drone trajectory |
| --- | --- | --- |
| ![Reward per episode](figures/fig_4_6a_reward_per_episode.png) | ![Cumulative reward](figures/fig_4_6b_cumulative_reward.png) | ![Trajectory](figures/fig_4_8_drone_trajectory.png) |

![Yaw rate](figures/fig_4_7_yaw_rate.png)

## Repository layout

| Path | Contents |
| --- | --- |
| `code/environment/` | AirSim client, Gym-style environment, state normalisation, simulation settings |
| `code/perception/` | Image-adaptive defogging: CNN-PP, six DIP filters, the integrated pipeline |
| `code/algorithms/` | TD3 (replay buffer, actor, twin critics, delayed updates) and PPO (rollout buffer, clipped objective) from scratch |
| `code/scripts/` | Training, evaluation, and the LIME / SHAP explainability analyses |
| `code/thesis_constants.py` | State/action dimensions, hyperparameters, environment parameters, reward config |
| `figures/` | Figures reproduced from the project report and the paper |

## Running it

AirSim and Unreal Engine are required, and both run on **Windows only** — the code cannot
be executed headless on Linux.

```bash
pip install torch numpy pandas matplotlib scikit-learn lime shap

# training
python code/scripts/train.py --algorithm td3 --episodes 2400 --fog progressive

# evaluation
python code/scripts/evaluate.py --model <checkpoint> --fog 0.4 --episodes 100
```

AirSim must be running with the customized landscape environment before either script is
started; connection settings live in `code/environment/settings.json`.

## Notes and limitations

- **No trained weights are included.** Checkpoints from the training runs are not part of
  this repository.
- **The code has not been re-run here.** It requires AirSim over Unreal Engine on Windows,
  so it is included as the submitted implementation rather than a reproducible demo.
- The **numbers quoted above are from the project report** (Tables 4.4, 5.1 and 7.1) and the
  SCES 2024 paper. The `THESIS_RESULTS` dictionary inside `code/thesis_constants.py` does
  **not** match those final tables and should not be used as the source of truth.
- Figures marked 4.6, 4.8 and 6.1 are reproduced from the paper, because the corresponding
  figures in the report document are low-resolution placeholders.

## Citation

```
L. J. Sayed, P. K. Souripalli and S. S. Chiddarwar,
"Autonomous Navigation of Drones Using Explainable Deep Reinforcement Learning
in Foggy Environment," 2024 IEEE Students Conference on Engineering and Systems
(SCES), Prayagraj, India, 2024.
```

## License

MIT — see [LICENSE](LICENSE). Code and figures by Laeba Jeelani Sayed and Pawan Kumar
Souripalli; supervised by Dr. Shital S. Chiddarwar, VNIT Nagpur.
