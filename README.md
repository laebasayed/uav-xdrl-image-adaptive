# UAV Navigation with Explainable Deep Reinforcement Learning in Fog

Code for a B.Tech final-year project on autonomous drone navigation: a deep
reinforcement learning policy flies a quadrotor through a cluttered 3D
environment using depth images, an image-adaptive defogging front-end is placed
in front of the policy to handle reduced visibility, and the trained agent is
made interpretable with SHAP and LIME.

| | |
| --- | --- |
| **Authors** | Laeba Jeelani Sayed, Pawan Kumar Souripalli |
| **Supervisor** | Dr. Shital S. Chiddarwar |
| **Institution** | Visvesvaraya National Institute of Technology, Nagpur |
| **Year** | 2023–2024 |

## Publications

The method, experiments and measured results are reported in two papers:

**[1] SCES 2024** — IEEE Students Conference on Engineering and Systems, Prayagraj, India

> L. J. Sayed, P. K. Souripalli and S. S. Chiddarwar,
> *"Autonomous Navigation of Drones Using Explainable Deep Reinforcement Learning in
> Foggy Environment"*, 2024 IEEE Students Conference on Engineering and Systems (SCES).
> DOI: [10.1109/SCES61914.2024.10652534](https://doi.org/10.1109/SCES61914.2024.10652534)
> · [IEEE Xplore](https://ieeexplore.ieee.org/document/10652534)

**[2] WMSCI 2024** — World Multi-Conference on Systemics, Cybernetics and Informatics

> L. J. Sayed, P. K. Souripalli and S. S. Chiddarwar,
> *"Autonomous Navigation of Drones Using Explainable Deep Reinforcement Learning in
> Complex (Foggy) Environment"*, Proceedings of the 28th World Multi-Conference on
> Systemics, Cybernetics and Informatics (WMSCI 2024).
> DOI: [10.54808/WMSCI2024.01.44](https://doi.org/10.54808/WMSCI2024.01.44)
> · [IIIS proceedings](https://www.iiis.org/DOI2024/SA031PL/)

**The results are in those papers.** This repository holds the implementation, not a
reproduction of the published outcomes.

## What is here

| Path | Contents |
| --- | --- |
| `uav_navigation/environment/` | AirSim client, Gym-style environment, state extraction, simulator settings |
| `uav_navigation/perception/` | Image-adaptive defogging: CNN-PP and six differentiable filters |
| `uav_navigation/algorithms/` | TD3 and PPO |
| `uav_navigation/scripts/` | Training, evaluation, LIME/SHAP analyses, a headless defogging demo |
| `tests/` | Configuration checks, an AirSim-free integration test, and a learning test |
| `results/` | Figures produced by the headless demo |

## Running it

The full system needs **AirSim over Unreal Engine**, which is Windows-only, so the
navigation loop is run on a simulation machine. What can be exercised anywhere is
everything on either side of the simulator:

```bash
pip install -r requirements.txt

python uav_navigation/scripts/demo_defogging.py   # perception pipeline, writes results/
python tests/test_against_paper.py                # configuration matches the paper
python tests/test_integration_stub.py             # perception -> state, client stubbed
python tests/test_learning.py                     # TD3 and PPO train on a toy task
```

`test_learning.py` runs both algorithms on a small control problem and checks the return
improves over training — this exercises the update rules without a simulator.

On the simulation machine:

```bash
python uav_navigation/scripts/train.py --algorithm td3 --episodes 2400 --fog progressive
python uav_navigation/scripts/evaluate.py --model <checkpoint> --fog 0.4 --episodes 100
```

## Status and scope

This is a **reconstruction** of the implementation written from the paper's method
description. It is not the training code that produced the published results, and those
checkpoints are not included; the original experiments used stable-baselines3.

Consequently:

- **Training is not reproduced here.** Running `train.py` needs AirSim, and no trained
  weights are shipped.
- **The CNN-PP is untrained.** Its end-to-end training loop (through a detection loss, as
  in Image-Adaptive YOLO) is not part of this repository. The defogging demonstration in
  `results/` therefore shows the pipeline working, not a trained defogging result.
- **The LIME and SHAP scripts need recorded rollouts** (`states.npy`, `actions.npy`) that
  are not included.

## Prior work

The defogging design follows the Image-Adaptive YOLO formulation:

> W. Liu, G. Ren, R. Yu, S. Guo, J. Zhu and L. Zhang,
> *"Image-Adaptive YOLO for Object Detection in Adverse Weather Conditions"*,
> AAAI Conference on Artificial Intelligence, vol. 36, no. 2, 2022.
> <https://github.com/wenyyu/Image-Adaptive-YOLO> (Apache-2.0)

The filter equations and parameter layout in `uav_navigation/perception/ia_filters.py`
reimplement that work's differentiable filters in NumPy for a PyTorch pipeline; no
upstream source is redistributed verbatim.

## Licence

MIT — see [LICENSE](LICENSE).
