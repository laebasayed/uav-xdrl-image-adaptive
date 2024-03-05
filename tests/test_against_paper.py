"""
Check the code against the SCES 2024 publication.

Every assertion below cites the table in the paper it comes from. Run with:

    python tests/test_against_paper.py

No AirSim is needed: this only checks the constants, the archive, the reward
and the perception module.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = os.path.join(ROOT, "uav_navigation")
sys.path.insert(0, ROOT)

import numpy as np

import uav_navigation.thesis_constants as tc
from uav_navigation.perception import ImageAdaptiveModule, CNNPP


results = []


def check(ok, label):
    results.append((bool(ok), label))
    print(("PASS  " if ok else "FAIL  ") + label)


def main():
    # ---------------------------------------------------------------- Table I
    # "PARAMETERS FOR THE SIMULATION ENVIRONMENT"
    print("\nTable I - simulation environment")
    sim = tc.SIMULATION_PARAMETERS
    for name, expected in [
        ("time_step", 0.1),
        ("max_acceleration_horizontal", 2.0),
        ("max_velocity_horizontal", 5.0),
        ("min_velocity_horizontal", 0.5),
        ("max_velocity_vertical", 2.0),
        ("max_yaw_rate", 50.0),
        ("crash_distance", 2.0),
        ("accept_radius", 2.0),
    ]:
        check(sim[name] == expected, "%s = %s" % (name, expected))

    # --------------------------------------------------------------- Table II
    # "HYPERPARAMETERS FOR THE DRL ALGORITHMS"
    print("\nTable II - DRL hyperparameters")
    hyp = tc.DRL_HYPERPARAMETERS
    for name, expected in [
        ("gamma", 0.99),
        ("learning_rate", 1e-3),
        ("learning_starts", 1000),
        ("buffer_size", 50000),
        ("batch_size", 128),
        ("train_frequency", 100),
        ("gradient_steps", 200),
        ("action_noise_sigma", 0.1),
    ]:
        check(hyp[name] == expected, "%s = %s" % (name, expected))

    # ---------------------------------------------------------------- Table V
    # "FEATURE CONTRIBUTION FOR STATE-ACTION PAIRS"
    print("\nTable V - state/action correlation")
    corr = tc.STATE_ACTION_CORRELATION
    check(corr["velocity_xy"] == ["angular_velocity_yawrate", "linear_velocity_xy"],
          "velocity_xy <- angular velocity, linear velocity in XY")
    check(corr["velocity_z"] == ["relative_z_pose", "relative_yaw", "linear_velocity_z"],
          "velocity_z <- vertical distance, relative yaw, linear velocity in Z")
    check(corr["yaw_rate"] == ["linear_velocity_z", "relative_z_pose",
                               "angular_velocity_yawrate"],
          "yaw_rate <- linear velocity in Z, vertical distance, angular velocity")

    # ------------------------------------------------------- state and action
    print("\nState and action")
    check(len(tc.STATE_NAMES) == 6, "six state features")
    check(len(tc.ACTION_NAMES) == 3, "three action features")
    check(set(corr) == set(tc.ACTION_NAMES), "action names match Table V")
    used = set(f for names in corr.values() for f in names)
    check(used <= set(tc.STATE_NAMES), "Table V features are all valid state names")

    # ------------------------------------------------------ reward, Eq. (2)-(8)
    print("\nReward mechanism, Eq. (2)-(8)")
    check(tc.REWARD["reach"] == 10.0, "reach reward +10")
    check(tc.REWARD["crash"] == -20.0, "crash reward -20")
    check(tc.REWARD["outside"] == -10.0, "out-of-bounds reward -10")
    check(all(tc.REWARD[k] == 1.0 for k in
              ("k1_distance", "k2_state", "k3_obstacle", "k4_action")),
          "four reward components present")

    # ------------------------------------------------- image-adaptive module
    print("\nImage-adaptive module")
    check([n for n, _ in ImageAdaptiveModule.FILTER_ORDER] ==
          ["defog", "white_balance", "gamma", "contrast", "tone", "sharpen"],
          "six DIP filters in the order of section 5.3")

    # parameter layout taken from IA-YOLO core/config.py
    from uav_navigation.perception.ia_filters import (
        DefogFilter, WhiteBalanceFilter, GammaFilter,
        ContrastFilter, ToneFilter, SharpenFilter)
    layout = [(DefogFilter, 1), (WhiteBalanceFilter, 3), (GammaFilter, 1),
              (ToneFilter, 8), (ContrastFilter, 1), (SharpenFilter, 1)]
    check(sum(n for _, n in layout) == 15, "filter parameters sum to 15")
    check(all(f.num_parameters == n for f, n in layout),
          "each filter has the IA-YOLO parameter count")

    net = CNNPP()
    convs = [m for m in net.modules() if isinstance(m, __import__("torch").nn.Conv2d)]
    linears = [m for m in net.modules() if isinstance(m, __import__("torch").nn.Linear)]
    check(len(convs) == 5, "five convolutional blocks (section 5.4)")
    check(len(linears) == 2, "two fully-connected layers (section 5.4)")
    check(all(c.kernel_size == (3, 3) and c.stride == (2, 2) for c in convs),
          "3x3 convolutions with stride 2")
    check(linears[-1].out_features == 15, "outputs 15 filter parameters (IA-YOLO layout)")
    check(any(isinstance(m, __import__("torch").nn.LeakyReLU) for m in net.modules()),
          "leaky ReLU activation")

    module = ImageAdaptiveModule()
    foggy = (np.random.RandomState(0).rand(256, 256) * 255).astype(np.uint8)
    clear, params = module.process(foggy, predict=True)
    check(clear.shape == foggy.shape, "pipeline preserves image shape")
    check(params.shape == (15,), "pipeline returns 15 parameters")
    check(not np.array_equal(clear, foggy), "filters change the image")

    # Note: the paper's measured results (Tables III and IV) are not asserted
    # here, and no longer appear in this repository. They belong to the paper.

    # ------------------------------------------------------------------ done
    passed = sum(1 for ok, _ in results if ok)
    total = len(results)
    print("\n%d/%d checks passed" % (passed, total))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
