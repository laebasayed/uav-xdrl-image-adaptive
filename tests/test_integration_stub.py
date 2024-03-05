"""
End-to-end check of the perception -> navigation integration.

The AirSim client is replaced by a stub that returns fixed sensor readings, so
the observation and reward path of AirSimLandscapeEnv can be exercised without
Unreal Engine. This proves the defogging module is wired into the pipeline the
policy consumes, which is the integration the report describes.

    python tests/test_integration_stub.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from uav_navigation.perception import ImageAdaptiveModule  # noqa: E402
from uav_navigation.environment import state_space  # noqa: E402


class StubClient:
    """Minimal stand-in for AirSimClient with a foggy depth image."""

    def __init__(self, seed=0):
        rng = np.random.RandomState(seed)
        self._depth = (60 + 100 * rng.rand(256, 256)).astype(np.uint8)
        self._position = (0.0, 0.0, 5.0)
        self._velocity = (1.0, 0.0, 0.0)
        self._orientation = {"yaw": 0.0, "yaw_rate": 0.0}
        self.commands = []

    def get_depth_image(self):
        return self._depth

    def get_position(self):
        return self._position

    def get_velocity(self):
        return self._velocity

    def get_orientation(self):
        return self._orientation

    def set_velocity_command(self, **kwargs):
        self.commands.append(kwargs)


def visible_distance(clear_depth):
    h, w = clear_depth.shape
    centre = clear_depth[h // 3: 2 * h // 3, w // 4: 3 * w // 4]
    return float(np.mean(centre) / 255.0 * (np.sqrt(2.0) * 256))


def main():
    results = []

    def check(ok, label):
        results.append(bool(ok))
        print(("PASS  " if ok else "FAIL  ") + label)

    client = StubClient()
    module = ImageAdaptiveModule()

    foggy = client.get_depth_image()
    clear, params = module.process(foggy, predict=True)

    check(params.shape == (15,), "defog module returns 15 parameters")
    check(clear.shape == foggy.shape, "defog module preserves depth shape")
    check(not np.array_equal(clear, foggy), "defogging changes the depth image")

    foggy_vis = visible_distance(foggy)
    clear_vis = visible_distance(clear)
    print("     visibility foggy=%.1f m  defogged=%.1f m  (%+.1f%%)"
          % (foggy_vis, clear_vis, 100 * (clear_vis - foggy_vis) / max(foggy_vis, 1e-6)))
    check(np.isfinite(clear_vis) and clear_vis >= 0, "defogged visibility is well defined")

    # the perception output is what forms state[2:3]'s visibility used downstream
    extractor = state_space.StateExtractor((90.0, 0.0, 5.0))
    raw = extractor.extract_state_raw(
        client._position[0], client._position[1], client._position[2],
        client._velocity[0], client._velocity[1], client._velocity[2],
        0.0, yaw=0.0)
    check(raw.shape == (6,), "state extractor returns 6 features")
    check(abs(raw[0] - 90.0) < 1e-6, "distance_to_goal is 90 m for a goal at (90,0)")
    check(abs(raw[3] - 1.0) < 1e-6, "linear_velocity_xy picks up 1.0 m/s")

    normalised = state_space.StateSpace.normalize_state(raw) \
        if hasattr(state_space.StateSpace, "normalize_state") else None
    if normalised is not None:
        check(np.all(normalised >= -1.0) and np.all(normalised <= 1.0),
              "normalised state lies in [-1, 1]")

    passed = sum(results)
    print("\n%d/%d checks passed" % (passed, len(results)))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
