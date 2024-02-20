"""
Demonstrate the image-adaptive defogging module without AirSim.

The navigation loop needs AirSim over Unreal Engine, which is Windows-only. The
perception module is independent of the simulator, so it can be run and
inspected anywhere:

    python uav_navigation/scripts/demo_defogging.py

Outputs figures and a results table into results/.

IMPORTANT: the CNN-PP weights are random. Upstream IA-YOLO trains the predictor
end-to-end through a detector loss, and that loop plus its checkpoint are not
part of this repository. So what this shows is that the pipeline is correctly
wired and that each of the six filters behaves as in IA-YOLO - not a trained
defogging result. The measured effect on the visibility signal is reported
honestly, including where it does not improve.
"""

import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from uav_navigation.perception import ImageAdaptiveModule  # noqa: E402
from uav_navigation.perception.ia_filters import (  # noqa: E402
    REPORT_FILTER_ORDER,
    atmospheric_light,
    dark_channel,
    dark_ic_a,
)

RESULTS = os.path.join(ROOT, "results")


def foggy_scene(size=256, density=0.4, seed=7):
    """
    A synthetic depth scene with fog.

    The scene is a ground plane receding to the horizon with two side walls;
    fog is added as a veil that pulls distant surfaces toward a constant grey,
    which is how haze appears in a depth image.
    """
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    depth = 30.0 + 120.0 * (yy / size)
    depth += (xx < size * 0.3) * 70.0
    depth += (xx > size * 0.72) * 60.0
    depth += 6.0 * rng.randn(size, size)

    veil = density * 140.0
    foggy = depth * (1.0 - 0.45 * density) + veil
    return np.clip(foggy, 0, 255).astype(np.uint8)


def visibility(depth):
    """The centre-region visibility the navigation state uses."""
    h, w = depth.shape
    centre = depth[h // 3: 2 * h // 3, w // 4: 3 * w // 4]
    return float(np.mean(centre) / 255.0 * np.sqrt(2.0) * 256.0)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    module = ImageAdaptiveModule()

    foggy = foggy_scene()
    clear, params = module.process(foggy)

    # ---------------------------------------------------------------- figure 1
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].imshow(foggy, cmap="turbo")
    axes[0].set_title("foggy depth (input)", fontsize=10)
    axes[1].imshow(clear, cmap="turbo")
    axes[1].set_title("after CNN-PP + six DIP filters", fontsize=10)
    axes[2].imshow(clear.astype(np.int16) - foggy.astype(np.int16),
                   cmap="seismic", vmin=-100, vmax=100)
    axes[2].set_title("difference", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Image-adaptive defogging (CNN-PP weights untrained)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(RESULTS, "defogging_demo.png"), dpi=140)
    plt.close(fig)

    # ---------------------------------------------------------------- figure 2
    unit = module._to_unit(foggy)
    dark = dark_channel(unit)
    atm = atmospheric_light(unit, dark)
    ic_a = dark_ic_a(unit, atm)
    mid = np.full(15, 0.5, dtype=np.float32)

    stages = [("input", foggy)]
    running = unit
    for FilterClass in REPORT_FILTER_ORDER:
        p = mid[FilterClass.begin:FilterClass.begin + FilterClass.num_parameters]
        running = np.clip(FilterClass.process(running, p, atm, ic_a), 0.0, 1.0)
        stages.append((FilterClass.name, (running * 255).astype(np.uint8)))

    fig, axes = plt.subplots(1, len(stages), figsize=(2.5 * len(stages), 3.2))
    for ax, (name, img) in zip(axes, stages):
        ax.imshow(img, cmap="turbo")
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle("The six filters applied in sequence", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(RESULTS, "defogging_filters.png"), dpi=140)
    plt.close(fig)

    # ---------------------------------------------------------------- figure 3
    densities = [0.0, 0.2, 0.4, 0.6]
    before, after = [], []
    for d in densities:
        img = foggy_scene(density=d)
        out, _ = module.process(img)
        before.append(visibility(img))
        after.append(visibility(out))

    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(densities, before, "o-", label="foggy depth")
    ax.plot(densities, after, "s--", label="defogged")
    ax.set_xlabel("fog density")
    ax.set_ylabel("centre visibility (m)")
    ax.set_title("Visibility signal vs fog density", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "visibility_vs_fog.png"), dpi=140)
    plt.close(fig)

    # ---------------------------------------------------------------- console
    print("CNN-PP parameters (15):")
    print("  " + "  ".join("%6.3f" % v for v in params))
    print()
    print("filter order :", [n for n, _ in module.FILTER_ORDER])
    print("input  mean=%.1f std=%.1f" % (foggy.mean(), foggy.std()))
    print("output mean=%.1f std=%.1f" % (clear.mean(), clear.std()))
    print()
    print("visibility signal vs fog density:")
    for d, b, a in zip(densities, before, after):
        print("  fog=%.1f  foggy=%6.1f m  defogged=%6.1f m  change=%+5.0f%%"
              % (d, b, a, 100 * (a - b) / max(b, 1e-6)))
    print()
    print("Note: the CNN-PP is untrained, so these numbers show that the")
    print("pipeline runs. They are not a defogging result; the measured")
    print("outcomes of the project are in the SCES 2024 paper.")
    print("wrote 3 figures to", os.path.relpath(RESULTS, ROOT))


if __name__ == "__main__":
    main()
