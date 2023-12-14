"""
NumPy port of the Image-Adaptive YOLO differentiable filters.

The Image-Adaptive YOLO reference implementation (Liu et al., AAAI 2022,
https://github.com/wenyyu/Image-Adaptive-YOLO) expresses its DIP filters as
TensorFlow 1 graph ops. That runtime is not usable in this project, which is
PyTorch + NumPy, so the six filters used by the report are reimplemented here
with the same mathematics and the same parameter layout and ranges taken from
IA-YOLO's ``core/config.py``:

    defog      1 parameter   range (0.1, 1.0)
    wb         3 parameters  log range +/-0.5, mask (0, 1, 1)
    gamma      1 parameter   range (1/3, 3)
    tone       8 parameters  curve steps, range (0.5, 2)
    contrast   1 parameter   tanh, no fixed range
    usm        1 parameter   range (0.0, 5)

Total: 15 parameters, matching ``cfg.num_filter_parameters = 15`` upstream.

Images are float arrays in [0, 1] with shape (H, W, C). The atmospheric light
and dark-channel helpers follow IA-YOLO's ``evaluate.py`` / ``scripts/show_bboxes.py``.
"""

import math

import numpy as np

# ---------------------------------------------------------------------------
# helpers (IA-YOLO: util_filters.py, evaluate.py)
# ---------------------------------------------------------------------------


def tanh_range(left, right, x):
    """IA-YOLO's tanh_range activation: map x into (left, right)."""
    return (np.tanh(x) * 0.5 + 0.5) * (right - left) + left


def rgb2lum(image):
    """Luminance, IA-YOLO weights (util_filters.rgb2lum)."""
    return (0.27 * image[..., 0] + 0.67 * image[..., 1] + 0.06 * image[..., 2])


def lerp(a, b, weight):
    return (1.0 - weight) * a + weight * b


def dark_channel(image):
    """Per-pixel minimum across the three channels."""
    return np.min(image[..., :3], axis=-1)


def atmospheric_light(image, dark, num_pixels=None):
    """Mean of the brightest dark-channel pixels (IA-YOLO AtmLight)."""
    h, w = image.shape[:2]
    size = h * w
    if num_pixels is None:
        num_pixels = int(max(math.floor(size / 1000), 1))

    dark_vec = dark.reshape(size)
    im_vec = image[..., :3].reshape(size, 3)

    indices = np.argsort(dark_vec)[size - num_pixels:]
    return im_vec[indices].mean(axis=0)


def dark_ic_a(image, atmospheric):
    """Dark channel of the image normalised by the atmospheric light."""
    scaled = image[..., :3] / np.maximum(atmospheric, 1e-6)
    return np.min(scaled, axis=-1)


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------


class DefogFilter:
    """
    Haze removal by transmission estimation (IA-YOLO DefogFilter).

    tx = 1 - param * IcA
    J  = (I - A) / max(tx, 0.01) + A
    """

    name = "defog"
    num_parameters = 1
    begin = 0

    @staticmethod
    def process(image, parameter, atmospheric, ic_a):
        strength = float(tanh_range(0.1, 1.0, parameter[0]))
        tx = 1.0 - strength * ic_a
        tx = np.maximum(tx, 0.01)[..., None]

        out = (image[..., :3] - atmospheric) / tx + atmospheric
        return out


class WhiteBalanceFilter:
    """
    Colour-constancy scaling (IA-YOLO ImprovedWhiteBalanceFilter).

    Only the green and blue channels are adjusted (mask 0, 1, 1), then the
    scaling is normalised by the luminance of the scaling vector.
    """

    name = "white_balance"
    num_parameters = 3
    begin = 1

    @staticmethod
    def process(image, parameter, atmospheric=None, ic_a=None):
        mask = np.array([0.0, 1.0, 1.0], dtype=np.float32)
        raw = np.asarray(parameter[:3], dtype=np.float32) * mask

        scaling = np.exp(tanh_range(-0.5, 0.5, raw))
        norm = 1e-5 + 0.27 * scaling[0] + 0.67 * scaling[1] + 0.06 * scaling[2]
        scaling = scaling / norm

        return image[..., :3] * scaling


class GammaFilter:
    """Gamma correction (IA-YOLO GammaFilter): I ** gamma."""

    name = "gamma"
    num_parameters = 1
    begin = 4

    @staticmethod
    def process(image, parameter, atmospheric=None, ic_a=None):
        log_range = math.log(3.0)
        gamma = float(np.exp(tanh_range(-log_range, log_range, parameter[0])))
        return np.power(np.maximum(image[..., :3], 1e-4), gamma)


class ContrastFilter:
    """
    S-curve contrast adjustment (IA-YOLO ContrastFilter).

    contrast_lum = -cos(pi * luminance) * 0.5 + 0.5
    J = lerp(I, I / luminance * contrast_lum, tanh(param))
    """

    name = "contrast"
    num_parameters = 1
    begin = 13

    @staticmethod
    def process(image, parameter, atmospheric=None, ic_a=None):
        rgb = image[..., :3]
        luminance = np.clip(rgb2lum(rgb), 0.0, 1.0)

        contrast_lum = -np.cos(math.pi * luminance) * 0.5 + 0.5
        contrast_image = rgb / (luminance[..., None] + 1e-6) * contrast_lum[..., None]

        weight = float(np.tanh(parameter[0]))
        return lerp(rgb, contrast_image, weight)


class ToneFilter:
    """
    Piecewise-linear tone curve (IA-YOLO ToneFilter).

    Eight curve values are normalised to sum to one and applied over eight
    equal intensity bands.
    """

    name = "tone"
    num_parameters = 8
    begin = 5
    curve_steps = 8

    @staticmethod
    def process(image, parameter, atmospheric=None, ic_a=None):
        rgb = image[..., :3]

        curve = tanh_range(0.5, 2.0, np.asarray(parameter[:8], dtype=np.float32))
        curve_sum = float(curve.sum()) + 1e-30

        total = np.zeros_like(rgb)
        for step in range(ToneFilter.curve_steps):
            band = np.clip(rgb - 1.0 * step / ToneFilter.curve_steps,
                           0.0, 1.0 / ToneFilter.curve_steps)
            total += band * curve[step]

        total *= ToneFilter.curve_steps / curve_sum
        return total


class SharpenFilter:
    """
    Unsharp masking (IA-YOLO UsmFilter).

    A 25x25 Gaussian (sigma 5) is used as the low-pass term and the parameter
    controls how much of the high-pass detail is added back.
    """

    name = "sharpen"
    num_parameters = 1
    begin = 14

    @staticmethod
    def _gaussian_kernel(sigma=5.0, radius=12):
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        k = np.exp(-0.5 * np.square(x / sigma))
        k = k / k.sum()
        return np.outer(k, k).astype(np.float32)

    @staticmethod
    def process(image, parameter, atmospheric=None, ic_a=None):
        amount = float(tanh_range(0.0, 5.0, parameter[0]))
        rgb = image[..., :3]

        kernel = SharpenFilter._gaussian_kernel()
        pad = (kernel.shape[0] - 1) // 2
        padded = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

        h, w = rgb.shape[:2]
        blurred = np.zeros_like(rgb)
        for c in range(3):
            acc = np.zeros((h, w), dtype=np.float32)
            for dy in range(kernel.shape[0]):
                for dx in range(kernel.shape[1]):
                    acc += kernel[dy, dx] * padded[dy:dy + h, dx:dx + w, c]
            blurred[..., c] = acc

        return (rgb - blurred) * amount + rgb


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------

# Order used by the report (Section 5.3): Defog, WB, Gamma, Contrast, Tone, Sharpen
REPORT_FILTER_ORDER = [
    DefogFilter,
    WhiteBalanceFilter,
    GammaFilter,
    ContrastFilter,
    ToneFilter,
    SharpenFilter,
]

NUM_PARAMETERS = 15


class DIPFilterSet:
    """Apply the six IA-YOLO filters in the order given by the report."""

    def __init__(self, order=None):
        self.order = list(order or REPORT_FILTER_ORDER)

    def apply(self, image, parameters):
        """
        Args:
            image: float array (H, W, 3) in [0, 1]
            parameters: 15 predicted parameters

        Returns:
            filtered image, same shape
        """
        parameters = np.asarray(parameters, dtype=np.float32).ravel()
        rgb = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        rgb = rgb[..., :3]

        # atmospheric light and transmission map are computed once per image
        dark = dark_channel(rgb)
        atmospheric = atmospheric_light(rgb, dark)
        ic_a = dark_ic_a(rgb, atmospheric)

        for FilterClass in self.order:
            begin = FilterClass.begin
            params = parameters[begin:begin + FilterClass.num_parameters]
            rgb = FilterClass.process(rgb, params, atmospheric, ic_a)
            rgb = np.clip(rgb, 0.0, 1.0)

        return rgb
