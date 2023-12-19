"""
Image-adaptive defogging module: CNN-PP + the six IA-YOLO DIP filters.

This is the integration described in the report (Section 5):

    foggy image
        -> CNN-PP      predicts 15 filter parameters from a 256x256 image
        -> DIP filters  Defog, White Balance, Gamma, Contrast, Tone, Sharpen
        -> clear image  (-> depth -> navigation policy)

The filter mathematics and the 15-parameter layout follow the Image-Adaptive
YOLO reference implementation (Liu et al., AAAI 2022,
https://github.com/wenyyu/Image-Adaptive-YOLO, Apache 2.0). Because that code is
TensorFlow 1, it is reimplemented in NumPy in ``ia_filters.py``; the CNN-PP is
plain PyTorch here.

Note on training: upstream trains CNN-PP end-to-end through a detector loss.
That loop is not part of this repository, so the network starts from random
weights. ``load_weights()`` is provided for a trained checkpoint.
"""

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .ia_filters import DIPFilterSet, NUM_PARAMETERS, REPORT_FILTER_ORDER


# ============================================================================
# CNN-PP
# ============================================================================

@dataclass
class CNNPPConfig:
    """CNN parameter predictor configuration (report Section 5.4)."""

    input_channels: int = 1
    input_size: Tuple[int, int] = (256, 256)

    # five convolutional blocks, stride 2
    encoder_channels: List[int] = field(default_factory=lambda: [1, 16, 32, 64, 128, 256])

    # two fully-connected layers: hidden width, then the parameter head
    fc1_units: int = 128

    # 15 parameters, matching IA-YOLO's cfg.num_filter_parameters
    output_params: int = NUM_PARAMETERS


class CNNPP(nn.Module):
    """
    Convolutional parameter predictor.

    Five 3x3 convolutional blocks (stride 2, leaky ReLU), global average
    pooling, then two fully-connected layers producing 15 filter parameters.
    """

    def __init__(self, config: CNNPPConfig = None):
        super(CNNPP, self).__init__()
        config = config or CNNPPConfig()
        self.config = config
        channels = config.encoder_channels

        blocks = []
        for i in range(len(channels) - 1):
            blocks += [
                nn.Conv2d(channels[i], channels[i + 1], kernel_size=3, stride=2, padding=1),
                nn.LeakyReLU(0.01, inplace=True),
            ]
        blocks.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.encoder = nn.Sequential(*blocks)

        self.decoder = nn.Sequential(
            nn.Linear(channels[-1], config.fc1_units),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(config.fc1_units, config.output_params),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """image: [B, 1, 256, 256] -> parameters: [B, 15]"""
        features = self.encoder(image)
        features = features.view(features.size(0), -1)
        return self.decoder(features)


# ============================================================================
# MODULE
# ============================================================================

class ImageAdaptiveModule:
    """
    Full defogging pipeline: CNN-PP parameter prediction + DIP filtering.

    Works on either a single-channel depth image (the navigation case) or an
    RGB image. Images come in as uint8 or float in [0, 255] and come out in the
    same convention.
    """

    # kept for introspection / tests
    FILTER_ORDER = [(f.name, f) for f in REPORT_FILTER_ORDER]

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.cnn_pp = CNNPP().to(device)
        self.cnn_pp.eval()
        self.filters = DIPFilterSet()

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _to_unit(image: np.ndarray) -> np.ndarray:
        """Convert an image to float (H, W, 3) in [0, 1]."""
        arr = np.asarray(image)
        rgb = arr.astype(np.float32)
        peak = 255.0 if rgb.max() > 1.0 else 1.0
        rgb = rgb / peak
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        elif rgb.ndim == 3 and rgb.shape[2] == 1:
            rgb = np.repeat(rgb, 3, axis=2)
        return np.clip(rgb[..., :3], 0.0, 1.0)

    @staticmethod
    def _from_unit(image: np.ndarray, single_channel: bool) -> np.ndarray:
        out = np.clip(image, 0.0, 1.0) * 255.0
        if single_channel:
            out = out[..., 0]
        return out.astype(np.uint8)

    # --------------------------------------------------------------- weights
    def load_weights(self, checkpoint: str):
        """Load trained CNN-PP weights, if a checkpoint is available."""
        state = torch.load(checkpoint, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.cnn_pp.load_state_dict(state)

    # -------------------------------------------------------------- predict
    def predict_parameters(self, image: np.ndarray, image_size: int = 256) -> np.ndarray:
        """Run CNN-PP and return the 15 filter parameters."""
        unit = self._to_unit(image)
        depth = unit.mean(axis=2).astype(np.float32)

        resized = _resize_nearest(depth, image_size, image_size)
        tensor = torch.from_numpy(resized)[None, None, :, :].to(self.device)

        with torch.no_grad():
            raw = self.cnn_pp(tensor)
        return raw.squeeze(0).cpu().numpy().astype(np.float32)

    def apply_filters(self, image: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        """Apply the six DIP filters to the image."""
        arr = np.asarray(image)
        single = (arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1))
        unit = self._to_unit(image)
        filtered = self.filters.apply(unit, parameters)
        return self._from_unit(filtered, single)

    def process(self, image: np.ndarray, predict: bool = True,
                parameters: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Complete pipeline: predict parameters, then filter.

        Returns:
            (clear_image, parameters)
        """
        if parameters is None:
            if not predict:
                parameters = np.zeros(NUM_PARAMETERS, dtype=np.float32)
            else:
                parameters = self.predict_parameters(image)
        return self.apply_filters(image, parameters), np.asarray(parameters)


def _resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Nearest-neighbour resize with NumPy only."""
    src_h, src_w = image.shape
    rows = np.clip((np.arange(height) * (src_h / height)).astype(int), 0, src_h - 1)
    cols = np.clip((np.arange(width) * (src_w / width)).astype(int), 0, src_w - 1)
    return image[rows][:, cols]
