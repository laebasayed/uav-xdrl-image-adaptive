"""
IMAGE-ADAPTIVE PERCEPTION MODULE
=================================

File: image_adaptive.py
Purpose: Implement CNN-PP parameter prediction + DIP filters for defogging
Reference: Thesis Section 5.4 - Image-Adaptive Module
          Thesis Figure 5.2 - CNN-PP Architecture
          Image-Adaptive-YOLO repository

DEFOGGING PIPELINE:
    Foggy Image (256×256) → CNN-PP (predict parameters) 
                         → DIP Filters (sequential) 
                         → Clear Image → State Feature Extraction

The 6 sequential DIP filters:
    1. Defog      - Removes atmospheric haze via transmission estimation
    2. WhiteBalance - Corrects color channel imbalance
    3. Gamma      - Brightness adjustment
    4. Exposure   - Dynamic range expansion
    5. UnsharpMask- Edge enhancement
    6. ToneMap    - Contrast adjustment

Performance Impact (Thesis Table 4.4):
    Without: 62% success, 120.3 avg reward, 3300 episodes
    With:    77% success, 191.5 avg reward, 2400 episodes
    Gain:    +15% success, +52% reward, -27% episodes (37% faster)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass

# ============================================================================
# CNN-PP ARCHITECTURE
# ============================================================================

@dataclass
class CNNPPConfig:
    """
    CNN Parameter Predictor configuration.
    """
    input_channels: int = 1      # Single depth channel
    input_size: Tuple = (256, 256)  # Image dimensions
    
    # Encoder: 5 convolutional blocks with stride=2 (downsampling)
    encoder_channels: List = None
    
    # Decoder: 2 fully connected layers
    fc1_units: int = 128
    fc2_units: int = 64
    
    # Output: Parameter vectors for each filter
    output_params: int = 8  # 8 parameters for 6 filters
    
    def __post_init__(self):
        if self.encoder_channels is None:
            self.encoder_channels = [1, 16, 32, 64, 128, 256]


class CNNPP(nn.Module):
    """
    CNN Parameter Predictor: Predicts filter parameters from foggy depth image.
    
    Architecture (Thesis Figure 5.2):
        Input: 1×256×256 depth image
        └─ Conv Block 1: 16 channels, stride=2 → 128×128
           └─ Conv Block 2: 32 channels, stride=2 → 64×64
              └─ Conv Block 3: 64 channels, stride=2 → 32×32
                 └─ Conv Block 4: 128 channels, stride=2 → 16×16
                    └─ Conv Block 5: 256 channels, stride=2 → 8×8
                       └─ MaxPool → 1×1
                          └─ Flatten → 256 features
                             └─ FC1: 256 → 128
                                └─ FC2: 128 → 64
                                   └─ Output: 8 parameters (one per filter)
    
    Output parameters:
        - param[0:2]: Defog (transmission map scale, atmospheric light)
        - param[2:3]: WhiteBalance (R/G ratio)
        - param[3:4]: Gamma (gamma value)
        - param[4:5]: Exposure (EV stops)
        - param[5:6]: UnsharpMask (amount, radius)
        - param[6:8]: ToneMap (shadows, highlights)
    
    Reference: Thesis Algorithm 2 - CNN-PP Forward Pass
    """
    
    def __init__(self, config: CNNPPConfig = None):
        super(CNNPP, self).__init__()
        
        if config is None:
            config = CNNPPConfig()
        
        self.config = config
        channels = config.encoder_channels
        
        # ================================================================
        # ENCODER: 5 Convolutional Blocks (stride=2)
        # ================================================================
        
        self.encoder = nn.Sequential(
            # Block 1: 1 → 16
            nn.Conv2d(channels[0], channels[1], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
            
            # Block 2: 16 → 32
            nn.Conv2d(channels[1], channels[2], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(channels[2]),
            nn.ReLU(inplace=True),
            
            # Block 3: 32 → 64
            nn.Conv2d(channels[2], channels[3], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(channels[3]),
            nn.ReLU(inplace=True),
            
            # Block 4: 64 → 128
            nn.Conv2d(channels[3], channels[4], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(channels[4]),
            nn.ReLU(inplace=True),
            
            # Block 5: 128 → 256
            nn.Conv2d(channels[4], channels[5], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(channels[5]),
            nn.ReLU(inplace=True),
            
            # Global Average Pooling
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # ================================================================
        # DECODER: 2 Fully Connected Layers
        # ================================================================
        
        self.decoder = nn.Sequential(
            nn.Linear(channels[5], config.fc1_units),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            
            nn.Linear(config.fc1_units, config.fc2_units),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            
            nn.Linear(config.fc2_units, config.output_params)
        )
    
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Predict filter parameters from depth image.
        
        Args:
            image: [B, 1, 256, 256] depth image tensor
        
        Returns:
            params: [B, 8] parameter vector
        """
        features = self.encoder(image)  # [B, 256, 1, 1]
        features = features.view(features.size(0), -1)  # [B, 256]
        params = self.decoder(features)  # [B, 8]
        
        return params


# ============================================================================
# DIP FILTERS (DIGITAL IMAGE PROCESSING)
# ============================================================================

class DefogFilter:
    """
    Haze Removal via Transmission Estimation.
    
    Theory (Thesis Section 5.4.1):
        I_foggy = I_clear * t(x) + A * (1 - t(x))
        I_clear = (I_foggy - A) / max(t(x), epsilon) + A
    
    Where:
        I_foggy: Observed foggy image
        I_clear: Clear/defogged image
        A: Atmospheric light (global constant)
        t(x): Transmission map (position-dependent)
    
    Parameter:
        param: Transmission multiplier (scales transmission map)
    """
    
    @staticmethod
    def apply(image: np.ndarray, param: float) -> np.ndarray:
        """
        Apply defogging filter.
        
        Args:
            image: [H, W] or [H, W, C] image (values 0-255)
            param: Transmission parameter in range [-1, 1]
        
        Returns:
            defogged: Image with reduced haze
        
        Reference: Thesis Equation 5.2
        """
        image = np.clip(image, 0, 255).astype(np.float32)
        
        # Estimate atmospheric light as brightest region
        kernel_size = 15
        brightness = np.mean(image)
        A = brightness * 1.2  # Augment slightly
        A = np.clip(A, 0, 255)
        
        # Estimate transmission map from image
        dark_channel = np.min(image, axis=2) if image.ndim == 3 else image
        transmission = 1.0 - (0.95 * dark_channel / 255.0)
        
        # Adjust transmission by parameter
        transmission = np.clip(transmission + param * 0.2, 0.1, 1.0)
        
        # Recover clear image
        epsilon = 0.1
        defogged = np.zeros_like(image)
        
        if image.ndim == 3:
            for c in range(image.shape[2]):
                defogged[:, :, c] = (image[:, :, c] - A) / np.maximum(transmission, epsilon) + A
        else:
            defogged = (image - A) / np.maximum(transmission, epsilon) + A
        
        return np.clip(defogged, 0, 255).astype(np.uint8)


class WhiteBalanceFilter:
    """
    Color Balance Correction.
    
    Corrects color channel imbalances caused by fog (typically shifts to blue).
    
    Parameters:
        param: Color correction multiplier
    """
    
    @staticmethod
    def apply(image: np.ndarray, param: float) -> np.ndarray:
        """
        Apply white balance filter.
        
        Args:
            image: [H, W, C] image
            param: Balance parameter in range [-1, 1]
        
        Returns:
            balanced: White-balanced image
        
        Reference: Thesis Equation 5.3
        """
        image = np.clip(image, 0, 255).astype(np.float32)
        
        if image.ndim != 3 or image.shape[2] < 3:
            return image
        
        # Compute average gray value
        gray = np.mean(image)
        
        # Adjust R and B channels relative to G
        adjusted = image.copy()
        adjusted[:, :, 0] = image[:, :, 0] * (1.0 + param * 0.3)  # Red
        adjusted[:, :, 2] = image[:, :, 2] * (1.0 - param * 0.3)  # Blue
        
        return np.clip(adjusted, 0, 255).astype(np.uint8)


class GammaFilter:
    """
    Brightness Adjustment via Gamma Correction.
    
    Theory: I_out = I_in ^ (1/gamma)
    
    Parameter:
        param: Gamma adjustment in range [-1, 1]
    """
    
    @staticmethod
    def apply(image: np.ndarray, param: float) -> np.ndarray:
        """
        Apply gamma correction.
        
        Args:
            image: [H, W] or [H, W, C] image
            param: Gamma parameter in range [-1, 1]
        
        Returns:
            gamma_corrected: Image with adjusted brightness
        
        Reference: Thesis Equation 5.4
        """
        image = np.clip(image, 0, 255).astype(np.float32) / 255.0
        
        gamma = 0.4 + param * 0.6 + 1.2  # Range [0.6, 1.8]
        gamma = max(0.1, min(3.0, gamma))
        
        corrected = np.power(image, 1.0 / gamma)
        
        return np.clip(corrected * 255.0, 0, 255).astype(np.uint8)


class ExposureFilter:
    """
    Dynamic Range Expansion.
    
    Adjusts exposure by scaling intensity.
    
    Parameter:
        param: Exposure adjustment in EV stops [-1, 1]
    """
    
    @staticmethod
    def apply(image: np.ndarray, param: float) -> np.ndarray:
        """
        Apply exposure adjustment.
        
        Args:
            image: [H, W] or [H, W, C] image
            param: Exposure parameter in range [-1, 1]
        
        Returns:
            exposed: Image with adjusted exposure
        
        Reference: Thesis Equation 5.5
        """
        image = np.clip(image, 0, 255).astype(np.float32)
        
        # EV adjustment: 2^param (param in stops)
        ev = param  # Range [-1, 1]
        scale = np.power(2.0, ev)
        
        adjusted = image * scale
        
        return np.clip(adjusted, 0, 255).astype(np.uint8)


class UnsharpMaskFilter:
    """
    Edge Enhancement via Unsharp Masking.
    
    Formula: I_sharp = I + amount * (I - blur(I))
    
    Parameter:
        param: Sharpening strength [-1, 1]
    """
    
    @staticmethod
    def apply(image: np.ndarray, param: float) -> np.ndarray:
        """
        Apply unsharp masking for edge enhancement.
        
        Args:
            image: [H, W] or [H, W, C] image
            param: Sharpening parameter in range [-1, 1]
        
        Returns:
            sharpened: Image with enhanced edges
        
        Reference: Thesis Equation 5.6
        """
        from scipy import ndimage
        
        image = np.clip(image, 0, 255).astype(np.float32)
        
        # Create Gaussian blur
        blurred = ndimage.gaussian_filter(image, sigma=2.0)
        
        # Compute sharpening amount
        amount = param * 0.5 + 0.5  # Range [0, 1]
        
        # Apply unsharp mask
        sharpened = image + amount * (image - blurred)
        
        return np.clip(sharpened, 0, 255).astype(np.uint8)


class ToneMappingFilter:
    """
    Contrast Enhancement via Tone Mapping.
    
    Adjusts shadows and highlights for better visibility.
    
    Parameter:
        param: Tone mapping strength [-1, 1]
    """
    
    @staticmethod
    def apply(image: np.ndarray, param: float) -> np.ndarray:
        """
        Apply tone mapping.
        
        Args:
            image: [H, W] or [H, W, C] image
            param: Tone mapping parameter in range [-1, 1]
        
        Returns:
            tone_mapped: Image with adjusted contrast
        
        Reference: Thesis Equation 5.7
        """
        image = np.clip(image, 0, 255).astype(np.float32) / 255.0
        
        # Shadow/highlight adjustment
        shadow_boost = 0.5 + param * 0.3  # Brighten shadows
        highlight_reduction = 0.5 - param * 0.1  # Darken highlights
        
        # S-curve tone mapping
        tone_mapped = np.where(
            image < 0.5,
            np.power(image * 2, shadow_boost) / 2,
            1 - np.power((1 - image) * 2, highlight_reduction) / 2
        )
        
        return np.clip(tone_mapped * 255.0, 0, 255).astype(np.uint8)


# ============================================================================
# IMAGE-ADAPTIVE MODULE (Main Integration)
# ============================================================================

class ImageAdaptiveModule:
    """
    Complete defogging pipeline: CNN-PP → 6 DIP Filters.
    
    This is the main innovation of the thesis (Section 5.4).
    It learns to adapt DIP filter parameters to image content.
    
    Reference: Thesis Algorithm 3 - Image-Adaptive Defogging
    """
    
    FILTER_ORDER = [
        ('defog', DefogFilter),
        ('white_balance', WhiteBalanceFilter),
        ('gamma', GammaFilter),
        ('exposure', ExposureFilter),
        ('unsharp_mask', UnsharpMaskFilter),
        ('tone_map', ToneMappingFilter),
    ]
    
    def __init__(self, device: str = 'cpu'):
        """
        Initialize image-adaptive module.
        
        Args:
            device: 'cpu' or 'cuda' for CNN-PP network
        """
        self.device = device
        self.cnn_pp = CNNPP().to(device)
        self.cnn_pp.eval()
    
    def load_weights(self, checkpoint: str):
        """Load pretrained CNN-PP weights from checkpoint."""
        self.cnn_pp.load_state_dict(torch.load(checkpoint, map_location=self.device))
    
    def predict_parameters(self, image: np.ndarray) -> np.ndarray:
        """
        Predict DIP filter parameters from foggy image.
        
        Args:
            image: [H, W] depth image (numpy), values 0-255
        
        Returns:
            params: [8] parameter vector
        
        Reference: Thesis Algorithm 3, Step 1
        """
        # Normalize to [0, 1] and convert to tensor
        image_tensor = torch.from_numpy(image).float() / 255.0
        image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        image_tensor = image_tensor.to(self.device)
        
        with torch.no_grad():
            params = self.cnn_pp(image_tensor)  # [1, 8]
        
        params = params.cpu().numpy()[0]  # Extract as [8]
        return params
    
    def apply_filters(
        self,
        image: np.ndarray,
        params: np.ndarray
    ) -> np.ndarray:
        """
        Apply 6 DIP filters sequentially with predicted parameters.
        
        Args:
            image: [H, W] or [H, W, C] image
            params: [8] parameter vector
        
        Returns:
            enhanced: Image after all 6 filters
        
        Reference: Thesis Algorithm 3, Step 2-7
        """
        # Ensure params are clipped to [-1, 1] range
        params = np.clip(params, -1, 1)
        
        filtered = image.copy().astype(np.uint8)
        
        # Apply each filter sequentially
        for i, (name, FilterClass) in enumerate(self.FILTER_ORDER):
            param = params[i % len(params)]
            filtered = FilterClass.apply(filtered, param)
        
        return filtered
    
    def process(self, image: np.ndarray, predict: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Complete defogging pipeline: CNN-PP prediction → DIP filters.
        
        This is the main pipeline for thesis: Foggy image → Defogged image
        
        Args:
            image: [H, W] foggy depth image (0-255 range)
            predict: If True, predict parameters via CNN-PP; else use zeros
        
        Returns:
            defogged: [H, W] processed defogged image (0-255 range)
            params: [8] parameters predicted by CNN-PP
        
        Pipeline:
            1. CNN-PP predicts filter parameters from foggy image
            2. DIP filters applied sequentially (6 filters)
            3. Output clear/defogged image
            4. Return defogged image + params for diagnostics
        
        Reference: Thesis Figure 5.2 - Processing Pipeline
                  Thesis Algorithm 3 - Image-Adaptive Defogging
        """
        if predict:
            params = self.predict_parameters(image)
        else:
            params = np.zeros(8)
        
        defogged = self.apply_filters(image, params)
        
        return defogged, params


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("IMAGE-ADAPTIVE MODULE TEST")
    print("="*70)
    
    # Create dummy foggy image
    image_foggy = np.random.randint(50, 200, size=(256, 256), dtype=np.uint8)
    
    print("\n1. INPUT IMAGE:")
    print(f"   Shape: {image_foggy.shape}")
    print(f"   Range: [{image_foggy.min()}, {image_foggy.max()}]")
    
    # Initialize module
    module = ImageAdaptiveModule(device='cpu')
    
    print("\n2. CNN-PP PARAMETER PREDICTION:")
    params = module.predict_parameters(image_foggy)
    print(f"   Parameters: {params}")
    print(f"   Range: [{params.min():.3f}, {params.max():.3f}]")
    
    print("\n3. APPLYING DIP FILTERS:")
    image_defogged, params_used = module.process(image_foggy, predict=True)
    
    print(f"   Output shape: {image_defogged.shape}")
    print(f"   Output range: [{image_defogged.min()}, {image_defogged.max()}]")
    
    print("\n4. FILTER SEQUENCE:")
    for i, (name, _) in enumerate(module.FILTER_ORDER):
        print(f"   {i+1}. {name:20} (param: {params_used[i]:6.3f})")
    
    print(f"\n{'='*70}\n")
