"""
Stage 3: Kinematic Temporal Encoder (TCN-Lite)
────────────────────────────────────────────────
A robust 1D Convolutional architecture optimized for small-data kinematics.
Uses multiple scales of temporal filters and global pooling for stability.
Includes 'The Truth Test' (Quantization + Erasure) to prevent shortcut learning.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel-wise attention."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excite = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excite(y).view(b, c, 1)
        return x * y.expand_as(x)

class TCNBlock(nn.Module):
    """Temporal Convolutional Block with SE-Attention and Residual Scaling."""
    def __init__(self, d_model, dilation, dropout, layer_idx):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            SEBlock(d_model),
            nn.Dropout(dropout)
        )
        # Residual scaling (inspired by Stochastic Depth / LayerScale)
        self.residual_scale = nn.Parameter(torch.ones(1) * (1.0 / (layer_idx + 1)))

    def forward(self, x):
        residual = x
        x = self.conv(x)
        return residual + self.residual_scale * x

class EventTransformer(nn.Module):
    """
    Actually a Kinematic Temporal Encoder (TCN).
    Uses hierarchical 1D convolutions to capture motion dynamics.
    """

    def __init__(
        self,
        in_dim=config.FEATURE_DIM,
        d_model=config.TRANSFORMER_DIM,
        n_layers=config.TRANSFORMER_LAYERS,
        dropout=config.TRANSFORMER_DROPOUT,
    ):
        super().__init__()
        
        # 1. Initial Embedding / Projection
        self.input_proj = nn.Sequential(
            nn.Conv1d(in_dim, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.2)  # Balanced Input Dropout
        )

        # 2. Hierarchical Temporal Convolutions (TCN Blocks)
        layers = []
        for i in range(n_layers):
            dilation = 2**i
            layers.append(TCNBlock(d_model, dilation, dropout, i))
        self.temporal_layers = nn.Sequential(*layers)

        # 3. Global Feature Aggregator (Average + Max)
        self.global_pool_avg = nn.AdaptiveAvgPool1d(1)
        self.global_pool_max = nn.AdaptiveMaxPool1d(1)

        # 4. Classification Head (Tight Bottleneck for Generalization)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, 16), # Increased (was 8)
            nn.GELU(),
            nn.Dropout(0.6), # Stiffer dropout (was 0.5)
            nn.Linear(16, 1),
        )

        # Initialize final layer bias to -0.5 → sigmoid(-0.5) ≈ 0.38
        # This prevents the model from guessing "all ASD" for the first 15-20 epochs
        nn.init.constant_(self.classifier[-1].bias, -0.5)

        # Temperature parameter for calibration
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x, event_types=None, src_key_padding_mask=None):
        """
        Args:
            x: [B, K, D] — selected salient clips
        """
        B, K, D = x.shape

        # ─── THE TRUTH TEST: Quantization & Frame/Joint Erasure ───
        if self.training:
            # Randomly zero out 30% of frames (K dimension) to break temporal shortcuts
            f_mask = (torch.rand(B, K, 1, device=x.device) > 0.3).float()
            x = x * f_mask

            # 2. Joint Erasure (breaks static body signature shortcuts)
            mask = (torch.rand(B, 1, D, device=x.device) > config.AUG_FEATURE_DROPOUT).float()
            x = x * mask
            
            # 2. Round to 3 decimal places to kill float-precision shortcuts
            x = torch.round(x * 1000) / 1000
            
            # 3. Random Scaling & Flipping (breaks size/spatial shortcuts)
            scale = 0.9 + torch.rand(B, 1, 1, device=x.device) * 0.2 
            x = x * scale
            
            if torch.rand(1) > 0.5:
                x = x * -1.0

        # [B, K, D] -> [B, D, K] for Conv1d
        x = x.transpose(1, 2)

        # Project input
        x = self.input_proj(x)

        # Pass through temporal layers
        x = self.temporal_layers(x)

        # Global Aggregation [B, D*2]
        avg_feat = self.global_pool_avg(x).squeeze(-1)
        max_feat = self.global_pool_max(x).squeeze(-1)
        combined = torch.cat([avg_feat, max_feat], dim=-1)

        # Classification
        logit = self.classifier(combined)
        calibrated_prob = torch.sigmoid(logit / self.temperature)

        return logit, calibrated_prob

    def calibrate_temperature(self, val_logits, val_labels, max_iter=50):
        """Standard temperature scaling calibration."""
        self.temperature.requires_grad_(True)
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            scaled = torch.sigmoid(val_logits / self.temperature)
            loss = F.binary_cross_entropy(scaled.squeeze(), val_labels.float())
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature.requires_grad_(False)
        return self.temperature.item()
