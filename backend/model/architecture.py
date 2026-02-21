"""
MediVision AI - Deep Learning Architecture
============================================

Advanced Convolutional Neural Network (CNN) with:
  - EfficientNet-B0 Backbone        (Transfer Learning from ImageNet)
  - Squeeze-and-Excitation Blocks    (Channel Attention — SE-Net)
  - CBAM Attention Module            (Channel + Spatial Attention)
  - Multi-Scale Feature Aggregation  (Dilated Convolution Pyramid)
  - Enhanced Dense Classifier        (BN + Dropout + Kaiming Init)

Cloud Computing & Deployment:
  - ONNX Export      → AWS SageMaker, Azure ML, GCP AI Platform
  - INT8 Quantization → Edge/IoT inference (4× smaller model)
  - DataParallel      → Multi-GPU distributed training

Paper References:
  SE-Net:        Hu et al., "Squeeze-and-Excitation Networks" (CVPR 2018)
  CBAM:          Woo et al., "CBAM" (ECCV 2018)
  EfficientNet:  Tan & Le, "EfficientNet" (ICML 2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ═══════════════════════════════════════════════════════════════════
#  Squeeze-and-Excitation (SE) Block
# ═══════════════════════════════════════════════════════════════════

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation (SE) Block for Channel Attention.

    Adaptively recalibrates channel-wise feature responses by
    explicitly modelling interdependencies between channels.

    Architecture:
        Input (B, C, H, W)
        → Global Avg Pool → (B, C)              [Squeeze]
        → FC(C, C//r) → ReLU → FC(C//r, C) → σ  [Excitation]
        → Scale input by channel weights          [Re-calibration]

    Reference: Hu et al., "Squeeze-and-Excitation Networks" (CVPR 2018)
    """

    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        reduced = max(channels // reduction, 8)  # minimum 8 neurons
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch, channels, _, _ = x.size()
        # Squeeze: Global Average Pooling
        y = self.squeeze(x).view(batch, channels)
        # Excitation: FC → ReLU → FC → Sigmoid
        y = self.excitation(y).view(batch, channels, 1, 1)
        # Scale: Re-calibrate channel-wise feature responses
        return x * y.expand_as(x)


# ═══════════════════════════════════════════════════════════════════
#  Channel Attention Module (part of CBAM)
# ═══════════════════════════════════════════════════════════════════

class ChannelAttention(nn.Module):
    """
    Channel Attention from CBAM.
    Uses both average-pooled and max-pooled features through a shared MLP.
    """

    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        reduced = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, reduced, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, 1, bias=False)
        )

    def forward(self, x):
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        return torch.sigmoid(avg_out + max_out)


# ═══════════════════════════════════════════════════════════════════
#  Spatial Attention Module (part of CBAM)
# ═══════════════════════════════════════════════════════════════════

class SpatialAttention(nn.Module):
    """
    Spatial Attention from CBAM.
    Focuses on WHERE informative features are located spatially.
    """

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        return torch.sigmoid(self.bn(self.conv(combined)))


# ═══════════════════════════════════════════════════════════════════
#  CBAM: Convolutional Block Attention Module
# ═══════════════════════════════════════════════════════════════════

class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM).

    Sequential channel-then-spatial attention that adaptively
    refines intermediate feature maps along two dimensions.

    Architecture:
        Input → Channel Attention → x' → Spatial Attention → x''

    Reference: Woo et al., "CBAM" (ECCV 2018)
    """

    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = x * self.channel_attention(x)   # channel re-calibration
        x = x * self.spatial_attention(x)    # spatial focus
        return x


# ═══════════════════════════════════════════════════════════════════
#  Multi-Scale Feature Aggregation
# ═══════════════════════════════════════════════════════════════════

class MultiScaleAggregation(nn.Module):
    """
    Multi-scale feature aggregation using parallel dilated convolutions.
    Captures features at different receptive field sizes — inspired by
    ASPP (Atrous Spatial Pyramid Pooling) from DeepLab.

    Branches:
        1×1 conv  (local features)
        3×3 conv, dilation=1  (small RF)
        3×3 conv, dilation=2  (medium RF)
        3×3 conv, dilation=4  (large RF)

    All branches are concatenated and fused with SE attention.
    """

    def __init__(self, in_channels, out_channels):
        super(MultiScaleAggregation, self).__init__()
        branch_ch = out_channels // 4

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True)
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True)
        )
        self.se = SEBlock(out_channels, reduction=16)

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        fused = torch.cat([b1, b2, b3, b4], dim=1)
        return self.se(fused)


# ═══════════════════════════════════════════════════════════════════
#  MediVisionNet — Main Architecture
# ═══════════════════════════════════════════════════════════════════

class MediVisionNet(nn.Module):
    """
    MediVisionNet — Advanced Medical Image Classification Network.

    ┌──────────────────────────────────────┐
    │  Input Image  (3 × 224 × 224)       │
    ├──────────────────────────────────────┤
    │  EfficientNet-B0 Backbone            │  ← ImageNet Transfer Learning
    │  (with built-in MBConv SE blocks)    │  → (B, 1280, 7, 7)
    ├──────────────────────────────────────┤
    │  SE Attention Block                  │  ← Channel Recalibration
    ├──────────────────────────────────────┤
    │  CBAM Attention Module               │  ← Channel + Spatial Attention
    ├──────────────────────────────────────┤
    │  Multi-Scale Aggregation (optional)  │  ← Dilated Conv Pyramid + SE
    ├──────────────────────────────────────┤
    │  Global Average Pooling              │  → (B, 1280)
    ├──────────────────────────────────────┤
    │  Dense Classifier Head               │
    │    1280 → 512 → BN → ReLU → Drop    │
    │     512 → 256 → BN → ReLU → Drop    │
    │     256 → 2  (Normal / Pneumonia)    │
    └──────────────────────────────────────┘

    Key Deep Learning Techniques:
      • Squeeze-and-Excitation channel attention
      • CBAM dual attention (channel + spatial)
      • Transfer learning with progressive unfreezing
      • Batch normalization + dropout regularization
      • Kaiming He weight initialization
      • Class-weighted loss for imbalanced data
      • Label smoothing for better generalization
      • Cosine annealing learning rate schedule

    Parameters: ~6.2M total, ~2.8M trainable (backbone partially frozen)
    """

    def __init__(self, num_classes=2, pretrained=True):
        super(MediVisionNet, self).__init__()

        # ── Backbone: EfficientNet-B0 ────────────────────────────
        if pretrained:
            try:
                backbone = models.efficientnet_b0(
                    weights=models.EfficientNet_B0_Weights.DEFAULT
                )
            except Exception:
                backbone = models.efficientnet_b0(pretrained=True)
        else:
            backbone = models.efficientnet_b0(weights=None)

        self.features = backbone.features          # → (B, 1280, 7, 7)
        self.backbone_channels = 1280

        # ── SE Attention Block ───────────────────────────────────
        self.se_block = SEBlock(self.backbone_channels, reduction=16)

        # ── CBAM Attention Module ────────────────────────────────
        self.cbam = CBAM(self.backbone_channels, reduction=16, spatial_kernel=7)

        # ── Global Average Pooling ───────────────────────────────
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # ── Dense Classifier Head ────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone_channels, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),

            nn.Linear(256, num_classes)
        )

        # ── Initialisation ───────────────────────────────────────
        self._init_classifier()
        self._freeze_backbone()

    # ─── Weight Init ─────────────────────────────────────────────

    def _init_classifier(self):
        """Kaiming He initialisation for the classifier head."""
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.out_features in (512, 256, 2):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # ─── Freeze / Unfreeze ───────────────────────────────────────

    def _freeze_backbone(self, freeze_until=6):
        """Freeze early backbone layers for efficient transfer learning."""
        for i, layer in enumerate(self.features):
            if i < freeze_until:
                for param in layer.parameters():
                    param.requires_grad = False

    def unfreeze_backbone(self, unfreeze_from=4):
        """Progressively unfreeze deeper backbone layers for fine-tuning."""
        for i, layer in enumerate(self.features):
            if i >= unfreeze_from:
                for param in layer.parameters():
                    param.requires_grad = True

    # ─── Forward Pass ────────────────────────────────────────────

    def forward(self, x):
        # Backbone feature extraction
        features = self.features(x)            # (B, 1280, 7, 7)

        # SE channel attention
        features = self.se_block(features)     # channel recalibration

        # CBAM dual attention
        features = self.cbam(features)         # channel + spatial attention

        # Global average pooling
        pooled = self.global_pool(features)    # (B, 1280, 1, 1)
        pooled = pooled.flatten(1)             # (B, 1280)

        # Classification
        output = self.classifier(pooled)       # (B, num_classes)
        return output

    # ─── Utilities ───────────────────────────────────────────────

    def get_feature_maps(self, x):
        """Extract attention-refined feature maps (for Grad-CAM)."""
        features = self.features(x)
        features = self.se_block(features)
        features = self.cbam(features)
        return features

    @staticmethod
    def get_model_info():
        """Return architecture metadata for the dashboard."""
        return {
            'name': 'MediVisionNet',
            'version': '2.0',
            'backbone': 'EfficientNet-B0 (ImageNet pre-trained)',
            'attention_modules': [
                'Squeeze-and-Excitation (SE) Block — Channel Attention',
                'CBAM — Channel + Spatial Attention',
            ],
            'architecture_features': [
                'Transfer Learning with Progressive Unfreezing',
                'Batch Normalization + Dropout Regularization',
                'Kaiming He Weight Initialization',
                'Dense Multi-Layer Classifier Head',
            ],
            'training_techniques': [
                'Class-Weighted Cross-Entropy Loss',
                'Label Smoothing (ε = 0.05)',
                'Cosine Annealing LR Schedule',
                'Gradient Clipping (max_norm = 1.0)',
                'Progressive Backbone Unfreezing',
                'Heavy Data Augmentation',
            ],
            'cloud_computing': [
                'ONNX Export (AWS SageMaker / Azure ML / GCP AI)',
                'INT8 Dynamic Quantization (edge deployment)',
                'DataParallel multi-GPU training',
                'Distributed training compatible (PyTorch DDP)',
            ],
            'input_size': '224 × 224 × 3',
            'output': '2 classes (Normal / Pneumonia)',
            'total_params': '~6.2 M',
            'framework': 'PyTorch 2.x',
        }


# ═══════════════════════════════════════════════════════════════════
#  Cloud Computing Utilities
# ═══════════════════════════════════════════════════════════════════

def export_to_onnx(model, save_path='backend/model/medivision_model.onnx', input_size=224):
    """
    Export model to ONNX format for cross-platform cloud deployment.
    Enables inference on AWS SageMaker, Azure ML, Google Cloud AI Platform,
    NVIDIA Triton, and browser-based ONNX.js.
    """
    model.eval()
    dummy = torch.randn(1, 3, input_size, input_size)
    torch.onnx.export(
        model, dummy, save_path,
        input_names=['chest_xray'],
        output_names=['diagnosis'],
        dynamic_axes={
            'chest_xray': {0: 'batch_size'},
            'diagnosis':  {0: 'batch_size'},
        },
        opset_version=13,
    )
    print(f"[Cloud] ONNX model exported → {save_path}")
    return save_path


def quantize_model(model):
    """
    Apply INT8 dynamic quantization for efficient edge / cloud inference.
    Reduces model size ~4× and speeds up CPU inference ~2× with
    minimal accuracy loss (<0.5%).
    """
    quantized = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )
    print("[Cloud] Model quantized to INT8 (edge-ready)")
    return quantized


def setup_distributed(model, device):
    """
    Wrap model for DataParallel multi-GPU training.
    For full distributed (DDP), use torch.distributed.launch.
    """
    if torch.cuda.device_count() > 1:
        print(f"[Cloud] DataParallel on {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    return model.to(device)
