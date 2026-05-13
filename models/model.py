import torch
import torch.nn as nn

from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection.transform import GeneralizedRCNNTransform


# 🔥 1. Spectral Compression (126 → 64)
class SpectralEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(126, 64, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# 🔥 2. CNN Backbone (LOCAL FEATURES)
class CNNBlock(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(2),   # 800 → 400

            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(2),   # 400 → 200

            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(2),   # 200 → 100
        )

    def forward(self, x):
        return self.net(x)

# 🔥 3. LIGHT TRANSFORMER (GLOBAL CONTEXT)
class SimpleTransformer(nn.Module):
    def __init__(self, dim=256, num_heads=8):
        super().__init__()

        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, H, W = x.shape

        # Flatten → tokens
        x = x.view(B, C, H * W).permute(0, 2, 1)

        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)

        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        # Back to feature map
        x = x.permute(0, 2, 1).view(B, C, H, W)

        return x


# 🔥 4. FULL BACKBONE
class HybridBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        self.spectral = SpectralEmbedding()
        self.cnn = CNNBlock()
        self.transformer = SimpleTransformer()

        self.out_channels = 256

    def forward(self, x):

        # 🔹 Ensure divisible size
        H, W = x.shape[-2:]
        H = (H // 4) * 4
        W = (W // 4) * 4
        x = x[:, :, :H, :W]

        x = self.spectral(x)      # 126 → 64
        x = self.cnn(x)           # → 256 channels
        x = self.transformer(x)   # refine

        # 🔥 Create multi-scale features (FPN style)
        return {
            "0": x,
            "1": nn.functional.interpolate(x, scale_factor=0.5),
            "2": nn.functional.interpolate(x, scale_factor=0.25),
            "3": nn.functional.interpolate(x, scale_factor=0.125),
        }


# 🔥 5. BUILD MODEL
def get_model(num_classes=3):

    backbone = HybridBackbone()

    anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 4
    )

    roi_pooler = MultiScaleRoIAlign(
        featmap_names=["0", "1", "2", "3"],
        output_size=7,
        sampling_ratio=2
    )

    mask_pooler = MultiScaleRoIAlign(
        featmap_names=["0", "1", "2", "3"],
        output_size=14,
        sampling_ratio=2
    )

    model = MaskRCNN(
        backbone=backbone,
        num_classes=num_classes + 1,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        mask_roi_pool=mask_pooler
    )

    # 🔥 Fix normalization for 126 bands
    model.transform = GeneralizedRCNNTransform(
        min_size=512,
        max_size=512,
        image_mean=[0.0] * 126,
        image_std=[1.0] * 126
    )

    return model