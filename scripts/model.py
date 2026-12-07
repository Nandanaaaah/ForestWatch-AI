
"""
ForestWatch-AI - Day 4
Lightweight U-Net for vegetation-loss segmentation.

Input:  (B, 8, 128, 128)
Output: (B, 1, 128, 128) raw logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two convolution layers with GroupNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Lightweight binary segmentation U-Net."""

    def __init__(self, in_channels=8, base_channels=16):
        super().__init__()

        if base_channels < 4 or base_channels % 4 != 0:
            raise ValueError(
                "base_channels must be a positive multiple of 4"
            )

        c = base_channels

        # Encoder
        self.enc1 = DoubleConv(in_channels, c)
        self.enc2 = DoubleConv(c, c * 2)
        self.enc3 = DoubleConv(c * 2, c * 4)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(c * 4, c * 8)

        # Decoder
        self.up3 = nn.ConvTranspose2d(
            c * 8, c * 4, kernel_size=2, stride=2
        )
        self.dec3 = DoubleConv(c * 8, c * 4)

        self.up2 = nn.ConvTranspose2d(
            c * 4, c * 2, kernel_size=2, stride=2
        )
        self.dec2 = DoubleConv(c * 4, c * 2)

        self.up1 = nn.ConvTranspose2d(
            c * 2, c, kernel_size=2, stride=2
        )
        self.dec1 = DoubleConv(c * 2, c)

        # One output logit per pixel
        self.output = nn.Conv2d(c, 1, kernel_size=1)

    @staticmethod
    def merge(x, skip):
        """Align spatial dimensions and join skip features."""

        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        return torch.cat([x, skip], dim=1)

    def forward(self, x):

        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        # Bottleneck
        b = self.bottleneck(self.pool(e3))

        # Decoder with skip connections
        d3 = self.dec3(self.merge(self.up3(b), e3))
        d2 = self.dec2(self.merge(self.up2(d3), e2))
        d1 = self.dec1(self.merge(self.up1(d2), e1))

        return self.output(d1)


def test_model():
    """Standalone architecture smoke test."""

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = UNet().to(device)
    model.eval()

    x = torch.randn(2, 8, 128, 128, device=device)

    with torch.no_grad():
        logits = model(x)
        probabilities = torch.sigmoid(logits)

    params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 60)
    print("ForestWatch-AI - U-Net architecture test")
    print("=" * 60)

    print("Device:", device)
    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(logits.shape))
    print(f"Trainable parameters: {params:,}")

    print(
        "Probability range:",
        probabilities.min().item(),
        probabilities.max().item()
    )

    assert logits.shape == (2, 1, 128, 128)
    assert torch.isfinite(logits).all()

    print("=" * 60)
    print("RESULT: MODEL SHAPE TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    test_model()

