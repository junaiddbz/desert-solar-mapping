"""U-Net baseline model for PV segmentation.

Uses segmentation-models-pytorch (SMP) with configurable encoders (e.g. ResNet-50)
and arbitrary input channel counts (3 for RGB, 6 for Sentinel-2 multispectral).
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class SolarUNet(nn.Module):
    """U-Net model for solar PV semantic segmentation.

    Parameters
    ----------
    encoder_name : str, default="resnet50"
        Backbone encoder name supported by segmentation-models-pytorch.
    encoder_weights : str or None, default="imagenet"
        Pretrained weights for encoder (e.g., "imagenet" or None).
    in_channels : int, default=6
        Number of input channels (e.g. 6 for multispectral S2, 3 for RGB).
    classes : int, default=1
        Number of output segmentation classes (1 for binary PV segmentation).
    activation : str or None, default=None
        Activation to apply after decoder (None returns raw logits for BCEWithLogitsLoss).
    """

    def __init__(
        self,
        encoder_name: str = "resnet50",
        encoder_weights: str = "imagenet",
        in_channels: int = 6,
        classes: int = 1,
        activation: str = None,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.in_channels = in_channels
        self.classes = classes

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor of shape (B, in_channels, H, W)
            Input satellite chip tensor.

        Returns
        -------
        torch.Tensor of shape (B, classes, H, W)
            Raw segmentation logits.
        """
        return self.model(x)


if __name__ == "__main__":
    # Smoke test model instantiation and forward pass
    print("Testing SolarUNet instantiation...")
    model_6b = SolarUNet(encoder_name="resnet50", in_channels=6, classes=1)
    x6 = torch.randn(2, 6, 256, 256)
    out6 = model_6b(x6)
    assert out6.shape == (2, 1, 256, 256), f"Unexpected shape {out6.shape}"
    print(f"6-channel input (2, 6, 256, 256) -> logits {out6.shape}: PASS")

    model_3b = SolarUNet(encoder_name="resnet50", in_channels=3, classes=1)
    x3 = torch.randn(2, 3, 256, 256)
    out3 = model_3b(x3)
    assert out3.shape == (2, 1, 256, 256), f"Unexpected shape {out3.shape}"
    print(f"3-channel input (2, 3, 256, 256) -> logits {out3.shape}: PASS")
    print("SolarUNet self-test: ALL PASS")
