"""U-Net with a ResNet encoder and spatial dropout before the segmentation head, and the training loss.

Requires the optional `model` dependencies (torch, segmentation-models-pytorch).
Trained weights are not distributed.
"""

import segmentation_models_pytorch as smp
import torch.nn as nn


class UnetWithDropout(nn.Module):
    def __init__(self, encoder: str = "resnet34", pretrained: bool = True, dropout: float = 0.0):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name=encoder,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=1,
            activation=None,
        )
        self.drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        features = self.unet.encoder(x)
        decoder_output = self.drop(self.unet.decoder(features))
        return self.unet.segmentation_head(decoder_output)


def get_loss_fn():
    """Unweighted sum of soft Dice loss and binary cross-entropy with logits."""
    dice = smp.losses.DiceLoss(mode="binary")
    bce = nn.BCEWithLogitsLoss()
    return lambda logits, target: dice(logits, target) + bce(logits, target)
