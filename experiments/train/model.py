import segmentation_models_pytorch as smp
import torch.nn as nn


class UnetWithDropout(nn.Module):
    """Wrapper fino que aplica Dropout2d espacial antes da cabeça de
    segmentação, funcionando como regularização no decoder."""

    def __init__(self, encoder: str = "resnet18", pretrained: bool = True,
                 dropout: float = 0.0):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name    = encoder,
            encoder_weights = "imagenet" if pretrained else None,
            in_channels     = 3,
            classes         = 1,
            activation      = None,   # logits brutos
        )
        self.drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        # Dropout2d aplicado nos feature maps finais do decoder,
        # antes da convolução de segmentação (head).
        # Acessamos o decoder e o segmentation_head separadamente.
        features = self.unet.encoder(x)
        decoder_output = self.unet.decoder(features)
        decoder_output = self.drop(decoder_output)
        masks = self.unet.segmentation_head(decoder_output)
        return masks


def build_model(encoder: str = "resnet18", pretrained: bool = True,
                dropout: float = 0.0):
    return UnetWithDropout(encoder, pretrained, dropout)
