import torch.nn as nn
import segmentation_models_pytorch as smp


def get_loss_fn():
    _dice = smp.losses.DiceLoss(mode="binary")
    _bce  = nn.BCEWithLogitsLoss()
    return lambda preds, masks: _dice(preds, masks) + _bce(preds, masks)
