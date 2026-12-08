"""Fold the original YOLOP Conv/BatchNorm pairs for evaluation."""

from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


def fuse_yolop_conv_bn(model):
    from lib.models.common import Conv

    if model.training:
        raise ValueError("Conv/BatchNorm folding requires eval mode.")
    count = 0
    for block in model.modules():
        if isinstance(block, Conv) and isinstance(block.bn, nn.BatchNorm2d):
            block.conv = fuse_conv_bn_eval(block.conv, block.bn)
            block.bn = nn.Identity()
            count += 1
    return count
