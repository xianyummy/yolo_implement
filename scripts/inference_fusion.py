"""Fold the original YOLOP Conv/BatchNorm pairs for evaluation."""

from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


def fuse_yolop_conv_bn(model):
    from lib.models.common import Conv
    from low_rank_conv import LowRankConv

    if model.training:
        raise ValueError("Conv/BatchNorm folding requires eval mode.")
    count = 0
    for block in model.modules():
        if isinstance(block, Conv) and isinstance(block.bn, nn.BatchNorm2d):
            if isinstance(block.conv, LowRankConv):
                block.conv.expand = fuse_conv_bn_eval(block.conv.expand, block.bn)
            else:
                block.conv = fuse_conv_bn_eval(block.conv, block.bn)
            block.bn = nn.Identity()
            count += 1
    return count
