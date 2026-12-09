"""Segmentation losses that consume logits without changing inference outputs."""

import torch
import torch.nn.functional as F


def foreground_dice_loss(logits, target):
    foreground = logits[:, 1].float().sigmoid()
    target = target[:, 1].float()
    dims = (1, 2)
    intersection = (foreground * target).sum(dim=dims)
    overlap = foreground.sum(dim=dims) + target.sum(dim=dims)
    return (1 - (2 * intersection + 1) / (overlap + 1)).mean()


class CorrectedMultiTaskLoss:
    def __init__(self, model, cfg, device):
        from lib.core.loss import get_loss

        detection_cfg = cfg.clone()
        detection_cfg.defrost()
        detection_cfg.TRAIN.DET_ONLY = True
        detection_cfg.freeze()
        self.detection = get_loss(detection_cfg, device)
        self.cfg = cfg
        self.captured = {}
        self.handles = [
            model.model[index].register_forward_hook(self.capture(index))
            for index in model.seg_out_idx
        ]
        self.output_indices = tuple(model.seg_out_idx)

    def capture(self, index):
        def save(_module, _input, output):
            self.captured[index] = output
        return save

    def __call__(self, predictions, targets, shapes, model):
        da, lane = (self.captured.pop(index) for index in self.output_indices)
        det, heads = self.detection(predictions, targets, shapes, model)
        cfg = self.cfg.LOSS
        weights = self.detection.lambdas
        da_loss = F.binary_cross_entropy_with_logits(da.float(), targets[1].float())
        lane_logits = lane.float()
        lane_target = targets[2].float()
        # At lane foreground pixels, supervise both the foreground and background logits.
        pixel_weight = 1 + 3 * lane_target[:, 1:2]
        lane_bce = F.binary_cross_entropy_with_logits(lane_logits, lane_target, reduction="none")
        lane_loss = (lane_bce * pixel_weight).sum() / (2 * pixel_weight.sum())
        da_loss = da_loss * cfg.DA_SEG_GAIN * weights[3]
        lane_loss = lane_loss * cfg.LL_SEG_GAIN * weights[4]
        dice = foreground_dice_loss(lane_logits, lane_target) * cfg.LL_IOU_GAIN * weights[5]
        total = det + da_loss + lane_loss + dice
        return total, (*heads[:3], da_loss.item(), lane_loss.item(), dice.item(), total.item())
