"""Runtime compatibility patches for upstream YOLOP with recent PyTorch (applied without editing upstream files).

build_targets: upstream calls `int_tensor.clamp_(0, float_tensor)`, which PyTorch >= 1.12 rejects
("result type Float can't be cast to the desired output type __int64"). The function below is a
verbatim copy of lib/core/postprocess.py::build_targets with only the clamp bounds cast to int,
the same fix YOLOv5 applied upstream.
"""
import torch


def build_targets(cfg, predictions, targets, model):
    from lib.utils import is_parallel

    det = model.module.model[model.module.detector_index] if is_parallel(model) \
        else model.model[model.detector_index]  # Detect() module
    na, nt = det.na, targets.shape[0]  # number of anchors, targets
    tcls, tbox, indices, anch = [], [], [], []
    gain = torch.ones(7, device=targets.device)  # normalized to gridspace gain
    ai = torch.arange(na, device=targets.device).float().view(na, 1).repeat(1, nt)
    targets = torch.cat((targets.repeat(na, 1, 1), ai[:, :, None]), 2)  # append anchor indices

    g = 0.5  # bias
    off = torch.tensor([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], device=targets.device).float() * g

    for i in range(det.nl):
        anchors = det.anchors[i]
        gain[2:6] = torch.tensor(predictions[i].shape)[[3, 2, 3, 2]]  # xyxy gain
        t = targets * gain
        if nt:
            r = t[:, :, 4:6] / anchors[:, None]  # wh ratio
            j = torch.max(r, 1. / r).max(2)[0] < cfg.TRAIN.ANCHOR_THRESHOLD
            t = t[j]
            gxy = t[:, 2:4]
            gxi = gain[[2, 3]] - gxy
            j, k = ((gxy % 1. < g) & (gxy > 1.)).T
            l, m = ((gxi % 1. < g) & (gxi > 1.)).T
            j = torch.stack((torch.ones_like(j), j, k, l, m))
            t = t.repeat((5, 1, 1))[j]
            offsets = (torch.zeros_like(gxy)[None] + off[:, None])[j]
        else:
            t = targets[0]
            offsets = 0

        b, c = t[:, :2].long().T  # image, class
        gxy = t[:, 2:4]
        gwh = t[:, 4:6]
        gij = (gxy - offsets).long()
        gi, gj = gij.T

        a = t[:, 6].long()
        h_max, w_max = int(gain[3].item()) - 1, int(gain[2].item()) - 1  # <- only change: int bounds
        indices.append((b, a, gj.clamp_(0, h_max), gi.clamp_(0, w_max)))
        tbox.append(torch.cat((gxy - gij, gwh), 1))
        anch.append(anchors[a])
        tcls.append(c)

    return tcls, tbox, indices, anch


def apply():
    import lib.core.loss as loss_mod
    import lib.core.postprocess as pp_mod
    loss_mod.build_targets = build_targets
    pp_mod.build_targets = build_targets
