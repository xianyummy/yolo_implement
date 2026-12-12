"""Small-vehicle recall on the YOLOP val500 split, using native-size boxes."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SMALL_AREA = 32 ** 2
CONFIDENCE = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.45


def count_small_matches(pred, labels, match_iou=MATCH_IOU):
    from torchvision.ops import box_iou

    wh = (labels[:, 3:5] - labels[:, 1:3]).clamp_min(0)
    area = wh.prod(dim=1)
    small = (area > 0) & (area < SMALL_AREA)
    count = int(small.sum())
    if count == 0 or len(pred) == 0:
        return 0, count

    ious = box_iou(pred[:, :4], labels[:, 1:5])
    ious.masked_fill_(pred[:, 5:6] != labels[:, 0][None], -1)
    matched = torch.zeros(len(labels), dtype=torch.bool)
    for index in pred[:, 4].argsort(descending=True, stable=True).tolist():
        quality, gt_index = ious[index].masked_fill(matched, -1).max(dim=0)
        if float(quality) >= match_iou:
            matched[gt_index] = True
    return int((matched & small).sum()), count


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--unfused", action="store_true")
    parser.add_argument("--cfg", type=Path, default=ROOT / "configs" / "baseline.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--yolop-root", default=os.environ.get("YOLOP_ROOT", str(ROOT.parent / "yolop-original")))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.yolop_root).resolve()))

    from torchvision import transforms
    from tqdm import tqdm
    from yacs.config import CfgNode
    from lib.config import cfg
    from lib.core.general import non_max_suppression, scale_coords, xywh2xyxy
    from lib.dataset import AutoDriveDataset, BddDataset
    from inference_fusion import fuse_yolop_conv_bn
    from model_complexity import build_model

    cfg.defrost()
    with args.cfg.open(encoding="utf-8-sig") as f:
        cfg.merge_from_other_cfg(CfgNode.load_cfg(f.read()))
    for key in ("DATAROOT", "LABELROOT", "MASKROOT", "LANEROOT"):
        cfg.DATASET[key] = str((ROOT / cfg.DATASET[key]).resolve())
    cfg.DATASET.TEST_SET = "val500"
    cfg.freeze()

    model = build_model(Path(args.yolop_root).resolve(), args.weights)
    if not args.unfused:
        fuse_yolop_conv_bn(model)
    dtype = torch.float16 if args.precision == "fp16" else torch.float32
    model = model.cuda().to(dtype=dtype)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = BddDataset(cfg, is_train=False, inputsize=cfg.MODEL.IMAGE_SIZE, transform=transform)
    assert len(dataset) == 500
    loader = DataLoader(dataset, batch_size=cfg.TEST.BATCH_SIZE_PER_GPU, shuffle=False,
                        collate_fn=AutoDriveDataset.collate_fn)
    matched = total = 0
    for images, targets, _, shapes in tqdm(loader):
        (_, _, height, width) = images.shape
        (detections, _), _, _ = model(images.to(device="cuda", dtype=dtype))
        preds = non_max_suppression(detections.float(), conf_thres=CONFIDENCE, iou_thres=NMS_IOU)
        boxes = targets[0]
        for index, gpu_pred in enumerate(preds):
            label = boxes[boxes[:, 0] == index, 1:].clone()
            label[:, 1:5] = xywh2xyxy(label[:, 1:5] * label.new_tensor([width, height, width, height]))
            shape, ratio_pad = shapes[index]
            scale_coords((height, width), label[:, 1:5], shape, ratio_pad)
            pred = gpu_pred.cpu()
            scale_coords((height, width), pred[:, :4], shape, ratio_pad)
            hits, count = count_small_matches(pred, label)
            matched += hits
            total += count

    if total == 0:
        raise RuntimeError("No small vehicle ground-truth boxes found.")
    result = {
        "weights": args.weights, "split": "val500", "images": len(dataset),
        "image_size": cfg.MODEL.IMAGE_SIZE,
        "detection_postprocess": "nms",
        "precision": args.precision, "fused_conv_bn": not args.unfused,
        "small_area_lt_pixels_squared": SMALL_AREA, "confidence_threshold": CONFIDENCE,
        "match_iou_threshold": MATCH_IOU, "nms_iou_threshold": NMS_IOU,
        "matched_small_vehicles": matched, "small_vehicle_ground_truth": total,
        "small_vehicle_recall": matched / total,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
