"""Calibrate the existing lane foreground bias on training images."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from yacs.config import CfgNode

from model_complexity import build_model


ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--yolop-root", default=os.environ.get("YOLOP_ROOT", str(ROOT.parent / "yolop-original")))
    args = parser.parse_args()
    upstream = Path(args.yolop_root).resolve()
    sys.path.insert(0, str(upstream))
    from lib.config import cfg
    from lib.dataset import AutoDriveDataset, BddDataset

    cfg.defrost()
    cfg.merge_from_other_cfg(CfgNode.load_cfg((ROOT / "configs/baseline.yaml").read_text(encoding="utf-8-sig")))
    for key in ("DATAROOT", "LABELROOT", "MASKROOT", "LANEROOT"):
        cfg.DATASET[key] = str((ROOT / cfg.DATASET[key]).resolve())
    cfg.DATASET.TEST_SET = "train"
    cfg.freeze()

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    data = BddDataset(cfg, is_train=False, inputsize=cfg.MODEL.IMAGE_SIZE, transform=transform)
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(42))[:160].tolist()
    loader = DataLoader(Subset(data, indices), batch_size=16, collate_fn=AutoDriveDataset.collate_fn)
    model = build_model(upstream, args.weights).cuda().eval()
    output_layer = model.seg_out_idx[1]
    branch = model.model[output_layer]
    cached = {}

    def capture(_module, _inputs, output):
        cached["logits"] = output

    hook = branch.bn.register_forward_hook(capture)
    shifts = torch.linspace(-0.8, 0.8, 33, device="cuda")
    score = torch.zeros_like(shifts, dtype=torch.float64)
    for images, target, _, shapes in loader:
        model(images.cuda())
        raw = cached["logits"]
        width, height = int(shapes[0][1][1][0]), int(shapes[0][1][1][1])
        target = target[2].cuda().argmax(1).bool()
        if height:
            raw, target = raw[:, :, height:-height], target[:, height:-height]
        if width:
            raw, target = raw[:, :, :, width:-width], target[:, :, width:-width]
        foreground, background = raw[:, 1], branch.act(raw[:, 0])
        for index, shift in enumerate(shifts):
            predicted = branch.act(foreground + shift) > background
            intersection = (predicted & target).sum()
            union = (predicted | target).sum().clamp_min(1)
            score[index] += intersection / union * len(images)
    hook.remove()
    score /= len(indices)
    best = int(score.argmax())
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    checkpoint["state_dict"][f"model.{output_layer}.bn.bias"][1] += shifts[best].item()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.out)
    result = {"split": "train", "images": len(indices), "lane_bias_delta": shifts[best].item(),
              "baseline_training_subset_IoU": score[len(shifts) // 2].item(),
              "selected_training_subset_IoU": score[best].item()}
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
