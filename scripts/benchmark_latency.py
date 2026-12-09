"""Latency benchmark for YOLOP (batch 1, letterbox input; default 640x640, use --height 384 for 640x384).

Two measurements, both after warm-up, timed with torch.cuda.synchronize():
  forward : model(x) only, x already on the GPU (pure network time)
  e2e     : in-memory BGR image -> letterbox + normalize -> H2D -> forward ->
            NMS (conf 0.25, iou 0.45) -> seg argmax, un-pad, resize masks to
            the original resolution -> boxes/masks back on the CPU
            (JPEG decoding from disk is NOT included)
Reports mean / median / p90 in ms.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--yolop-root", default=os.environ.get("YOLOP_ROOT", str(ROOT.parent / "yolop-original")))
    ap.add_argument("--images", default=str(ROOT / "data" / "bdd_subset" / "images" / "val"))
    ap.add_argument("--size", type=int, default=640, help="input width")
    ap.add_argument("--height", type=int, default=None,
                    help="input height (default = --size, square). 384 = what BDD 1280x720 becomes in validation")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--fuse-conv-bn", action="store_true", help="fold Conv + BatchNorm for inference")
    ap.add_argument("--half", action="store_true", help="FP16 (default FP32)")
    ap.add_argument("--out", default=None, help="write results json here")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.yolop_root).resolve()))
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from lib.config import cfg
    from lib.core.general import non_max_suppression
    from lib.models import get_net
    from low_rank_conv import restore_low_rank_convs

    dev = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    model = get_net(cfg)
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    state = ck["state_dict"] if "state_dict" in ck else ck
    restore_low_rank_convs(model, state)
    model.load_state_dict(state)
    model.eval()
    if args.fuse_conv_bn:
        from inference_fusion import fuse_yolop_conv_bn
        fuse_yolop_conv_bn(model)
    model = model.to(dev)
    dtype = torch.float16 if args.half else torch.float32
    if args.half:
        model.half()

    W = args.size
    H = args.height or args.size
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    imgs = [cv2.imread(str(p)) for p in sorted(Path(args.images).glob("*.jpg"))]
    assert imgs, f"no images in {args.images}"

    def sync():
        torch.cuda.synchronize()

    @torch.no_grad()
    def e2e(bgr):
        h0, w0 = bgr.shape[:2]
        r = min(H / h0, W / w0)
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        dw, dh = (W - nw) // 2, (H - nh) // 2
        canvas = np.full((H, W, 3), 114, np.uint8)
        canvas[dh:dh + nh, dw:dw + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(canvas[:, :, ::-1].copy()).to(dev).permute(2, 0, 1)[None].float() / 255.0
        x = ((x - mean) / std).to(dtype)
        (det, _), da, ll = model(x)
        boxes = non_max_suppression(det.float(), conf_thres=0.25, iou_thres=0.45)[0]
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dw) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dh) / r
        masks = []
        for seg in (da, ll):
            seg = seg[:, :, dh:dh + nh, dw:dw + nw].float()
            seg = F.interpolate(seg, size=(h0, w0), mode="bilinear", align_corners=False)
            masks.append(seg.argmax(1)[0].to(torch.uint8).cpu().numpy())
        return boxes.cpu().numpy(), masks

    def timeit(fn, n):
        ts = []
        for i in range(n):
            sync()
            t = time.perf_counter()
            fn(i)
            sync()
            ts.append((time.perf_counter() - t) * 1e3)
        return ts

    x_fixed = torch.randn(1, 3, H, W, device=dev, dtype=dtype)
    with torch.no_grad():
        fwd = lambda i: model(x_fixed)
        timeit(fwd, args.warmup)
        t_fwd = timeit(fwd, args.iters)
    e2e_fn = lambda i: e2e(imgs[i % len(imgs)])
    timeit(e2e_fn, args.warmup)
    t_e2e = timeit(e2e_fn, args.iters)

    def summ(ts):
        q = sorted(ts)
        return {"mean_ms": round(statistics.mean(ts), 2), "median_ms": round(statistics.median(ts), 2),
                "p90_ms": round(q[int(0.9 * len(q)) - 1], 2), "fps_from_median": round(1000 / statistics.median(ts), 1)}

    res = {
        "weights": str(args.weights),
        "gpu": torch.cuda.get_device_name(0),
        "cpu": platform.processor(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "precision": "fp16" if args.half else "fp32",
        "input": f"1x3x{H}x{W} (letterbox from {imgs[0].shape[1]}x{imgs[0].shape[0]})",
        "fused_conv_bn": args.fuse_conv_bn,
        "batch_size": 1, "warmup": args.warmup, "iters": args.iters,
        "forward_only": summ(t_fwd),
        "end_to_end": summ(t_e2e),
        "e2e_includes": "letterbox+normalize, H2D, forward, NMS(conf0.25,iou0.45), seg argmax+resize to original, D2H; excludes JPEG decode",
    }
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
