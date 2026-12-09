"""Parameter count and FLOPs of a YOLOP checkpoint (for comparing pruned / modified models).

  python scripts/model_complexity.py --weights release/yolop_baseline_bdd2k_e5.pth
  python scripts/model_complexity.py --weights my_pruned.pth --out runs/complexity_pruned.json

FLOPs are counted with torch.utils.flop_counter (conv/matmul FLOPs, 1 multiply-add = 2 FLOPs,
i.e. GFLOPs = 2 x GMACs). Some papers report MACs instead - halve these numbers to compare.
Default input sizes: 640x384 (what BDD 1280x720 becomes after the upstream letterbox, used in
validation) and 640x640 (used by benchmark_latency.py).

Low-rank checkpoint tensors encode the factor sizes used to rebuild each convolution.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_model(yolop_root, weights):
    import torch
    sys.path.insert(0, str(yolop_root))
    from lib.config import cfg
    from lib.models import get_net
    model = get_net(cfg)
    if weights:
        from low_rank_conv import restore_low_rank_convs
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        state = ck["state_dict"] if "state_dict" in ck else ck
        restore_low_rank_convs(model, state)
        model.load_state_dict(state)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="checkpoint (optional; params/FLOPs do not depend on values)")
    ap.add_argument("--yolop-root", default=os.environ.get("YOLOP_ROOT", str(ROOT.parent / "yolop-original")))
    ap.add_argument("--sizes", default="640x384,640x640", help="comma-separated WxH list")
    ap.add_argument("--out", default=None, help="write results json here")
    args = ap.parse_args()

    import torch
    from torch.utils.flop_counter import FlopCounterMode

    model = build_model(Path(args.yolop_root).resolve(), args.weights)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_nonzero = sum(int((p != 0).sum()) for p in model.parameters())

    res = {
        "weights": args.weights,
        "params_M": round(n_params / 1e6, 3),
        "trainable_params_M": round(n_trainable / 1e6, 3),
        "nonzero_params_M": round(n_nonzero / 1e6, 3),  # useful for unstructured pruning
        "weights_file_MB": round(Path(args.weights).stat().st_size / 2**20, 1) if args.weights else None,
        "flops_convention": "GFLOPs = 2 x GMACs (torch.utils.flop_counter)",
        "gflops": {},
    }
    for s in args.sizes.split(","):
        w, h = (int(v) for v in s.lower().split("x"))
        fc = FlopCounterMode(display=False)
        with fc, torch.no_grad():
            model(torch.zeros(1, 3, h, w))
        res["gflops"][f"{w}x{h}"] = round(fc.get_total_flops() / 1e9, 2)

    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
