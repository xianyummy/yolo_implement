"""Fine-tune the original YOLOP (hustvl/YOLOP) on a fixed BDD100K subset.

This wrapper re-uses upstream `lib.core.function.train` / `validate` without editing
upstream files, and works around these upstream issues:
  * MODEL.PRETRAINED would also restore `epoch` (=240) and the optimizer -> we only
    load `state_dict` and always start at epoch 1.
  * num_warmup = max(3 * num_batch, 1000) would keep a small run in warm-up forever
    -> warm-up length is set explicitly with --warmup-iters.
  * torch>=2.6 torch.load(weights_only=True) -> weights_only=False for the author ckpt.
  * GPUS / WORKERS / TEST.PLOTS are overridden in configs/baseline.yaml.
  * BddDataset keeps a `Path.iterdir()` generator that cannot be pickled for Windows
    DataLoader workers -> cleared after the dataset is built.
  * build_targets clamps an int tensor with float bounds (fails on new PyTorch)
    -> patched at runtime by scripts/compat.py.

Usage
  python scripts/train_baseline.py                      # train + validate every epoch
  python scripts/train_baseline.py --eval-only --weights runs/<run>/epoch-5.pth
  python scripts/train_baseline.py --eval-only --weights runs/<run>/epoch-5.pth --test-set val500
"""
import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--yolop-root", default=os.environ.get("YOLOP_ROOT", str(ROOT.parent / "yolop-original")),
                    help="checkout of https://github.com/hustvl/YOLOP (env YOLOP_ROOT)")
    ap.add_argument("--weights", default=None, help="init weights (default: <yolop-root>/weights/End-to-end.pth)")
    ap.add_argument("--out", default=None, help="run directory (default: runs/baseline_<timestamp>)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup-iters", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=None, help="override TRAIN.END_EPOCH")
    ap.add_argument("--subset-train", type=int, default=0, help="smoke test: use first N train images")
    ap.add_argument("--subset-val", type=int, default=0, help="smoke test: use first N val images")
    ap.add_argument("--test-set", default=None,
                    help="validation folder under data/bdd_subset/*: 'val' (50, default) or 'val500' (500)")
    ap.add_argument("--half", action="store_true", help="run FP16 model inference during evaluation")
    ap.add_argument("--fuse-conv-bn", action="store_true", help="fold Conv + BatchNorm at evaluation time")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-initial-eval", action="store_true", help="do not evaluate the init weights first")
    ap.add_argument("--low-rank-budget", type=int, help="factor large convolutions to fit this parameter limit")
    ap.add_argument("--corrected-seg-loss", action="store_true", help="supervise segmentation logits and use lane Dice")
    ap.add_argument("--distill-weight", type=float, default=0.0, help="teacher loss weight for low-rank training")
    ap.add_argument("--teacher-weights", help="original teacher checkpoint for a saved student")
    ap.add_argument("--lane-only", action="store_true", help="fine-tune only the lane branch of a saved student")
    return ap.parse_args()


def main():
    args = parse_args()
    if (args.half or args.fuse_conv_bn) and not args.eval_only:
        raise ValueError("--half and --fuse-conv-bn require --eval-only.")
    if args.low_rank_budget is not None and (args.low_rank_budget <= 0 or args.eval_only or args.lane_only):
        raise ValueError("Use a positive --low-rank-budget for independent low-rank training.")
    if not math.isfinite(args.distill_weight) or args.distill_weight < 0 or (
            args.distill_weight and not (args.low_rank_budget or args.teacher_weights)):
        raise ValueError("Use a finite, nonnegative distillation weight with a student model.")
    if args.teacher_weights and (args.eval_only or not args.distill_weight):
        raise ValueError("--teacher-weights requires training with a positive --distill-weight.")
    if args.lane_only and (args.eval_only or not args.corrected_seg_loss):
        raise ValueError("Use --lane-only with a saved checkpoint and --corrected-seg-loss.")
    yolop_root = Path(args.yolop_root).resolve()
    if not (yolop_root / "lib" / "core" / "function.py").exists():
        raise SystemExit(f"YOLOP source not found at {yolop_root}")
    sys.path.insert(0, str(yolop_root))
    # Windows DataLoader workers are spawned fresh: they need PYTHONPATH to import upstream `lib`
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(yolop_root), os.environ.get("PYTHONPATH")]))

    import numpy as np
    import torch
    import torchvision.transforms as T
    from tensorboardX import SummaryWriter

    import lib.dataset as dataset
    from lib.config import cfg
    from lib.core.function import train, validate
    from lib.core.loss import get_loss
    from lib.models import get_net
    from lib.utils import DataLoaderX
    from lib.utils.utils import get_optimizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import compat
    compat.apply()  # int clamp bounds in build_targets (newer PyTorch)

    # ---------------- config ----------------
    cfg.defrost()
    from yacs.config import CfgNode
    with open(args.cfg, encoding="utf-8-sig") as f:  # explicit encoding: cp950 default on zh-TW Windows
        cfg.merge_from_other_cfg(CfgNode.load_cfg(f.read()))
    for k in ("DATAROOT", "LABELROOT", "MASKROOT", "LANEROOT"):
        p = Path(cfg.DATASET[k])
        cfg.DATASET[k] = str(p if p.is_absolute() else (ROOT / p).resolve())
    if args.epochs is not None:
        cfg.TRAIN.END_EPOCH = args.epochs
    if args.test_set:
        cfg.DATASET.TEST_SET = args.test_set
    cfg.freeze()

    run_name = ("eval_" if args.eval_only else "baseline_") + time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) if args.out else ROOT / cfg.LOG_DIR / run_name
    out.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("yolop_baseline")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s")
    for h in (logging.FileHandler(out / "train.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK

    assert torch.cuda.is_available(), "CUDA not available"
    device = torch.device("cuda:0")
    logger.info(f"torch {torch.__version__} | cuda {torch.version.cuda} | {torch.cuda.get_device_name(0)}")
    logger.info(f"args: {vars(args)}")
    (out / "config_used.yaml").write_text(cfg.dump(), encoding="utf-8")

    # ---------------- model ----------------
    model = get_net(cfg)
    weights = Path(args.weights) if args.weights else yolop_root / "weights" / "End-to-end.pth"
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    from low_rank_conv import restore_low_rank_convs, shrink_convolutions
    restore_low_rank_convs(model, state)
    model.load_state_dict(state)
    if args.low_rank_budget is not None:
        with torch.random.fork_rng(devices=[]):
            low_rank = shrink_convolutions(model, args.low_rank_budget)
        logger.info(f"Low-rank model: {sum(p.numel() for p in model.parameters())} parameters; {low_rank}")
        (out / "low_rank.json").write_text(json.dumps(low_rank, indent=2), encoding="utf-8")
    distiller = None
    if args.distill_weight:
        from distillation import TeacherTargets
        with torch.random.fork_rng(devices=[]):
            teacher = get_net(cfg)
        teacher_state = state
        if args.teacher_weights:
            teacher_state = torch.load(args.teacher_weights, map_location="cpu", weights_only=True)["state_dict"]
        teacher.load_state_dict(teacher_state)
        if args.lane_only:
            layers = (34, 36, 39)
        elif args.teacher_weights:
            layers = (5, 16, 20, 23, 34, 36, 39)
        else:
            layers = (7, 9, 17, 20, 23, 25, 34)
        distiller = TeacherTargets(teacher.to(device), args.distill_weight, student=model,
                                  feature_layers=layers, lane_only=args.lane_only,
                                  lane_detail=bool(args.teacher_weights and not args.lane_only))
        model.register_forward_pre_hook(distiller.capture)
    if args.lane_only:
        first, last = 34, model.seg_out_idx[1]
        model.requires_grad_(False)
        model.model[first:last + 1].requires_grad_(True)

        def keep_other_branches_in_eval(m, _inputs):
            if m.training:
                for index, layer in enumerate(m.model):
                    # The detection criterion consumes raw heads in training mode.
                    if index != m.detector_index and not first <= index <= last:
                        layer.eval()

        model.register_forward_pre_hook(keep_other_branches_in_eval)
    if args.fuse_conv_bn:
        from inference_fusion import fuse_yolop_conv_bn
        logger.info(f"Fused Conv/BatchNorm pairs: {fuse_yolop_conv_bn(model.eval())}")
    model = model.to(device)
    if args.half:
        model.half()
        # Match the benchmark: FP16 inference and FP32 postprocessing.
        model.register_forward_pre_hook(lambda _, inputs: (inputs[0].half(),))

        def cast_eval_outputs(_model, _inputs, outputs):
            (boxes, raw_heads), da, ll = outputs
            return (boxes.float(), [head.float() for head in raw_heads]), da.float(), ll.float()

        model.register_forward_hook(cast_eval_outputs)
    logger.info(f"loaded state_dict from {weights} (ckpt epoch={ckpt.get('epoch') if isinstance(ckpt, dict) else None}; "
                f"epoch/optimizer NOT restored)")
    model.gr = 1.0
    model.nc = 1

    # ---------------- data ----------------
    tf = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    bs = cfg.TRAIN.BATCH_SIZE_PER_GPU * len(cfg.GPUS)
    val_ds = dataset.BddDataset(cfg=cfg, is_train=False, inputsize=cfg.MODEL.IMAGE_SIZE, transform=tf)
    # upstream keeps a consumed `Path.iterdir()` generator; it cannot be pickled for Windows (spawn) workers
    val_ds.mask_list = None
    val_set = torch.utils.data.Subset(val_ds, range(args.subset_val)) if args.subset_val else val_ds
    val_loader = DataLoaderX(val_set, batch_size=cfg.TEST.BATCH_SIZE_PER_GPU * len(cfg.GPUS), shuffle=False,
                             num_workers=cfg.WORKERS, pin_memory=cfg.PIN_MEMORY,
                             collate_fn=dataset.AutoDriveDataset.collate_fn)
    logger.info(f"val images: {len(val_set)}")

    if args.corrected_seg_loss:
        from segmentation_loss import CorrectedMultiTaskLoss
        criterion = CorrectedMultiTaskLoss(model, cfg, device)
    else:
        criterion = get_loss(cfg, device=device)
    writer = SummaryWriter(log_dir=str(out / "tb"))
    writer_dict = {"writer": writer, "train_global_steps": 0, "valid_global_steps": 0}
    history = []

    def run_val(epoch):
        t0 = time.time()
        da, ll, det, vloss, _, times = validate(epoch, cfg, val_loader, val_ds, model, criterion,
                                                str(out), str(out / "tb"), writer_dict, logger, device, -1)
        rec = {
            "epoch": epoch,
            "val_loss": float(vloss),
            "det_P": float(det[0]), "det_R": float(det[1]),
            "det_mAP50": float(det[2]), "det_mAP50_95": float(det[3]),
            "da_acc": float(da[0]), "da_IoU": float(da[1]), "da_mIoU": float(da[2]),
            "ll_acc": float(ll[0]), "ll_IoU": float(ll[1]), "ll_mIoU": float(ll[2]),
            "val_seconds": round(time.time() - t0, 1),
        }
        logger.info("VAL " + json.dumps(rec))
        return rec

    if args.eval_only:
        rec = run_val(0)
        rec["weights"] = str(weights)
        rec["test_set"] = cfg.DATASET.TEST_SET
        rec["n_val_images"] = len(val_set)
        rec["fused_conv_bn"] = args.fuse_conv_bn
        rec["precision"] = "fp16" if args.half else "fp32"
        (out / "metrics.json").write_text(json.dumps(rec, indent=2))
        logger.info(f"done -> {out}")
        return

    train_ds = dataset.BddDataset(cfg=cfg, is_train=True, inputsize=cfg.MODEL.IMAGE_SIZE, transform=tf)
    train_ds.mask_list = None
    train_set = torch.utils.data.Subset(train_ds, range(args.subset_train)) if args.subset_train else train_ds
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoaderX(train_set, batch_size=bs, shuffle=cfg.TRAIN.SHUFFLE, generator=g,
                               num_workers=cfg.WORKERS, pin_memory=cfg.PIN_MEMORY,
                               collate_fn=dataset.AutoDriveDataset.collate_fn)
    num_batch = len(train_loader)
    logger.info(f"train images: {len(train_set)} | batch {bs} | iters/epoch {num_batch} | "
                f"warmup iters {args.warmup_iters} | epochs {cfg.TRAIN.END_EPOCH}")

    # record the per-iteration training loss through the criterion
    train_losses = []
    kd_losses = []

    class LossRecorder:
        def __call__(self, outputs, target, shapes, m):
            total, heads = criterion(outputs, target, shapes, m)
            if m.training:
                if distiller is not None:
                    kd_loss = distiller.loss(outputs)
                    kd_losses.append(float(kd_loss.detach()))
                    total = total + kd_loss
                train_losses.append(float(total.detach()))
            return total, heads

    optimizer = get_optimizer(cfg, model)
    E = cfg.TRAIN.END_EPOCH
    lf = lambda x: ((1 + math.cos(x * math.pi / E)) / 2) * (1 - cfg.TRAIN.LRF) + cfg.TRAIN.LRF
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    if not args.skip_initial_eval:
        history.append(run_val(0))  # author weights, before fine-tuning

    t_train = time.time()
    for epoch in range(1, E + 1):
        train_losses.clear()
        kd_losses.clear()
        t0 = time.time()
        train(cfg, train_loader, model, LossRecorder(), optimizer, scaler, epoch, num_batch,
              args.warmup_iters, writer_dict, logger, device, -1)
        lr_used = optimizer.param_groups[0]["lr"]
        lr_scheduler.step()
        train_sec = time.time() - t0
        rec = run_val(epoch)
        rec.update({"train_loss": float(np.mean(train_losses)), "lr_end_of_epoch": lr_used,
                    "train_seconds": round(train_sec, 1)})
        if kd_losses:
            rec["distillation_loss"] = float(np.mean(kd_losses))
        history.append(rec)
        ckpt_path = out / f"epoch-{epoch}.pth"
        torch.save({"epoch": epoch, "model": "YOLOP", "state_dict": model.state_dict()}, ckpt_path)
        logger.info(f"epoch {epoch}: train_loss {rec['train_loss']:.4f}  lr {lr_used:.2e}  "
                    f"train {train_sec:.0f}s  -> {ckpt_path.name}")
        (out / "metrics.json").write_text(json.dumps(history, indent=2))

    torch.save({"epoch": E, "model": "YOLOP", "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict()}, out / "last_full.pth")
    logger.info(f"total train+val time {time.time() - t_train:.0f}s | done -> {out}")
    writer.close()


if __name__ == "__main__":
    main()
