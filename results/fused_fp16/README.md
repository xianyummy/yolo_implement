# YOLOP deployment checkpoint: Conv–BN fusion + FP16

Selected configuration: original YOLOP architecture, original epoch-5 checkpoint, Conv–BN folding, and FP16 inference. Fold 75 Conv/BN pairs in FP32 before casting the model to FP16. NMS and mask postprocessing use FP32. Use the existing baseline data and weights described in the [project README](../../README.md).

## Paired evaluation

| Configuration | Detection mAP@0.5 | Drivable area IoU | Lane line IoU | End-to-end median |
|---|---:|---:|---:|---:|
| Fused FP32 | 0.76490 | 0.84974 | 0.26154 | 19.22 ms |
| Fused FP16 | 0.76498 | 0.84988 | 0.26200 | 17.65 ms |

All three metrics meet the maximum allowed drop of 0.005 on the 500-image validation set. End-to-end latency decreased by 8.2% in this paired comparison. FP16 rounds: 17.72, 16.96, and 17.65 ms. FP32 rounds: 19.22, 19.44, and 19.00 ms. The historical fused FP32 result of 18.14 ms is from a separate session. The original fused FP16 configuration was also remeasured at 17.62 ms and 16.59 ms in later comparison sessions. Individual rounds are saved with their respective experiment data.

Environment: RTX 3060 Ti, PyTorch 2.7.1+cu128, 640×640, batch 1, 30 warm-up iterations and 300 timed iterations per round. The timing statistic is the median of the three per-round medians. End-to-end timing excludes JPEG decoding. The original checkpoint is 30.6 MiB, has 7.941M parameters and requires 30.82 GFLOPs at 640×640. Fusion and FP16 here are runtime options applied after loading that checkpoint.

## Reproduce

Set up the baseline environment, dataset and released weights using the project README. From the project root:

    .\.venv-cuda\Scripts\python.exe scripts\train_baseline.py --eval-only --test-set val500 --weights release\yolop_baseline_bdd2k_e5.pth --fuse-conv-bn --half --out runs\fusion-fp16-val500
    .\.venv-cuda\Scripts\python.exe scripts\benchmark_latency.py --weights release\yolop_baseline_bdd2k_e5.pth --fuse-conv-bn --half --out runs\fusion-fp16-latency.json

Omit `--half` for the fused FP32 comparison. Interleave both modes in each timing round.
