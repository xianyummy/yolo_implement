"""Print metrics as Markdown tables.

  python scripts/summarize_results.py runs/baseline_2000x5           # per-epoch table of a training run
  python scripts/summarize_results.py runs/val500_author runs/val500_e5   # one row per eval-only run
  python scripts/summarize_results.py runs/eval_x --latency runs/latency.json
"""
import argparse
import json
from pathlib import Path

HEAD = ("| {label} | Val loss | Det mAP@0.5 | Det mAP@0.5:0.95 | Det P | Det R | DA IoU | DA mIoU | LL IoU | LL Acc |"
        "{extra}")


def row(label, r, extra=""):
    return (f"| {label} | {r['val_loss']:.4f} | {r['det_mAP50']:.4f} | {r['det_mAP50_95']:.4f} | "
            f"{r['det_P']:.4f} | {r['det_R']:.4f} | {r['da_IoU']:.4f} | {r['da_mIoU']:.4f} | "
            f"{r['ll_IoU']:.4f} | {r['ll_acc']:.4f} |{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories containing metrics.json")
    ap.add_argument("--latency", default=None, help="latency json from benchmark_latency.py")
    args = ap.parse_args()

    loaded = [(Path(d), json.loads((Path(d) / "metrics.json").read_text())) for d in args.runs]

    evals = [(d, m) for d, m in loaded if isinstance(m, dict)]
    trains = [(d, m) for d, m in loaded if isinstance(m, list)]

    if evals:
        print(HEAD.format(label="Eval run（權重 / 驗證集）", extra=""))
        print("|---" * 10 + "|")
        for d, m in evals:
            label = f"{d.name}（{Path(m['weights']).name} / {m.get('test_set', 'val')}，{m.get('n_val_images', '?')} 張）"
            print(row(label, m))
        print()

    for d, hist in trains:
        print(f"**{d.name}**")
        print(HEAD.format(label="Epoch", extra=" Train loss | LR（epoch 結束） | 訓練秒數 |"))
        print("|---" * 13 + "|")
        for r in hist:
            ep = "0（作者權重）" if r["epoch"] == 0 else str(r["epoch"])
            tl = f"{r['train_loss']:.4f}" if "train_loss" in r else "—"
            lr = f"{r['lr_end_of_epoch']:.2e}" if "lr_end_of_epoch" in r else "—"
            ts = f"{r['train_seconds']:.0f}" if "train_seconds" in r else "—"
            print(row(ep, r, f" {tl} | {lr} | {ts} |"))
        print()

    if args.latency:
        lat = json.loads(Path(args.latency).read_text())
        print(f"Latency: {lat['gpu']}, {lat['precision']}, input {lat['input']}, batch {lat['batch_size']}, "
              f"warmup {lat['warmup']}, iters {lat['iters']}")
        for k in ("forward_only", "end_to_end"):
            v = lat[k]
            print(f"  {k}: mean {v['mean_ms']} ms | median {v['median_ms']} ms | p90 {v['p90_ms']} ms | "
                  f"{v['fps_from_median']} FPS")


if __name__ == "__main__":
    main()
