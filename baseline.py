import argparse
import random
from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.utils import ROOT
from ultralytics.utils.downloads import safe_download

PROJECT = Path(__file__).resolve().parent
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
DATA_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def prepare_data(assets):
    dataset = assets / "coco128"
    images_dir = dataset / "images" / "train2017"
    if not images_dir.is_dir():
        safe_download(DATA_URL, dir=assets, unzip=True, delete=False)
    images = sorted(images_dir.glob("*.jpg"))
    if len(images) != 128:
        raise RuntimeError(f"Expected 128 COCO128 images, found {len(images)} in {images_dir}")

    random.Random(42).shuffle(images)
    config_file = ROOT / "cfg/datasets/coco128.yaml"
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    for split, members in (("train", images[32:]), ("val", images[:32])):
        listing = dataset / f"{split}.txt"
        listing.write_text(
            "".join(f"./images/train2017/{image.name}\n" for image in members),
            encoding="utf-8",
        )
        config[split] = listing.name

    config["path"] = dataset.as_posix()
    config.pop("download", None)
    path = assets / "coco128-split.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description="Evaluate the YOLO26n baseline on COCO128.")
    parser.add_argument("--assets-dir", type=Path, default=PROJECT / "assets")
    args = parser.parse_args()

    assets = args.assets_dir.resolve()
    assets.mkdir(parents=True, exist_ok=True)
    weights = assets / "yolo26n.pt"
    if not weights.is_file():
        safe_download(WEIGHTS_URL, file=weights)

    data = prepare_data(assets)
    metrics = YOLO(weights).val(
        data=str(data), imgsz=160, device="cpu", batch=4, workers=0,
        project=str(PROJECT / "runs"), name="baseline",
    )
    print(f"mAP50-95={metrics.box.map:.4f} | "
          f"inference={metrics.speed['inference']:.2f} ms/image | "
          f"checkpoint={weights.stat().st_size / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
