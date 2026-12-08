"""Pack data/bdd_subset (images + 3 kinds of labels) into one zip for private sharing with teammates.

  python scripts/pack_subset.py            # -> dist/yolop_bdd_subset_seed42.zip

The zip extracts to `data/bdd_subset/...` when unzipped in the project root, and includes the
BDD100K license (required when redistributing) and the split lists. For educational use only;
share privately (e.g. a Google Drive link to teammates), do NOT publish it.
"""
import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ["images", "det_annotations", "da_seg_annotations", "ll_seg_annotations"]
SETS = {"train": "train_ids.txt", "val": "val_ids.txt", "val500": "val500_ids.txt"}
EXT = {"images": ".jpg", "det_annotations": ".json", "da_seg_annotations": ".png", "ll_seg_annotations": ".png"}

NOTE = """YOLOP baseline - fixed BDD100K subset (seed 42)
=================================================

Contents (unzip in the yolop-baseline project folder; files go to data/bdd_subset/):
  images/{train,val,val500}               BDD100K 100k images (1280x720 jpg)
  det_annotations/{train,val,val500}      object detection labels (json, from YOLOP authors)
  da_seg_annotations/{train,val,val500}   drivable-area masks (png, from YOLOP authors)
  ll_seg_annotations/{train,val,val500}   lane-line masks (png, from YOLOP authors)

  train  = 2000 images (BDD train split)  -> splits/train_ids.txt
  val500 =  500 images (BDD val split)    -> splits/val500_ids.txt   (main evaluation set)
  val    =   50 images (subset of val500) -> splits/val_ids.txt      (quick check)

Sources: images from the BDD100K 100k image zip (Berkeley mirror http://dl.yf.io/bdd100k/),
labels from the YOLOP authors' Google Drive (see the project README).

License: BDD100K is licensed by UC Berkeley for educational, research and not-for-profit use
(see BDD100K_LICENSE.txt, which must accompany any copy). Share only privately within the
course team. Do not upload this data to a public repository.
"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=str(ROOT / "data" / "bdd_subset"))
    ap.add_argument("--license", default=str(ROOT / "data" / "raw" / "BDD100K_LICENSE.txt"))
    ap.add_argument("--out", default=str(ROOT / "dist" / "yolop_bdd_subset_seed42.zip"))
    args = ap.parse_args()

    subset, out = Path(args.subset), Path(args.out)
    if not Path(args.license).exists():
        raise SystemExit(f"license file missing: {args.license}")

    # check the folders contain exactly the listed ids before packing
    files = []
    for s, list_name in SETS.items():
        ids = (ROOT / "splits" / list_name).read_text().split()
        for folder in FOLDERS:
            d = subset / folder / s
            have = sorted(p.name for p in d.iterdir())
            want = sorted(i + EXT[folder] for i in ids)
            if have != want:
                raise SystemExit(f"{d} does not match splits/{list_name}; run prepare_subset.py first")
            files += [d / n for n in want]

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("data/bdd_subset/README_DATA.txt", NOTE)
        z.write(args.license, "data/bdd_subset/BDD100K_LICENSE.txt")
        for list_name in [*SETS.values(), "split_meta.json"]:
            z.write(ROOT / "splits" / list_name, f"data/bdd_subset/splits/{list_name}")
        for f in files:
            # jpg/png are already compressed; store them, deflate the json labels
            ct = zipfile.ZIP_DEFLATED if f.suffix == ".json" else zipfile.ZIP_STORED
            z.write(f, f.relative_to(ROOT).as_posix(), compress_type=ct)

    digest = sha256(out)
    (out.parent / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n")
    print(f"{out}  {out.stat().st_size / 2**20:.1f} MB  {len(files)} data files")
    print(f"SHA256 {digest}")


if __name__ == "__main__":
    main()
