"""Build a fixed BDD100K subset in the directory layout expected by YOLOP's BddDataset.

Steps
1. Read the file listings of the four zips (images + det/da/ll annotations).
2. For each split, take the intersection of ids that exist in all four.
3. Sort the ids and draw a fixed-seed sample (random.Random(seed).sample).
4. Extract only the sampled files into:
       <out>/images/{train,val,val500}/<id>.jpg
       <out>/det_annotations/{train,val,val500}/<id>.json
       <out>/da_seg_annotations/{train,val,val500}/<id>.png
       <out>/ll_seg_annotations/{train,val,val500}/<id>.png

Sets: train (2000, from BDD train), val (50, from BDD val) and val500 (500, from BDD val,
drawn with the same seed so it contains the 50 val images).

If splits/<set>_ids.txt already exists it is reused as-is (so everyone trains/evaluates on
the same images). Pass --resample to draw again.

The images zip (5.3 GiB) can be a local file in --raw-dir, or, if it is absent, it is
read remotely with HTTP Range requests from --images-url (only the central directory
and the sampled members are transferred, ~200 MB for 2050 images).
"""
import argparse
import io
import json
import random
import re
import shutil
import struct
import threading
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

IMAGES_URL = "http://dl.yf.io/bdd100k/bdd100k_images_100k.zip"  # Berkeley mirror of the official BDD100K zip


def http_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise IOError(f"server ignored Range (status {r.status})")
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception:
            if attempt == 4:
                raise
    raise IOError("short read")


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP Range (enough for zipfile to read the directory)."""

    BLOCK = 1 << 20

    def __init__(self, url):
        self.url, self.pos, self.cache = url, 0, {}
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _block(self, b):
        if b not in self.cache:
            s = b * self.BLOCK
            self.cache[b] = http_range(self.url, s, min(s + self.BLOCK, self.size) - 1)
        return self.cache[b]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            b, o = divmod(self.pos + len(out), self.BLOCK)
            out += self._block(b)[o:o + n - len(out)]
        self.pos += n
        return bytes(out)

    def readinto(self, buf):
        d = self.read(len(buf))
        buf[:len(d)] = d
        return len(d)


def fetch_remote_member(url, info):
    """Download one zip member via a single Range request and decompress it."""
    extra_guess = 1024
    raw = http_range(url, info.header_offset, info.header_offset + 30 + extra_guess + info.compress_size - 1)
    sig, *_ = struct.unpack("<I", raw[:4])
    assert sig == 0x04034B50, "bad local header"
    n_len, x_len = struct.unpack("<HH", raw[26:30])
    start = 30 + n_len + x_len
    data = raw[start:start + info.compress_size]
    if len(data) < info.compress_size:  # extra field larger than guessed
        s = info.header_offset + start
        data = http_range(url, s, s + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_STORED:
        out = data
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        out = zlib.decompress(data, -15)
    else:
        raise ValueError(f"unsupported compression {info.compress_type}")
    if zlib.crc32(out) & 0xFFFFFFFF != info.CRC:
        raise IOError(f"CRC mismatch for {info.filename}")
    return out

ROOT = Path(__file__).resolve().parents[1]

# zip name -> (subset folder name, file extension)
ANN_ZIPS = {
    "det_annotations.zip": ("det_annotations", ".json"),
    "da_seg_annotations.zip": ("da_seg_annotations", ".png"),
    "ll_seg_annotations.zip": ("ll_seg_annotations", ".png"),
}
IMAGES_ZIP = "bdd100k_images_100k.zip"
SPLIT_RE = r"(?:^|/)(train|val)/([0-9a-f]{8}-[0-9a-f]{8})%s$"


def index_zip(z, ext):
    """Return {split: {id: ZipInfo}} for train/val members with the given extension."""
    pat = re.compile(SPLIT_RE % re.escape(ext))
    out = {"train": {}, "val": {}}
    for info in z.infolist():
        m = pat.search(info.filename)
        if m:
            out[m.group(1)][m.group(2)] = info
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "bdd_subset"))
    ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--n-val500", type=int, default=500,
                    help="size of the larger validation set 'val500' (superset of 'val'); 0 to skip")
    ap.add_argument("--resample", action="store_true", help="draw a new sample even if split files exist")
    ap.add_argument("--images-url", default=IMAGES_URL,
                    help="used only when the images zip is not present in --raw-dir")
    ap.add_argument("--threads", type=int, default=16, help="parallel range requests for remote images")
    args = ap.parse_args()

    raw, out, splits_dir = Path(args.raw_dir), Path(args.out_dir), Path(args.splits_dir)
    zips = {IMAGES_ZIP: ("images", ".jpg"), **ANN_ZIPS}
    for zn in ANN_ZIPS:
        if not (raw / zn).exists():
            raise SystemExit(f"missing {raw / zn}")
    remote_images = not (raw / IMAGES_ZIP).exists()

    print("indexing zips ..." + (f" (images zip read remotely from {args.images_url})" if remote_images else ""))
    handles = {zn: zipfile.ZipFile(raw / zn) for zn in ANN_ZIPS}
    handles[IMAGES_ZIP] = zipfile.ZipFile(HttpRangeFile(args.images_url) if remote_images else raw / IMAGES_ZIP)
    index = {zn: index_zip(handles[zn], ext) for zn, (_, ext) in zips.items()}

    # target folder name -> (source split inside the zips, sample size)
    targets = {"train": ("train", args.n_train), "val": ("val", args.n_val)}
    if args.n_val500:
        targets["val500"] = ("val", args.n_val500)
    split_files = {t: splits_dir / f"{t}_ids.txt" for t in targets}

    commons, stats = {}, {}
    for split in ("train", "val"):
        commons[split] = set.intersection(*(set(index[zn][split]) for zn in zips))
        stats[split] = {zn: len(index[zn][split]) for zn in zips}
        stats[split]["intersection"] = len(commons[split])

    chosen, drawn = {}, []
    for t, (split, n) in targets.items():
        if split_files[t].exists() and not args.resample:
            ids = split_files[t].read_text().split()
            missing = [i for i in ids if i not in commons[split]]
            if missing:
                raise SystemExit(f"{len(missing)} ids in {split_files[t]} not found in all zips")
            how = "reused"
        else:
            ids = random.Random(args.seed).sample(sorted(commons[split]), n)
            drawn.append(t)
            how = "drawn"
        chosen[t] = sorted(ids)
        print(f"{t}: source={split} intersection={len(commons[split])} using={len(ids)} ({how})")

    # val500 is drawn with the same seed, so its first n_val picks equal the 50-image val set
    # (random.sample is prefix-stable here); make that guarantee explicit.
    if "val500" in chosen and not set(chosen["val"]) <= set(chosen["val500"]):
        raise SystemExit("val500 does not contain the val (50) ids; refusing to continue")

    splits_dir.mkdir(parents=True, exist_ok=True)
    for t in drawn:
        split_files[t].write_text("\n".join(chosen[t]) + "\n")
    meta_path = splits_dir / "split_meta.json"
    if drawn or not meta_path.exists():
        meta = {
            "seed": args.seed,
            "method": "ids = random.Random(seed).sample(sorted(intersection), n); saved sorted",
            "sets": {t: {"file": split_files[t].name, "source_split": s, "n": len(chosen[t])}
                     for t, (s, _) in targets.items()},
            "val500_contains_val": "val500" in chosen and set(chosen["val"]) <= set(chosen["val500"]),
            "source_zips": list(zips),
            "images_source": args.images_url if remote_images else str(raw / IMAGES_ZIP),
            "member_counts": stats,
        }
        meta_path.write_text(json.dumps(meta, indent=2))

    # Make every subset folder contain EXACTLY the sampled files
    # (BddDataset enumerates da_seg_annotations/<split> to build its list).
    # Files already present with the right size are kept, so re-runs only fetch what is missing.
    for zn, (folder, ext) in zips.items():
        z = handles[zn]
        jobs = []
        for t, (split, _) in targets.items():
            dst_dir = out / folder / t
            dst_dir.mkdir(parents=True, exist_ok=True)
            want = {f"{i}{ext}" for i in chosen[t]}
            for f in dst_dir.iterdir():
                if f.name not in want:
                    f.unlink()
            for i in chosen[t]:
                info, dst = index[zn][split][i], dst_dir / f"{i}{ext}"
                if not (dst.exists() and dst.stat().st_size == info.file_size):
                    jobs.append((info, dst))
        if zn == IMAGES_ZIP and remote_images:
            done = [0]
            lock = threading.Lock()

            def grab(job):
                info, dst = job
                dst.write_bytes(fetch_remote_member(args.images_url, info))
                with lock:
                    done[0] += 1
                    if done[0] % 200 == 0:
                        print(f"  images {done[0]}/{len(jobs)}", flush=True)

            with ThreadPoolExecutor(args.threads) as ex:
                list(ex.map(grab, jobs))
        else:
            for info, dst in jobs:
                with z.open(info) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
        print(f"extracted {folder} ({len(jobs)} new files)")

    for folder, ext in zips.values():
        for t, ids in chosen.items():
            n = len(list((out / folder / t).glob(f"*{ext}")))
            assert n == len(ids), (folder, t, n)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
