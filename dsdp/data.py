"""Prepare the official LADOS and Oil Spill Drone splits from the public archives."""

import hashlib
import io
import os
import urllib.request
import zlib
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
import yaml
from PIL import Image

from .common import CFG, NAMES, OIL, contained, digest, fresh, key, read, write

SOURCES = {
    "lados": (
        "https://mklab.iti.gr/lados/LADOS.v2i.coco-segmentation.zip",
        "sha256",
        "452962ed030ac49bf6a0aab6da86ed0a6e9c569044d42b5d225c30b679a4072f",
        141215933,
    ),
    "port": (
        "https://zenodo.org/records/10555314/files/dataset.zip?download=1",
        "sha256",
        "e5f32437bfa42b1ec47d2e82dacbb1219e4e0f450fa9144f9b0a4de5be266a7e",
        1137552692,
    ),
}
EXPECTED = {
    "train": (2370, 1098, 1555),
    "valid": (675, 320, 471),
    "test": (343, 166, 201),
    "port": (254, 202, 216),
}


def fetch(folder, which):
    """Resume an interrupted transfer and validate against the public release."""
    dest = Path(folder)
    dest.mkdir(exist_ok=True, parents=True)
    for k in SOURCES if which == "both" else [which]:
        url, alg, h, n = SOURCES[k]
        name = dest / (k + ".zip")
        if name.exists():
            if digest(name, alg) != h:
                raise ValueError(f"Existing {name} fails the release checksum")
            continue
        part = name.with_suffix(".zip.part")
        off = part.stat().st_size if part.exists() else 0
        if off > n:
            raise ValueError(f"Invalid partial download {part}")
        while off < n:
            start = off
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "DSDP-YOLO/4.3.0 dataset fetcher",
                    "Accept-Encoding": "identity",
                    "Range": f"bytes={off}-{n - 1}",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status == 206:
                    if not resp.headers.get("Content-Range", "").startswith(f"bytes {off}-"):
                        raise IOError("Unexpected Content-Range")
                elif resp.status == 200:
                    off = start = 0
                else:
                    raise IOError(f"HTTP {resp.status}")
                with part.open("ab" if off else "wb") as f:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        if off + len(block) > n:
                            raise IOError("File length differs from public version")
                        f.write(block)
                        off += len(block)
            if off == start:
                raise IOError("Empty data from dataset host")
        if digest(part, alg) != h:
            raise ValueError(f"Invalid {alg} for {k}. Check source revision.")
        os.replace(part, name)
        print(name, h)


class Archive:
    """Read by member name. Never extract arbitrary paths from the ZIP."""

    def __init__(self, path):
        self.src = Path(path)
        self.z = None if self.src.is_dir() else ZipFile(self.src)
        names = (
            [p.relative_to(self.src).as_posix() for p in self.src.rglob("*") if p.is_file()]
            if self.z is None
            else [p.filename for p in self.z.infolist() if not p.is_dir()]
        )
        self.files = {}
        for name in names:
            part = PurePosixPath(name.replace("\\", "/"))
            if part.is_absolute() or ".." in part.parts or str(part) in self.files:
                raise ValueError("Malformed or duplicate input member")
            self.files[str(part)] = name

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.z is not None:
            self.z.close()

    def find(self, suffix):
        matches = [n for n in self.files if n == suffix or n.endswith("/" + suffix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one {suffix}, found {len(matches)}")
        return matches[0]

    def get(self, member):
        k = self.files[member]
        return self.z.read(k) if self.z is not None else contained(self.src, k).read_bytes()


def poly_box(seg, width, height):
    if not isinstance(seg, list) or not seg:
        raise ValueError("Expected nonempty COCO polygons")
    pts = []
    for poly in seg:
        if len(poly) < 6 or len(poly) % 2:
            raise ValueError("Malformed polygon")
        pts.append(np.asarray(poly, dtype=np.float64).reshape(-1, 2))
    xy = np.vstack(pts)
    lo = xy.min(0)
    hi = xy.max(0)
    if not np.isfinite(xy).all() or (lo < 0).any() or (hi > [width, height]).any() or (hi <= lo).any():
        raise ValueError("Degenerate or out-of-range source polygon")
    return [*lo.tolist(), *hi.tolist()]


def oil_regions(rgb, oil=(255, 0, 124)):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB mask")
    fg = cv2.inRange(rgb, tuple(oil), tuple(oil))
    _, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    return sorted([[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, _ in stats[1:]])


def normalized(box, w, h):
    x, y, r, b = box
    return [(x + r) / (2 * w), (y + b) / (2 * h), (r - x) / w, (b - y) / h]


def record(dest, split, idx, filename, raw, objects, dims=None):
    with Image.open(io.BytesIO(raw)) as im:
        shape = im.size
        ext = {"JPEG": "jpg", "PNG": "png"}[im.format]
        im.verify()
    if dims and dims != shape:
        raise ValueError(f"{filename}: {shape} vs {dims}")
    w, h = shape
    stem = f"{int(idx):06d}"
    image = f"images/{split}/{stem}.{ext}"
    label = f"labels/{split}/{stem}.txt"
    vals = []
    for a in objects:
        vals.append(str(a["cls"]) + " " + " ".join(f"{x:.12g}" for x in normalized(a["xyxy"], w, h)))
    for rel in (image, label):
        (dest / rel).parent.mkdir(exist_ok=True, parents=True)
    with (dest / image).open("xb") as f:
        f.write(raw)
    (dest / label).write_bytes("".join(s + "\n" for s in vals).encode())
    return dict(
        id=int(idx),
        file=filename,
        image=image,
        label=label,
        width=w,
        height=h,
        sha256=hashlib.sha256(raw).hexdigest(),
        label_sha256=digest(dest / label),
        size=len(raw),
        crc32=zlib.crc32(raw),
        objects=objects,
    )


def lados_rows(a, dest, split):
    import json

    name = a.find(split + "/_annotations.coco.json")
    root = PurePosixPath(name).parent
    ann = json.loads(a.get(name))
    by_name = {s.casefold(): i for i, s in enumerate(NAMES[:5])}
    cats = {int(k["id"]): by_name.get(k["name"].strip().casefold()) for k in ann["categories"]}
    if any(cats.get(i + 1) != i for i in range(5)):
        raise ValueError(f"{split}: not the expected LADOS v2 foreground IDs: {cats}")
    images = {im["id"]: im for im in ann["images"]}
    if len(images) != len(ann["images"]):
        raise ValueError("Duplicate image ID")
    groups = defaultdict(list)
    ids = set()
    for obj in ann["annotations"]:
        im = images[obj["image_id"]]
        cls = cats[obj["category_id"]]
        if cls is None or obj["id"] in ids or obj.get("iscrowd"):
            raise ValueError(f"Unexpected category, duplicate annotation or crowd: {obj['id']}")
        ids.add(obj["id"])
        box = poly_box(obj["segmentation"], im["width"], im["height"])
        groups[im["id"]].append(dict(cls=cls, xyxy=box, ann=obj["id"]))
    rows = []
    for i, im in sorted(images.items()):
        fn = im["file_name"]
        raw = a.get(str(root / fn))
        rows.append(record(dest, split, i, fn, raw, groups[i], (im["width"], im["height"])))
    return rows


def port_rows(a, dest):
    colors = a.get(a.find("label_colors.txt")).decode("utf-8-sig").splitlines()
    cols = [tuple(map(int, r.split()[:3])) for r in colors if r.strip().lower().endswith(" oil")]
    if cols != [(255, 0, 124)]:
        raise ValueError("Unexpected oil colour mapping")

    def collect(folder):
        found = {}
        for member in a.files:
            p = PurePosixPath(member)
            if p.parts[-3:-1] == ("test", folder) and p.suffix.casefold() in [".jpg", ".png", ".jpeg"]:
                if p.stem in found:
                    raise ValueError(f"Duplicate stem: {p.stem}")
                found[p.stem] = member
        return found

    imgs, masks = collect("images"), collect("masks")
    if not imgs or imgs.keys() != masks.keys():
        raise ValueError("Image and mask test stems must match bijectively")
    rows = []
    for i, stem in enumerate(sorted(imgs)):
        m = a.get(masks[stem])
        with Image.open(io.BytesIO(m)) as im:
            dims = im.size
            regions = oil_regions(np.array(im.convert("RGB")), cols[0])
        objects = [dict(cls=OIL, ann=j, xyxy=q) for j, q in enumerate(regions)]
        row = record(dest, "port", i, PurePosixPath(imgs[stem]).name, a.get(imgs[stem]), objects, dims)
        row["mask_sha256"] = hashlib.sha256(m).hexdigest()
        rows.append(row)
    return rows


def counts(rows):
    n = Counter(sum(obj["cls"] == OIL for obj in r["objects"]) for r in rows)
    return (len(rows), len(rows) - n[0], sum(k * v for k, v in n.items()))


def prepare(lados, port, out):
    dest = fresh(out)
    data = {}
    with Archive(lados) as a:
        for split in ["train", "valid", "test"]:
            data[split] = lados_rows(a, dest, split)
    if port:
        with Archive(port) as a:
            data["port"] = port_rows(a, dest)
    manifest = {"names": NAMES, "oil_index": OIL, "splits": {}}
    public = read(CFG / "public_splits.json")
    if NAMES != public["names"] or OIL != public["oil_index"]:
        raise ValueError("Detector labels and the public class mapping differ")
    for split, rows in data.items():
        cnt = counts(rows)
        if cnt != EXPECTED[split]:
            raise ValueError(f"Incorrect {split} split: {cnt}, expected {EXPECTED[split]}")
        if key(rows) != public["splits"][split]["hash"]:
            raise ValueError(f"Source files or annotations differ from the official {split} split")
        write(dest / (split + ".json"), rows)
        manifest["splits"][split] = dict(counts=cnt, hash=key(rows))
        print(split, cnt)
    write(dest / "manifest.json", manifest)
    # The project loaders resolve rows relative to this directory.
    y = {
        "train": "images/train",
        "val": "images/valid",
        "test": "images/test",
        "nc": len(NAMES),
        "names": NAMES,
    }
    (dest / "lados.yaml").write_text(yaml.safe_dump(y, sort_keys=False), encoding="utf8")
    return manifest


def rows_for(dest, split, verify=False):
    dest = Path(dest)
    meta = read(dest / "manifest.json")
    if meta["names"] != NAMES or meta["oil_index"] != OIL:
        raise ValueError("Class mapping mismatch")
    if split not in meta["splits"]:
        raise ValueError(f"Missing {split} data. Check the prepare command.")
    public = read(CFG / "public_splits.json")
    if meta["splits"][split] != public["splits"][split]:
        raise ValueError(
            f"Unexpected {split} manifest. Prepare the specified official version before running the study."
        )
    rows = read(dest / (split + ".json"))
    if key(rows) != meta["splits"][split]["hash"] or counts(rows) != EXPECTED[split]:
        raise ValueError(f"Index verification failed for {split}")
    if verify:
        for r in rows:
            for file, sha in [("image", "sha256"), ("label", "label_sha256")]:
                if digest(contained(dest, r[file])) != r[sha]:
                    raise ValueError(f"File integrity failed: {r[file]}")
    return rows


def fingerprint(dest, splits):
    s = read(Path(dest) / "manifest.json")["splits"]
    return key({k: s[k] for k in splits})
