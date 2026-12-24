"""Checks on the public data. No test observations are removed by these audits."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .common import OIL, csv_out, fresh, write
from .data import counts, rows_for


def phash(gray):
    basis = np.cos(np.arange(8)[:, None] * (np.arange(32) + 0.5)[None, :] * np.pi / 32) / 4
    basis[0] /= np.sqrt(2)
    v = (basis @ gray @ basis.T).reshape(-1, 64)[:, 1:]
    v[np.abs(v) < 1e-10] = 0
    return np.packbits(v > np.median(v, axis=1, keepdims=True), axis=1).copy().view(np.uint64).ravel()


def closest(a, b):
    variants = [phash(x) for x in (b, b[:, ::-1, :], b[:, :, ::-1], b[:, ::-1, ::-1])]
    left = phash(a)
    lookup = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)
    dists = []
    for x in variants:
        pairs = (left[:, None] ^ x[None, :]).view(np.uint8).reshape(len(a), len(b), 8)
        dists.append(lookup[pairs].sum(2, dtype=np.int16))
    return np.minimum.reduce(dists)


def sensitivity(rows):
    for row in rows:
        for obj in row["objects"]:
            if obj["cls"] != OIL:
                continue
            x, y, r, b = obj["xyxy"]
            s = min((r - x) * 640 / row["width"], (b - y) * 640 / row["height"])
            iou = max(0.0, s - 1) / (s + 1) if s >= 1 else 0.0
            yield dict(image_id=row["id"], annotation_id=obj["ann"], short_side=s, iou=iou)


def audit(dataset, out, strict=True):
    data = Path(dataset)
    dest = fresh(out)
    names = ["train", "valid", "test"]
    rows = {k: rows_for(data, k, True) for k in names}
    if (data / "port.json").exists():
        rows["port"] = rows_for(data, "port", True)
    info = {"counts": {k: counts(x) for k, x in rows.items()}}
    seen = defaultdict(list)
    pairs = []
    lados = []
    port = []
    crc = set()
    hits = []
    for k, group in rows.items():
        for row in group:
            with Image.open(data / row["image"]) as img:
                small = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), np.float64)
                signature = (row["size"], row["crc32"])
                if k == "port":
                    if signature in crc:
                        hits.append(row["file"])
                    port.append(small)
                    continue
                crc.add(signature)
                lados.append(small)
                rgb = np.array(img.convert("RGB"))
            h = hashlib.sha256(rgb.tobytes()).digest()
            flip = hashlib.sha256(rgb[::-1].tobytes()).digest()
            objs = sum(a["cls"] == OIL for a in row["objects"])
            for prev, idx, num in seen[flip]:
                if prev != k:
                    pairs.append(dict(first=prev, id1=idx, oil1=num, second=k, id2=row["id"], oil2=objs))
            seen[h].append((k, row["id"], objs))
    csv_out(dest / "flip_pairs.csv", pairs, ["first", "id1", "oil1", "second", "id2", "oil2"])
    cross = {}
    for first, second in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        select = [r for r in pairs if r["first"] == first and r["second"] == second]
        n = {r["id2"]: r["oil2"] for r in select}
        cross[first + "_" + second] = [len(n), sum(x > 0 for x in n.values()), sum(n.values())]
    info["flip_later_images_positive_instances"] = cross
    diffs = [p for p in pairs if p["first"] == "train" and p["second"] == "test" and p["oil1"] != p["oil2"]]
    info["annotation_count_disagreements_train_test"] = diffs
    q = list(sensitivity(rows["valid"]))
    csv_out(dest / "localization.csv", q)
    info["shift"] = {
        "n": len(q),
        "lt_50": sum(i["iou"] < 0.50 for i in q),
        "lt_90": sum(i["iou"] < 0.9 for i in q),
        "lt_95": sum(i["iou"] < 0.95 for i in q),
        "examples_below95_total": {
            str(j): [
                sum(i["image_id"] == j and i["iou"] < 0.95 for i in q),
                sum(i["image_id"] == j for i in q),
            ]
            for j in [265, 212, 284]
        },
    }
    # Derive audit quantities directly from the manifest available to this run.
    checks = {
        "complete_reference_set": len(q) == info["counts"]["valid"][2],
        "valid_localization": all(0 <= obs["iou"] <= 1 and obs["short_side"] > 0 for obs in q),
        "complete_lados": len(lados) == sum(len(rows[s]) for s in names),
    }
    train_ids = {p["id2"] for p in pairs if p["first"] == "train" and p["second"] == "test"}
    valid_ids = {p["id2"] for p in pairs if p["first"] == "valid" and p["second"] == "test"}
    info["test_images_with_flipped_match"] = sorted(train_ids | valid_ids)
    if port:
        dist = closest(np.stack(lados), np.stack(port))
        counts8 = dict(Counter(len(r["objects"]) for r in rows["port"]))
        info["port"] = {
            "oil_boxes_histogram": counts8,
            "size_crc32_hits": hits,
            "pairs": int(dist.size),
            "minimum_distance": int(dist.min()),
            "within_6": int((dist <= 6).sum()),
        }
        checks["port"] = (
            sum(counts8.values()) == len(rows["port"])
            and sum(k * v for k, v in counts8.items()) == info["counts"]["port"][2]
            and dist.shape == (len(lados), len(rows["port"]))
            and 0 <= int(dist.min()) <= int(dist.max()) <= 63
        )
        left = [(s, r["id"]) for s in names for r in rows[s]]
        csv_out(
            dest / "nearest.csv",
            [
                dict(
                    port=r["file"],
                    distance=int(dist[:, i].min()),
                    lados_split=left[int(dist[:, i].argmin())][0],
                    lados_id=left[int(dist[:, i].argmin())][1],
                )
                for i, r in enumerate(rows["port"])
            ],
        )
    info["public_data_checks"] = checks
    write(dest / "audit.json", info)
    if strict and not all(checks.values()):
        raise ValueError(f"Check input sources and version. See {dest}/audit.json")
    return info
