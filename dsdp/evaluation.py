"""Single class map and one matched evaluation path for all twelve configurations."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms, box_convert
from ultralytics.utils.metrics import ap_per_class, box_iou, smooth

from .common import NAMES, OIL, PROTOCOL, contained, csv_out, digest, write
from .dataset import as_tensor, bgr

EV = PROTOCOL["evaluation"]
LEVELS = torch.linspace(0.50, 0.95, 10).numpy()


def preprocess(img, size, stretch=False):
    h, w = img.shape[:2]
    ratio = size / max(h, w)
    nw, nh = (size, size) if stretch else (round(w * ratio), round(h * ratio))
    left, up = (size - nw) // 2, (size - nh) // 2
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if (nw, nh) != (size, size):
        img = cv2.copyMakeBorder(
            img, up, size - nh - up, left, size - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
    return as_tensor(img), (w, h, nw / w, nh / h, left, up)


def undo(boxes, transform):
    w, h, sx, sy, left, up = transform
    result = boxes.clone()
    result[:, [0, 2]] = ((result[:, [0, 2]] - left) / sx).clamp(0, w)
    result[:, [1, 3]] = ((result[:, [1, 3]] - up) / sy).clamp(0, h)
    return result


def postprocess(output, code, size, transforms, conf=None):
    """All classes retained until after decoding. RT-DETR uses top query labels, no NMS."""
    floor = EV["candidate_floor"] if conf is None else conf
    if not 0 <= floor <= 1:
        raise ValueError("Invalid confidence threshold")
    y = (output[0] if isinstance(output, (tuple, list)) else output).detach().float()
    if code != "rtdetr":
        y = y.transpose(1, 2)
    if y.ndim != 3 or y.shape[2] != 4 + len(NAMES) or len(y) != len(transforms):
        raise RuntimeError(f"Unexpected predictions: {y.shape}")
    if not torch.isfinite(y).all():
        raise FloatingPointError("Nonfinite prediction")
    results = []
    for candidates, tf in zip(y, transforms):
        if code == "rtdetr":
            scores, classes = candidates[:, 4:].max(-1)
            idx = (scores > floor).nonzero(as_tuple=True)[0]
            idx = idx[scores[idx].argsort(descending=True)[: EV["max_det"]]]
            xywh, scores, classes = candidates[idx, :4] * size, scores[idx], classes[idx]
            boxes = box_convert(xywh, "cxcywh", "xyxy")
        else:
            values = candidates[:, 4:]
            i, classes = torch.where(values > floor)
            scores = values[i, classes]
            top = scores.argsort(descending=True)[:30000]
            scores, classes = scores[top], classes[top]
            boxes = box_convert(candidates[i[top], :4], "cxcywh", "xyxy")
            # Decoded boxes can cross the image origin. torchvision separates classes
            # using the largest coordinate and assumes nonnegative NMS inputs.
            # A shared translation preserves IoUs and keeps the original pixel boxes.
            nms_boxes = boxes - boxes.amin().clamp(max=0) if boxes.numel() else boxes
            keep = batched_nms(nms_boxes, scores, classes, EV["nms_iou"])[: EV["max_det"]]
            boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        xy = undo(boxes, tf)
        results.append(torch.cat([xy, scores[:, None], classes[:, None].float()], 1).cpu())
    return results


def matched_pairs(iou, threshold):
    """Match the ordering of Ultralytics 8.2.0 BaseValidator.match_predictions."""
    pairs = np.argwhere(iou >= threshold)
    if len(pairs) > 1:
        pairs = pairs[iou[tuple(pairs.T)].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
    return pairs


def match(targets, detections):
    pred = torch.as_tensor(detections, dtype=torch.float32, device="cpu").reshape(-1, 6)
    gt = torch.as_tensor([a["xyxy"] for a in targets], dtype=torch.float32).reshape(-1, 4)
    labels = torch.tensor([a["cls"] for a in targets], dtype=torch.int64)
    if len(pred) > 0:
        if not torch.isfinite(pred).all() or not torch.all((pred[:, 4] >= 0) & (pred[:, 4] <= 1)):
            raise ValueError("Invalid prediction score or coordinates")
        if not torch.all(
            (pred[:, 5] == pred[:, 5].round()) & (pred[:, 5] >= 0) & (pred[:, 5] < len(NAMES))
        ):
            raise ValueError("Invalid local class ID")
    same = labels[:, None] == pred[:, 5]
    overlap = (box_iou(gt, pred[:, :4]) * same).numpy()
    flags = np.zeros((len(pred), 10), dtype=bool)
    ids = {}
    for i, thr in enumerate(LEVELS):
        pairs = matched_pairs(overlap, thr)
        flags[pairs[:, 1], i] = True
        if i == 0:
            ids = {int(d): targets[t]["ann"] for t, d in pairs}
    return flags, ids


def describe(targets, boxes):
    """At the chosen display floor, count only Oil and retain all class labels."""
    flags, ids = match(targets, boxes)
    ref = [o for o in targets if o["cls"] == OIL]
    tp = sum(int(flags[i, 0]) for i, b in enumerate(boxes) if b[5] == OIL)
    fp = sum(int(b[5] == OIL) for b in boxes) - tp
    missed = [o["ann"] for o in ref if o["ann"] not in ids.values()]
    return {"tp": tp, "fp": fp, "fn": len(missed), "missed": missed, "hits": ids}


class Meter:
    def __init__(self, split):
        self.port = split == "port"
        self.stats = []

    def add(self, targets, detections):
        pred = torch.as_tensor(detections, dtype=torch.float32).cpu().reshape(-1, 6)
        if self.port:
            targets = [obj for obj in targets if obj["cls"] == OIL]
            pred = pred[pred[:, 5] == OIL]
        flags, _ = match(targets, pred)
        labels = np.asarray([a["cls"] for a in targets], dtype=np.int32)
        self.stats.append((flags, pred[:, 4].numpy(), pred[:, 5].numpy(), labels))

    def finish(self):
        if not self.stats:
            raise ValueError("No images evaluated")
        tp, conf, labels, truth = [np.concatenate(x, 0) for x in zip(*self.stats)]
        if not np.any(truth == OIL):
            raise ValueError("Oil AP requires at least one Oil target")
        # Includes every negative frame. Classes without any GT are absent from the mean.
        result = ap_per_class(tp, conf, labels, truth, plot=False, names=dict(enumerate(NAMES)))
        _, _, _, _, _, ap, classes, pc, rc, fc, px, _ = result
        peak = int(smooth(fc.mean(0), EV["smoothing"]).argmax())
        by_class = {}
        curves = []
        for i, k in enumerate(classes):
            by_class[NAMES[int(k)]] = dict(
                precision=float(pc[i, peak]),
                recall=float(rc[i, peak]),
                f1=float(fc[i, peak]),
                ap50=float(ap[i, 0]),
                ap5095=float(ap[i].mean()),
                by_iou=ap[i].tolist(),
                targets=int((truth == k).sum()),
                detections=int((labels == k).sum()),
            )
            if k == OIL:
                curves = [
                    dict(
                        confidence=float(x),
                        precision=float(pc[i, j]),
                        recall=float(rc[i, j]),
                        f1=float(fc[i, j]),
                        mean_f1=float(fc[:, j].mean()),
                    )
                    for j, x in enumerate(px)
                ]
        weights = EV["fitness"]
        metrics = {
            "images": len(self.stats),
            "operating_index": peak,
            "threshold": float(px[peak]),
            "mean_ap50": float(ap[:, 0].mean()),
            "mean_ap5095": float(ap.mean()),
            "classes": by_class,
            "oil": by_class["Oil"],
        }
        metrics["fitness"] = weights[0] * metrics["mean_ap50"] + weights[1] * metrics["mean_ap5095"]
        return metrics, curves


@torch.no_grad()
def infer(net, code, images, device, size, conf=None):
    x, tf = zip(*(preprocess(im, size, code == "rtdetr") for im in images))
    x = torch.stack(x).to(device).float() / 255.0
    return postprocess(net(x), code, size, tf, conf)


@torch.no_grad()
def evaluate(net, code, root, rows, split, device, size, batch, out=None, provenance=None):
    if split not in ("valid", "test", "port"):
        raise ValueError("Invalid evaluation split")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate evaluation image")
    if any(not r["image"].startswith(f"images/{split}/") for r in rows):
        raise ValueError("Mixed partitions")
    net.eval()
    meter = Meter(split)
    stream = None
    if out is not None:
        out = Path(out)
        out.mkdir(exist_ok=True, parents=True)
        stream = (out / "predictions.jsonl").open("w", encoding="utf8", newline="\n")
    try:
        for lo in range(0, len(rows), batch):
            recs = rows[lo : lo + batch]
            images = [bgr(contained(root, r["image"])) for r in recs]
            preds = infer(net, code, images, device, size)
            for rec, pred in zip(recs, preds):
                meter.add(rec["objects"], pred)
                if stream:
                    item = {
                        "id": rec["id"],
                        "file": rec["file"],
                        "image_sha256": rec["sha256"],
                        "detections": pred.tolist(),
                    }
                    stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
    finally:
        if stream:
            stream.close()
    res, curves = meter.finish()
    res.update(
        model=code,
        split=split,
        settings=EV,
        input_size=size,
        protocol=EV["port_operating_point"] if split == "port" else EV["operating_point"],
        provenance=provenance or {},
    )
    if out is not None:
        csv_out(out / "oil_curve.csv", curves)
        res["curve_sha256"] = digest(out / "oil_curve.csv")
        res["predictions_sha256"] = digest(out / "predictions.jsonl")
        write(out / "metrics.json", res)
    return res


def load_records(out):
    out = Path(out)
    res = read_json(out / "metrics.json")
    if res["predictions_sha256"] != digest(out / "predictions.jsonl"):
        raise ValueError("Prediction digest mismatch")
    with (out / "predictions.jsonl").open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    lookup = {r["id"]: r for r in rows}
    if len(lookup) != len(rows) or len(rows) != res["images"]:
        raise ValueError("Missing or repeated image records")
    return res, lookup


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))
