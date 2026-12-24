"""Deterministic per-epoch ordering and image augmentation for the square LADOS training set."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .common import PROTOCOL, contained


def bgr(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Invalid image at {path}")
    return image


def hsv(image, g, rng):
    gains = rng.uniform(-1, 1, 3) * [g["hsv_h"], g["hsv_s"], g["hsv_v"]] + 1
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    x = np.arange(256, dtype=np.float32)
    luts = [(x * gains[0]) % 180, np.clip(x * gains[1], 0, 255), np.clip(x * gains[2], 0, 255)]
    mixed = cv2.merge([cv2.LUT(channel, lut.astype("uint8")) for channel, lut in zip((h, s, v), luts)])
    return cv2.cvtColor(mixed, cv2.COLOR_HSV2BGR)


def as_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)))


class TrainingImages(Dataset):
    def __init__(self, root, rows, size, seed, epoch, mosaic):
        self.root = Path(root)
        self.rows = rows
        self.n = size
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.mosaic = mosaic
        self.params = PROTOCOL["train"]
        if any(r["width"] != r["height"] for r in rows):
            raise ValueError("Only the square official LADOS training split is supported")
        if any(not r["image"].startswith("images/train/") for r in rows):
            raise ValueError("Training requires exclusively LADOS/train inputs")

    def __len__(self):
        return len(self.rows)

    def load(self, idx):
        rec = self.rows[idx]
        im = bgr(contained(self.root, rec["image"]))
        if im.shape[0] != self.n:
            im = cv2.resize(im, (self.n, self.n))
        # YOLO normalized center boxes, produced once by dsdp prepare.
        file = contained(self.root, rec["label"])
        a = np.fromstring(file.read_text(encoding="ascii"), dtype=np.float32, sep=" ").reshape(-1, 5)
        if len(a) != len(rec["objects"]):
            raise ValueError(f"Label count mismatch: {file.name}")
        y = a.copy()
        y[:, 1:3] = (a[:, 1:3] - 0.5 * a[:, 3:]) * self.n
        y[:, 3:] = (a[:, 1:3] + 0.5 * a[:, 3:]) * self.n
        return im, y

    def collage(self, idx, rng):
        n = self.n
        # Tile the four full images, then warp a randomly translated/scaled crop.
        canvas = np.full((2 * n, 2 * n, 3), 114, np.uint8)
        items = [idx] + [int(v) for v in rng.integers(0, len(self), 3)]
        rng.shuffle(items)
        boxes = []
        for j, i in enumerate(items):
            im, a = self.load(i)
            x, y = (j % 2) * n, (j // 2) * n
            canvas[y : y + n, x : x + n] = im
            a[:, 1:] += [x, y, x, y]
            boxes.append(a)
        labels = np.concatenate(boxes)
        scale = 1 + rng.uniform(-self.params["scale"], self.params["scale"])
        offset = (0.5 + rng.uniform(-self.params["translate"], self.params["translate"], 2) - scale) * n
        mat = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]])
        im = cv2.warpAffine(canvas, mat, (n, n), borderValue=(114, 114, 114))
        labels[:, 1:] = np.clip(labels[:, 1:] * scale + np.tile(offset, 2), 0, n)
        # Keep every nondegenerate fragment, including thin Oil instances.
        good = np.all(labels[:, 3:] > labels[:, 1:3], axis=1)
        return im, labels[good]

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        mix = self.mosaic and rng.random() < self.params["mosaic"]
        im, boxes = self.collage(idx, rng) if mix else self.load(idx)
        im = hsv(im, self.params, rng)
        if rng.random() < self.params["fliplr"]:
            im = im[:, ::-1]
            boxes[:, [1, 3]] = self.n - boxes[:, [3, 1]]
        boxes[:, 3:] -= boxes[:, 1:3]
        boxes[:, 1:3] += 0.5 * boxes[:, 3:]
        boxes[:, 1:] /= self.n
        return as_tensor(im), torch.from_numpy(boxes)


def collate(data):
    imgs, targets = zip(*data)
    labels = torch.cat(targets)
    ids = torch.cat([torch.full((len(t),), i, dtype=torch.long) for i, t in enumerate(targets)])
    return dict(img=torch.stack(imgs), batch_idx=ids, cls=labels[:, :1], bboxes=labels[:, 1:])


def loader(root, rows, size, batch, seed, epoch, epochs, workers):
    # For intentionally short diagnostic runs use Mosaic at least on the first epoch.
    close = PROTOCOL["train"]["close_mosaic"]
    use_mosaic = epoch < max(1, epochs - close)
    ds = TrainingImages(root, rows, size, seed, epoch, use_mosaic)
    order = torch.Generator().manual_seed(100000 * seed + epoch)
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=True,
        generator=order,
        num_workers=workers,
        collate_fn=collate,
        drop_last=False,
    )


def move_batch(batch, device):
    batch = {k: v.to(device) for k, v in batch.items()}
    batch["img"] = batch["img"].float() / 255.0
    return batch
