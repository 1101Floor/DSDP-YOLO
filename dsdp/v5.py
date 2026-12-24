"""Anchor-based YOLOv5s head and objective on the v5 C3 graph.
Fixed three anchors per scale, five-neighbour target assignment, CIoU + BCE.
The upstream 8.2 v5 YAML alone ends in an anchor-free "u" head.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.utils.metrics import bbox_iou


class AnchorHead(nn.Module):
    def __init__(self, nc=6):
        super().__init__()
        self.nc = nc
        self.register_buffer("scale", torch.tensor([8.0, 16.0, 32.0]))
        self.register_buffer(
            "anchors",
            torch.tensor(
                [
                    [[10.0, 13.0], [16.0, 30.0], [33.0, 23.0]],
                    [[30.0, 61.0], [62.0, 45.0], [59.0, 119.0]],
                    [[116.0, 90.0], [156.0, 198.0], [373.0, 326.0]],
                ]
            ),
        )
        self.heads = nn.ModuleList(nn.Conv2d(c, 3 * (nc + 5), 1) for c in (128, 256, 512))
        with torch.no_grad():
            for proj, s in zip(self.heads, self.scale):
                v = proj.bias.view(3, -1)
                v[:, 4] += math.log(8 / (640 / float(s)) ** 2)
                v[:, 5:] += math.log(0.6 / (nc - 0.99999))

    def forward(self, features):
        rows = []
        raw = []
        for i, (m, f) in enumerate(zip(self.heads, features)):
            n, _, h, w = f.shape
            p = m(f).reshape(n, 3, self.nc + 5, h, w).permute(0, 1, 3, 4, 2).contiguous()
            raw.append(p)
            if self.training:
                continue
            y, x = torch.meshgrid(
                torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing="ij"
            )
            grid = torch.stack((x, y), -1)
            q = p.sigmoid()
            xy = (2 * q[..., :2] - 0.5 + grid) * self.scale[i]
            wh = (2 * q[..., 2:4]).square() * self.anchors[i, :, None, None, :]
            scores = q[..., 4:5] * q[..., 5:]
            rows.append(torch.cat([xy, wh, scores], -1).reshape(n, -1, self.nc + 4))
        return raw if self.training else (torch.cat(rows, 1).transpose(1, 2).contiguous(), raw)


def assign(batch, anchors, h, w):
    box = batch["bboxes"].float()
    size = box.new_tensor([w, h])
    xy, wh = box[:, :2] * size, box[:, 2:] * size
    ratios = wh[None] / anchors[:, None]
    a, t = torch.where(torch.maximum(ratios, ratios.reciprocal()).amax(2) < 4.0)
    u = xy[t]
    near_left, near_top = (((u % 1) < 0.5) & (u > 1)).T
    near_right, near_bottom = ((((size - u) % 1) < 0.5) & ((size - u) > 1)).T
    keep = torch.stack((torch.ones_like(near_left), near_left, near_top, near_right, near_bottom))
    d, v = torch.where(keep)
    shift = u.new_tensor([[0, 0], [0.5, 0], [0, 0.5], [-0.5, 0], [0, -0.5]])
    ij = (u[v] - shift[d]).long()
    ix = ij[:, 0].clamp(0, w - 1)
    iy = ij[:, 1].clamp(0, h - 1)
    a, t = a[v], t[v]
    ids = (batch["batch_idx"].long().view(-1)[t], a, iy, ix)
    return ids, torch.cat((xy[t] - torch.stack((ix, iy), 1), wh[t]), 1), batch["cls"].view(-1).long()[t]


def anchor_loss(raw, batch, head):
    dev = raw[0].device
    total = torch.zeros(3, device=dev)
    for i, (p, balance) in enumerate(zip(raw, (4.0, 1.0, 0.4))):
        p = p.float()
        anchors = head.anchors[i] / head.scale[i]
        idx, target, classes = assign(batch, anchors, p.shape[2], p.shape[3])
        obj = torch.zeros_like(p[..., 4])
        if len(classes):
            pick = p[idx]
            xy = 2 * pick[:, :2].sigmoid() - 0.5
            wh = (2 * pick[:, 2:4].sigmoid()).square() * anchors[idx[1]]
            iou = bbox_iou(torch.cat([xy, wh], 1), target, xywh=True, CIoU=True).flatten()
            total[0] = total[0] + (1 - iou).mean()
            obj[idx] = iou.detach().clamp_min(0.0)
            hot = F.one_hot(classes, num_classes=head.nc).float()
            total[2] = total[2] + F.binary_cross_entropy_with_logits(pick[:, 5:], hot)
        total[1] = total[1] + balance * F.binary_cross_entropy_with_logits(p[..., 4], obj)
    weighted = total * total.new_tensor([0.05, (batch["img"].shape[-1] / 640.0) ** 2, 0.5 * head.nc / 80.0])
    return weighted.sum() * raw[0].shape[0], weighted.detach()
