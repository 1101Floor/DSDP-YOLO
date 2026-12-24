"""Detection operators with FP32 sampling, attention and regression."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import DeformConv2d
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist

from .common import PROTOCOL
from .stable import convolve


def accumulated_offsets(delta, horizontal):
    """delta[:, :4] from -4 to -1, delta[:, 4:] from +1 to +4.
    torchvision consumes (dy, dx) for each of the nine fixed grid taps.
    """
    if delta.size(1) != 8:
        raise ValueError("Expected eight increments")
    a, b, c, d, e, f, g, h = delta.unbind(1)
    # Fixed-order additions avoid nondeterministic CUDA cumsum kernels.
    t = torch.stack(
        [d + c + b + a, d + c + b, d + c, d, torch.zeros_like(a), e, e + f, e + f + g, e + f + g + h], 1
    )
    z = torch.zeros_like(t)
    return torch.stack((t, z) if horizontal else (z, t), dim=2).flatten(1, 2)


class Snake(nn.Module):
    def __init__(self, c, out, horizontal):
        super().__init__()
        self.horizontal = horizontal
        self.delta = nn.Sequential(nn.Conv2d(c, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.Tanh())
        self.sample = DeformConv2d(
            c, out, (1, 9) if horizontal else (9, 1), padding=(0, 4) if horizontal else (4, 0), bias=False
        )

    def forward(self, x):
        return convolve(self.sample, x, accumulated_offsets(self.delta(x), self.horizontal))


class HDSB(nn.Module):
    def __init__(self, c):
        super().__init__()
        if c % 4:
            raise ValueError("Four equal branches required")
        b = c // 4
        self.point = nn.Conv2d(c, b, 1, bias=False)
        self.horizontal = Snake(c, b, True)
        self.vertical = Snake(c, b, False)
        self.offset = nn.Conv2d(c, 18, 3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.area = DeformConv2d(c, b, 3, padding=1, bias=False)
        self.merge = nn.Sequential(
            nn.BatchNorm2d(c), nn.SiLU(), nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            u = x.float()
            parts = [
                self.point(u),
                self.horizontal(u),
                self.vertical(u),
                convolve(self.area, u, self.offset(u)),
            ]
            return (u + self.merge(torch.cat(parts, 1))).to(x.dtype)


class DPMA(nn.Module):
    """Global positive-kernel attention without per-query normalization and local depthwise detail."""

    def __init__(self, c):
        super().__init__()
        if c % 2:
            raise ValueError("Even input width required")
        self.m = c // 2
        self.d = max(8, c // 16)
        self.project = nn.Conv2d(c, c, 1, bias=False)
        self.norm = nn.LayerNorm(self.m)
        self.qkv = nn.Linear(self.m, 2 * self.d + self.m, bias=False)
        self.local = nn.Sequential(
            nn.Conv2d(self.m, self.m, 3, padding=1, groups=self.m, bias=False), nn.SiLU()
        )
        self.fuse = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def global_path(self, a):
        u = self.norm(a.flatten(2).transpose(1, 2))
        q, k, v = self.qkv(u).split((self.d, self.d, self.m), dim=-1)
        kv = torch.bmm((F.elu(k) + 1).transpose(1, 2), v)
        return torch.bmm(F.elu(q) + 1, kv).transpose(1, 2).reshape_as(a)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            a, b = self.project(x.float()).chunk(2, dim=1)
            y = torch.cat((self.global_path(a), self.local(b)), dim=1)
            return self.fuse(y).to(x.dtype)


class CBAM(nn.Module):
    """Shared channel MLP (reduction 16), followed by a 7x7 spatial gate."""

    def __init__(self, c):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(c, c // 16, 1, bias=False), nn.ReLU(), nn.Conv2d(c // 16, c, 1, bias=False)
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        a = self.fc(x.mean((2, 3), keepdim=True)) + self.fc(x.amax((2, 3), keepdim=True))
        y = x * a.sigmoid()
        return y * self.spatial(torch.cat((y.mean(1, True), y.amax(1, True)), 1)).sigmoid()


class CheckedCIoU(BboxLoss):
    """Use the standard loss and retry a nonfinite half-precision CIoU in float32."""

    def __init__(self, reg_max, use_dfl):
        super().__init__(reg_max, use_dfl)
        self.fp32_retries = 0

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
    ):
        ciou_loss, dfl = super().forward(
            pred_dist,
            pred_bboxes,
            anchor_points,
            target_bboxes,
            target_scores,
            target_scores_sum,
            fg_mask,
        )
        if torch.isfinite(ciou_loss):
            return ciou_loss, dfl
        if torch.float16 not in (pred_bboxes.dtype, target_bboxes.dtype):
            raise FloatingPointError("Nonfinite CIoU without half-precision boxes")
        pred, target = pred_bboxes[fg_mask], target_bboxes[fg_mask]
        if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
            raise FloatingPointError("Nonfinite coordinates in CIoU")
        # Reuse the same assignments, scores, DFL and forward graph for this update.
        with torch.autocast(device_type=pred.device.type, enabled=False):
            overlap = bbox_iou(pred.float(), target.float(), xywh=False, CIoU=True)
        weights = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        corrected = ((1.0 - overlap) * weights).sum() / target_scores_sum
        if not torch.isfinite(corrected):
            raise FloatingPointError("Nonfinite CIoU in float32")
        self.fp32_retries += 1
        return corrected, dfl


class WiseIoUv3(BboxLoss):
    """Replaces just the v8 IoU regression term. Retains the pinned version's DFL."""

    def __init__(self, reg_max=15):
        super().__init__(reg_max, use_dfl=True)
        opts = PROTOCOL["wiou"]
        self.register_buffer("running", torch.tensor(float(opts["initial_mean"])))
        self.fraction = 1.0 - 0.5 ** (1.0 / opts["half_life_batches"])
        self.alpha = opts["alpha"]
        self.delta = opts["delta"]

    def gain(self, beta):
        return beta / (self.delta * torch.pow(self.alpha, beta - self.delta))

    def weighted_error(self, p, t):
        err = (1 - bbox_iou(p, t, xywh=False)).clamp_min(0.0)
        with torch.no_grad():
            if self.training and err.numel():
                self.running.lerp_(err.mean(), self.fraction)
            beta = err.detach() / self.running.clamp_min(1.0e-7)
            wh = torch.maximum(p[:, 2:], t[:, 2:]) - torch.minimum(p[:, :2], t[:, :2])
            denom = wh.square().sum(1, keepdim=True).clamp_min(1.0e-7)
        diff = 0.5 * (p[:, 2:] + p[:, :2] - t[:, 2:] - t[:, :2])
        return err * torch.exp(diff.square().sum(1, keepdim=True) / denom) * self.gain(beta)

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
    ):
        with torch.autocast(device_type=pred_dist.device.type, enabled=False):
            w = target_scores.float().sum(-1)[fg_mask].unsqueeze(-1)
            residual = self.weighted_error(pred_bboxes[fg_mask].float(), target_bboxes[fg_mask].float())
            target = bbox2dist(anchor_points.float(), target_bboxes.float(), self.reg_max)
            logits = pred_dist[fg_mask].float().reshape(-1, self.reg_max + 1)
            dfl = self._df_loss(logits, target[fg_mask])
            return (w * residual).sum() / target_scores_sum, (w * dfl).sum() / target_scores_sum
