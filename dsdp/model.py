"""Construct each detector with its configured architecture and random seed."""

import random
from pathlib import Path

import numpy as np
import torch
import ultralytics
from torch import nn
from ultralytics.cfg import get_cfg
from ultralytics.nn.modules import C2f, Conv, Detect
from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss

from .common import ARCH, MODELS, NAMES, PROTOCOL
from .modules import CBAM, DPMA, HDSB, CheckedCIoU, WiseIoUv3
from .stable import DecoderSampling
from .v5 import AnchorHead, anchor_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def select_device(s):
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if str(s).isdigit():
        s = "cuda:" + str(s)
    d = torch.device(s)
    if d.type not in ("cpu", "cuda"):
        raise ValueError("Choose cpu, cuda, or a GPU index")
    if d.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA but unavailable")
    return d


def replace(net, i, layer):
    old = net.model[i]
    layer.i, layer.f = old.i, old.f
    layer.type = type(layer).__name__
    layer.np = sum(p.numel() for p in layer.parameters())
    net.model[i] = layer


def v8_changes(net, spec):
    if spec["hdsb"]:
        for i, c in [(6, 384), (8, 576)]:
            replace(net, i, HDSB(c))
    if spec.get("cbam"):
        for i, c in [(2, 96), (4, 192), (6, 384), (8, 576)]:
            replace(net, i, nn.Sequential(net.model[i], CBAM(c)))
    recipe = ARCH["necks"][spec["neck"]]
    ch = recipe["channels"]
    reps = recipe["repeats"]
    inputs = (576 + 384, ch[0] + 192, ch[1] + ch[0], ch[2] + 576)
    if recipe["up"] == "U5":
        net.model[10].f = 8
        net.save = sorted(set(net.save + [8]))
        for i, u, v in zip((12, 15, 18, 21), inputs, ch):
            replace(net, i, C2f(u, v, reps, False))
        replace(net, 16, Conv(ch[1], ch[1], 3, 2))
        replace(net, 19, Conv(ch[2], ch[2], 3, 2))
        head = Detect(nc=len(NAMES), ch=tuple(ch[1:]))
        head.stride = net.stride.clone()
        head.bias_init()
        replace(net, 22, head)
    if spec["dpma"]:
        for i, c in zip((12, 15, 18, 21), inputs):
            replace(net, i, nn.Sequential(DPMA(c), net.model[i]))
    if net.model[20].f != [-1, 9] or net.model[22].f != [15, 18, 21]:
        raise RuntimeError("The upstream P5 SPPF or detection taps changed")
    for i, w in zip((12, 15, 18, 21), ch):
        block = net.model[i]
        if spec["dpma"]:
            block = block[-1]
        if len(block.m) != reps or block.cv2.conv.out_channels != w:
            raise RuntimeError("Unexpected v8 neck scaling")


def build(code, seed=0, device="cpu"):
    if ultralytics.__version__ != "8.2.0":
        raise RuntimeError(
            "Install the pinned ultralytics==8.2.0. Other releases have different losses/heads."
        )
    set_seed(seed)
    spec = MODELS[code]
    family = spec["family"]
    path = (
        Path(ultralytics.__file__).parent
        / "cfg/models"
        / {
            "v8m": "v8/yolov8m.yaml",
            "v5s": "v5/yolov5s.yaml",
            "v9c": "v9/yolov9c.yaml",
            "rtdetr": "rt-detr/rtdetr-l.yaml",
        }[family]
    )
    old = LOGGER.level
    LOGGER.setLevel(40)
    try:
        cls = RTDETRDetectionModel if family == "rtdetr" else DetectionModel
        net = cls(str(path), nc=len(NAMES), verbose=False)
    finally:
        LOGGER.setLevel(old)
    net.nc = len(NAMES)
    net.names = dict(enumerate(NAMES))
    net.args = get_cfg(overrides={k: v for k, v in PROTOCOL["train"].items() if k in vars(get_cfg())})
    net.args.seed = seed
    if family == "v8m":
        v8_changes(net, spec)
    elif family == "v5s":
        replace(net, 24, AnchorHead(len(NAMES)))
    for block in net.modules():
        if isinstance(block, nn.BatchNorm2d):
            block.eps = 0.001
            block.momentum = 0.03
    net = net.to(device)
    net.train()
    set_seed(seed)  # start each data stream from its declared seed
    return net


class Objective:
    def __init__(self, net, code):
        self.net = net
        self.code = code
        self.wise = None
        self.ciou = None
        if code not in ("rtdetr", "v5s"):
            self.criterion = v8DetectionLoss(net)
            if MODELS[code].get("wiou"):
                self.wise = WiseIoUv3(self.criterion.bbox_loss.reg_max).to(next(net.parameters()).device)
                self.criterion.bbox_loss = self.wise
            else:
                original = self.criterion.bbox_loss
                self.ciou = CheckedCIoU(original.reg_max, original.use_dfl).to(next(net.parameters()).device)
                self.criterion.bbox_loss = self.ciou

    def __call__(self, batch):
        if not self.net.training:
            raise RuntimeError("Loss is only used in training mode")
        if self.code == "rtdetr":
            with DecoderSampling():
                return self.net.loss(batch)
        raw = self.net(batch["img"])
        if self.code == "v5s":
            return anchor_loss(raw, batch, self.net.model[-1])
        return self.criterion(raw, batch)


def model_info(net):
    layers = []
    for i, m in enumerate(net.model):
        entry = dict(
            layer=i,
            source=m.f,
            operator=type(m).__name__,
            parameters=sum(p.numel() for p in m.parameters()),
        )
        if isinstance(m, nn.Sequential):
            entry["blocks"] = [type(s).__name__ for s in m]
        layers.append(entry)
    return {"trainable": sum(p.numel() for p in net.parameters() if p.requires_grad), "layers": layers}
