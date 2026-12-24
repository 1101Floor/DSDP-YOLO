"""Smoke testing and directly observed network graphs."""

import math

import torch
import torchvision

from .common import MODELS, code_id, csv_in, fresh, read, versions, write
from .data import rows_for
from .model import build, model_info, select_device
from .study import release_memory, work
from .training import evaluate_weights, train


def doctor(device):
    dev = select_device(device)
    probe = torch.rand((1, 2, 4, 4), device=dev, requires_grad=True)
    fn = torchvision.ops.DeformConv2d(2, 2, 3, padding=1).to(dev)
    out = fn(probe, torch.zeros((1, 18, 4, 4), device=dev))
    out.sum().backward()
    if not torch.isfinite(probe.grad).all():
        raise RuntimeError("Broken deformable convolution operator")
    selected = torchvision.ops.nms(
        torch.tensor([[0.0, 0.0, 4.0, 4.0]], device=dev), torch.ones(1, device=dev), 0.7
    )
    if selected.tolist() != [0]:
        raise RuntimeError("Broken NMS operator")
    return dict(
        runtime=versions(),
        device=str(dev),
        cuda=torch.version.cuda,
        code_sha256=code_id(),
        gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        deform_backward=True,
        nms=True,
    )


@torch.no_grad()
def inspect_net(code, device, out):
    dest = fresh(out)
    dev = select_device(device)
    net = build(code, 0, dev).eval()
    graph = model_info(net)
    hooks = []

    def describe(x):
        if isinstance(x, torch.Tensor):
            return list(x.shape)
        if isinstance(x, (tuple, list)):
            return [describe(y) for y in x]
        return type(x).__name__

    def observe(m, inp, y):
        graph["layers"][m.i]["output"] = describe(y)

    for block in net.model:
        hooks.append(block.register_forward_hook(observe))
    try:
        net(torch.zeros(1, 3, 640, 640, device=dev))
    finally:
        for h in hooks:
            h.remove()
    write(dest / "graph.json", dict(model=code, spec=MODELS[code], **graph))
    (dest / "modules.txt").write_text(str(net), encoding="utf8")
    return {"model": code, "layers": len(graph["layers"]), "trainable": graph["trainable"]}


def smoke(data, out, device, codes, size):
    target = fresh(out)
    for k in ("train", "valid"):
        rows_for(data, k, True)
    results = {"purpose": "diagnostic only", "runtime": doctor(device), "models": {}}
    for m in codes:
        folder = work(target, m, 0)
        info = train(
            data, folder, m, 0, device=device, epochs=1, size=size, limit=2, limit_valid=6, verify=False
        )
        val = evaluate_weights(
            data, folder / "best.safetensors", "valid", folder / "valid", device, 6, verify=False
        )
        history = csv_in(folder / "history.csv")
        if (
            info["scope"] != "diagnostic"
            or int(history[-1]["steps"]) < 1
            or not math.isclose(val["fitness"], info["selected"]["fitness"], rel_tol=1e-4, abs_tol=1e-6)
        ):
            raise RuntimeError("Reload or optimizer failure for " + m)
        results["models"][m] = dict(
            trainable=read(folder / "run.json")["graph"]["trainable"],
            steps=int(history[-1]["steps"]),
            skipped=int(history[-1]["skipped"]),
            amp_backoffs=int(history[-1]["amp_backoffs"]),
            images=val["images"],
            checkpoint=val["provenance"]["checkpoint_sha256"],
            reload_fitness_agrees=True,
        )
        write(target / "diagnostics.json", results)
        release_memory()
    return results
