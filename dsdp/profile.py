"""Operation counts, single-image latency and separate batch throughput."""

import gc
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.ops import DeformConv2d

from .common import (
    MODELS,
    PLAN,
    PROTOCOL,
    SPEC,
    code_id,
    contained,
    csv_out,
    digest,
    fresh,
    versions,
    write,
)
from .model import build, model_info, select_device
from .modules import CBAM, DPMA


@torch.no_grad()
def complexity(net, size=640):
    """Approximation. Count 2 FLOPs per multiply-add, on one unfused forward."""
    net.eval()
    counters = Counter()
    hooks = []

    def count(m, args, out):
        x = args[0]
        if isinstance(m, (nn.Conv2d, DeformConv2d)):
            k = math.prod(m.kernel_size) * m.in_channels // m.groups
            counters["deform_kernel" if isinstance(m, DeformConv2d) else "conv"] += out.numel() * k * 2
        elif isinstance(m, nn.Linear):
            counters["linear"] += 2 * out.numel() * m.in_features
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            counters["normalization"] += out.numel() * 4
        elif isinstance(m, nn.MaxPool2d):
            k = m.kernel_size
            counters["max_pool"] += out.numel() * ((k * k if isinstance(k, int) else math.prod(k)) - 1)
        elif isinstance(m, nn.MultiheadAttention):
            b, n, d = x.shape if m.batch_first else (x.shape[1], x.shape[0], x.shape[2])
            s = args[1].shape[1 if m.batch_first else 0]
            counters["mha"] += 2 * b * ((2 * n + 2 * s) * d * d + 2 * n * s * d)
        elif isinstance(m, DPMA):
            b, c, h, w = x.shape
            counters["kernel_attention"] += 4 * b * h * w * m.d * m.m
        elif isinstance(m, CBAM):
            counters["cbam_gating"] += 2 * x.numel()

    eligible = (
        nn.Conv2d,
        DeformConv2d,
        nn.Linear,
        nn.BatchNorm2d,
        nn.LayerNorm,
        nn.MaxPool2d,
        nn.MultiheadAttention,
        DPMA,
        CBAM,
    )
    for m in net.modules():
        if isinstance(m, eligible):
            hooks.append(m.register_forward_hook(count))
    try:
        net(torch.zeros(1, 3, size, size, device=next(net.parameters()).device))
    finally:
        for hook in hooks:
            hook.remove()
    return dict(
        trainable=model_info(net)["trainable"], flops=dict(counters), gflops=sum(counters.values()) / 1e9
    )


def timing_stats(times, batch=1):
    """Durations are per forward call. Throughput counts images, not calls."""
    values = np.asarray(times, dtype=np.float64)
    if (
        batch not in (1, 2)
        or values.ndim != 1
        or not values.size
        or not np.isfinite(values).all()
        or np.any(values <= 0)
    ):
        raise ValueError("Expected a batch of one or two and positive finite durations")
    mean_ms = float(values.mean())
    return dict(
        mean_ms=mean_ms,
        median_ms=float(np.median(values)),
        p95_ms=float(np.percentile(values, 95)),
        std_ms=float(values.std(ddof=1)) if values.size > 1 else 0.0,
        per_image_ms=mean_ms / batch,
        fps=1000.0 * batch / mean_ms,
    )


def prepared_batches(frames, batch):
    """Materialize every input before warmup. Do not time concatenation or transfer."""
    if batch == 1:
        return frames
    if batch != 2 or len(frames) < 2:
        raise ValueError("Two different inputs are required for the paired timing check")
    return [torch.cat((frames[i], frames[(i + 1) % len(frames)]), dim=0) for i in range(0, len(frames), 2)]


@torch.inference_mode()
def time_forward(net, device, size=640, warmup=10, repeats=50, blocks=3, images=None, batch=1, graph=None):
    """Measure the entire unfused detector forward on resident FP32 tensors."""
    if repeats < 1 or warmup < 0 or blocks < 1 or batch not in (1, 2):
        raise ValueError("Invalid timing settings")
    net.eval()
    if graph is not None and device.type != "cuda":
        raise ValueError("CUDA graph replay requires a CUDA device")
    if images is None:
        images = [torch.zeros((batch, 3, size, size), device=device)]
    if not images or any(
        tuple(x.shape) != (batch, 3, size, size)
        or x.dtype != torch.float32
        or x.device.type != device.type
        or device.index is not None
        and x.device.index != device.index
        for x in images
    ):
        raise ValueError("Expected resident FP32 input with the configured NCHW shape")
    stream = None
    if device.type == "cuda":
        stream = torch.cuda.current_stream(device)
        # CUDA events initialize lazily. Initialize the pairs outside all timed blocks.
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(repeats)
        ]
        for start, end in events:
            start.record(stream)
            end.record(stream)
        stream.synchronize()
    times = []
    wall_ms = []
    for _ in range(blocks):
        for j in range(warmup):
            sample = images[j % len(images)]
            if graph is None:
                net(sample)
            else:
                graph.stage(sample)
                graph.replay()
        if stream is not None:
            stream.synchronize()
        start_ns = time.perf_counter_ns()
        if stream is None:
            for j in range(repeats):
                image = images[j % len(images)]
                t = time.perf_counter_ns()
                net(image)
                times.append((time.perf_counter_ns() - t) / 1e6)
        else:
            for j, (start, end) in enumerate(events):
                image = images[j % len(images)]
                if graph is not None:
                    graph.stage(image)
                start.record(stream)
                if graph is None:
                    net(image)
                else:
                    graph.replay()
                end.record(stream)
            # Keep synchronization outside each single forward interval.
            stream.synchronize()
        wall_ms.append((time.perf_counter_ns() - start_ns) / 1e6)
        if stream is not None:
            times.extend(start.elapsed_time(end) for start, end in events)
    return dict(
        **timing_stats(times, batch),
        samples_ms=times,
        block_wall_ms=wall_ms,
        timer="cuda_event" if stream is not None else "perf_counter_ns",
        batch=batch,
        blocks=blocks,
        warmup=warmup,
        repeats=repeats,
        timed_images=batch * blocks * repeats,
    )


def runtime_flags(device):
    return dict(
        device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        platform=versions(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        precision="FP32",
        inference_mode=True,
        fused=False,
        input_size=640,
    )


def timing_row(code, scope, record):
    return dict(
        model=code,
        seed=0,
        scope=scope,
        batch=record["batch"],
        timer=record["timer"],
        timed_images=record["timed_images"],
        mean_batch_ms=record["mean_ms"],
        mean_ms_per_image=record["per_image_ms"],
        fps=record["fps"],
        sd_batch_ms=record["std_ms"],
        median_batch_ms=record["median_ms"],
        p95_batch_ms=record["p95_ms"],
    )


def verify_samples(record, batch, clock):
    n = record["repeats"] * record["blocks"]
    if (
        record["timer"] != clock
        or record["batch"] != batch
        or n < 1
        or record["blocks"] < 1
        or record["repeats"] < 1
        or record["warmup"] < 0
        or len(record["samples_ms"]) != n
        or record["timed_images"] != n * batch
        or len(record["block_wall_ms"]) != record["blocks"]
        or not all(math.isfinite(x) and x > 0 for x in record["block_wall_ms"])
    ):
        raise ValueError("Incorrect batch size, clock or sample count")
    for field, value in timing_stats(record["samples_ms"], batch).items():
        if not math.isclose(record[field], value, rel_tol=1e-12):
            raise ValueError("Timing statistics do not match the measured durations")


def validate_timing(row, record, checkpoint):
    """Check both timing series. Only the one-image series supplies the detector table."""
    if (
        record["checkpoint_sha256"] != checkpoint
        or row["checkpoint_sha256"] != checkpoint
        or record["model"] != row["model"]
        or record["precision"] != "FP32"
        or not record["inference_mode"]
        or record["fused"]
        or record["input_size"] != 640
        or record["seed"] != 0
        or record["basis"] != "selected"
        or record["scope"] != row["scope"]
        or len(record["image_ids"]) < 2
        or len(set(record["image_ids"])) != len(record["image_ids"])
    ):
        raise ValueError("Invalid checkpoint, input set or timing conditions")
    secondary = record["batch_two"]
    timer = "cuda_event" if record["device"].startswith("cuda") else "perf_counter_ns"
    verify_samples(record, 1, timer)
    verify_samples(secondary, 2, timer)
    if any(record[k] != secondary[k] for k in ("warmup", "repeats", "blocks")):
        raise ValueError("Timing settings differ between batch sizes")
    for k in ("mean_ms", "median_ms", "p95_ms", "std_ms", "fps", "gflops", "trainable"):
        if float(row["latency_ms" if k == "mean_ms" else k]) != record[k]:
            raise ValueError("Single-image summary or operation count mismatch")


@torch.no_grad()
def thop_counts(net, size, ledger):
    """Run stock THOP in FP32 on CPU, counting the MACs missed in functional operators."""
    from copy import deepcopy

    from thop import profile as thop_profile
    from thop.vision.basic_hooks import count_convNd

    # Isolate hooks even on activation instances shared by several upstream models.
    macs, _ = thop_profile(
        deepcopy(net).eval(),
        inputs=(torch.zeros(1, 3, size, size),),
        custom_ops={DeformConv2d: count_convNd},
        verbose=False,
    )
    extra = {k: ledger["flops"].get(k, 0) for k in ("kernel_attention", "cbam_gating", "mha")}
    return {
        "thop_macs": int(macs),
        "functional_flops": extra,
        "gflops": (macs * 2 + sum(extra.values())) / 1e9,
    }


def profile(out, device="auto", warmup=None, repeats=None, codes=None, runs=None, data=None, blocks=None):
    opts = PROTOCOL["benchmark"]
    warmup = opts["warmup"] if warmup is None else warmup
    repeats = opts["repeats"] if repeats is None else repeats
    blocks = opts["blocks"] if blocks is None else blocks
    codes = codes or PLAN["test"]
    if warmup < 0 or repeats < 1 or blocks < 1 or len(set(codes)) != len(codes):
        raise ValueError("Require distinct models, nonnegative warmup and positive sample counts")
    if (runs is None) != (data is None):
        raise ValueError("Supply both --runs and --data for timing selected checkpoints")
    device = select_device(device)
    out = fresh(out)
    records = []
    timings = []
    frames = None
    ids = []
    provenance = dict(
        protocol=SPEC,
        code_sha256=code_id(),
        basis="initialization",
        blocks=blocks,
        warmup=warmup,
        repeats=repeats,
    )
    scope = "diagnostic"
    if runs is not None:
        from .data import fingerprint, rows_for
        from .dataset import bgr
        from .evaluation import preprocess
        from .study import freeze, work
        from .training import load_model

        runs = Path(runs)
        if not (runs / "selection.json").is_file():
            raise ValueError("Finish checkpoint selection before benchmarking")
        lock = freeze(runs)
        if lock["shared"]["code_sha256"] != code_id() or lock["shared"]["dataset"] != fingerprint(
            data, ["train", "valid"]
        ):
            raise ValueError("Benchmark inputs and selected checkpoints differ")
        scope = lock["shared"]["scope"]
        chosen = rows_for(data, "valid", True)[: min(50, max(2, repeats))]
        ids = [r["id"] for r in chosen]
        # All validation images are square. Decoding, scaling and transfer precede the timer.
        frames = [
            preprocess(bgr(contained(data, r["image"])), 640)[0][None].to(device).float() / 255.0
            for r in chosen
        ]
        provenance.update(
            basis="selected",
            selection_sha256=digest(runs / "selection.json"),
            valid_split=fingerprint(data, ["valid"]),
        )
    paired = prepared_batches(frames, 2) if frames else None
    provenance["image_ids"] = ids
    for code in codes:
        count_net = build(code, 0, "cpu").eval()
        ledger = complexity(count_net)
        facts = dict(
            trainable=ledger["trainable"], analytic_crosscheck=ledger, **thop_counts(count_net, 640, ledger)
        )
        del count_net
        sha = ""
        if runs is None:
            net = build(code, 0, device).eval()
        else:
            path = work(runs, code, 0) / "best.safetensors"
            sha = digest(path)
            if sha != lock["selected"][f"{code}/0"]:
                raise ValueError("Checkpoint changed after selection")
            net, meta = load_model(path, device)
            if (meta["model"], meta["seed"]) != (code, 0):
                raise ValueError("Unexpected timing checkpoint")
        timer = time_forward(net, device, 640, warmup, repeats, blocks, frames, batch=1)
        batch_two = time_forward(net, device, 640, warmup, repeats, blocks, paired, batch=2)
        timings.extend(timing_row(code, scope, t) for t in (timer, batch_two))
        row = dict(
            model=code,
            name=MODELS[code]["name"],
            scope=scope,
            trainable=facts["trainable"],
            gflops=facts["gflops"],
            latency_ms=timer["mean_ms"],
            fps=timer["fps"],
            median_ms=timer["median_ms"],
            p95_ms=timer["p95_ms"],
            std_ms=timer["std_ms"],
            checkpoint_sha256=sha,
        )
        records.append(row)
        record = dict(
            **facts,
            **timer,
            model=code,
            seed=0,
            graph=model_info(net),
            **runtime_flags(device),
            batch_two=batch_two,
            scope=scope,
            basis=provenance["basis"],
            image_ids=ids,
            checkpoint_sha256=sha,
            forward_only=True,
        )
        if runs is not None:
            validate_timing(row, record, sha)
        write(out / (code + ".json"), record)
        del net
        gc.collect()
        print(row, flush=True)
    csv_out(out / "profile.csv", records)
    csv_out(out / "timing_batches.csv", timings)
    provenance["measurements"] = {
        p.name: digest(p) for p in sorted(out.iterdir()) if p.suffix in (".csv", ".json")
    }
    write(out / "provenance.json", provenance)
    return records
