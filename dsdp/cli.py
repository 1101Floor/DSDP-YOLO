"""Commands for training, validation, inference, and analysis."""

import argparse
import json
from pathlib import Path

from .common import MODELS, PLAN, PROTOCOL, __version__


def parser():
    p = argparse.ArgumentParser(
        prog="python -m dsdp", description="DSDP-YOLO 4.3.0 | UAV oil-spill detection"
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def command(k, desc, *, data=False, device=False, out=True, model=False, seed=False):
        x = sub.add_parser(k, help=desc, description=desc)
        if data:
            x.add_argument("--data", type=Path, required=True, help="prepared data directory")
        if device:
            x.add_argument("--device", default="auto", help="auto, cpu, cuda:0 or GPU index")
        if out:
            x.add_argument("--out", type=Path, required=True, help="output directory")
        if model:
            x.add_argument("--model", choices=MODELS, default="F")
        if seed:
            x.add_argument("--seed", type=int, default=0)
        return x

    def training(x):
        x.add_argument("--epochs", type=int, default=PROTOCOL["train"]["epochs"])
        x.add_argument(
            "--size",
            type=int,
            default=PROTOCOL["train"]["imgsz"],
            help="image size, multiple of 32 and at least 128",
        )
        x.add_argument("--batch", type=int, default=PROTOCOL["train"]["batch"])
        x.add_argument("--workers", type=int, default=0)
        x.add_argument("--limit-steps", type=int, default=0, help="diagnostic only, 0 runs the whole epoch")
        x.add_argument(
            "--limit-valid", type=int, default=0, help="diagnostic only, 0 evaluates all validation images"
        )
        x.add_argument("--resume", action="store_true", help="continue from an exact epoch boundary")

    def display(x):
        x.add_argument(
            "--display",
            type=float,
            default=PROTOCOL["evaluation"]["display_floor"],
            help="display only, independent of quantitative evaluation",
        )

    command("doctor", "Display local runtime, GPU and operator availability", out=False, device=True)
    command("plan", "Export the 44 training and 52 evaluation tasks")
    x = command("stats", "Recalculate paired estimates from validation detections", data=True)
    x.add_argument("--runs", type=Path, required=True, help="Study folder with selected checkpoints")
    x = command("fetch", "Download and check public source archives")
    x.add_argument("--which", choices=["lados", "port", "both"], default="both")
    x = command("prepare", "Convert LADOS polygons and optional port masks into a new directory")
    x.add_argument("--lados", type=Path, required=True)
    x.add_argument("--port", type=Path)
    command("audit", "Integrity, duplicates, DCT and localization checks", data=True)
    command(
        "architecture", "Render the A and F layer comparison and DPMA graph from live models", device=True
    )
    x = command(
        "inspect",
        "Materialize the model graph, feature shapes and layer parameters",
        model=True,
        device=True,
    )
    x = command(
        "train",
        "Train one selected architecture from random initialization",
        data=True,
        device=True,
        model=True,
        seed=True,
    )
    training(x)
    x = command("eval", "Evaluate a validation-selected checkpoint", data=True, device=True)
    x.add_argument("--weights", required=True, type=Path)
    x.add_argument("--split", choices=["valid", "test", "port"], required=True)
    x.add_argument("--limit", type=int, default=0, help="cap image count in diagnostics only")
    x = command("predict", "Run an actual model on one input image", device=True)
    x.add_argument("--weights", required=True, type=Path)
    x.add_argument("--source", required=True, type=Path)
    display(x)
    x = command(
        "profile",
        "Measure forward latency and throughput at batches 1 and 2, plus CPU THOP counts",
        device=True,
    )
    x.add_argument("--warmup", default=PROTOCOL["benchmark"]["warmup"], type=int)
    x.add_argument("--repeats", default=PROTOCOL["benchmark"]["repeats"], type=int)
    x.add_argument("--models", nargs="+", choices=MODELS, default=PLAN["test"])
    x.add_argument("--runs", type=Path, help="Frozen study folder for timing selected weights")
    x.add_argument("--data", type=Path, help="Prepared images for the selected-weight benchmark")
    x.add_argument(
        "--blocks",
        type=int,
        default=PROTOCOL["benchmark"]["blocks"],
        help="Number of separately warmed blocks",
    )

    x = command(
        "run", "Train, freeze, evaluate and tabulate the full study in stages", data=True, device=True
    )
    training(x)
    x.add_argument("--stage", choices=["all", "train", "evaluate", "report"], default="all")
    x = command("report", "Verify detections and generate tables from the study", data=True)
    x.add_argument("--runs", required=True, type=Path)
    x = command(
        "replay", "Verify recorded detections and recompute metrics without running inference", data=True
    )
    mode = x.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs", type=Path, help="complete study folder")
    mode.add_argument("--evaluation", type=Path, help="single evaluation folder, containing metrics.json")
    x = command(
        "examples",
        "Generate prediction comparisons from the eight checkpoints",
        data=True,
        device=True,
        seed=True,
    )
    x.add_argument("--runs", required=True, type=Path)
    display(x)
    x = command("gradcam", "Generate new Oil-score Grad-CAM maps for three images", data=True, device=True)
    x.add_argument("--runs", required=True, type=Path)
    x.add_argument("--layer", type=int, choices=[15, 18, 21], default=PROTOCOL["gradcam"]["layer"])
    x = command("challenges", "Draw four annotated LADOS validation images")
    x.add_argument("--lados", type=Path, required=True)
    x = command("charts", "Plot measured validation and seed results")
    x.add_argument("--summary", type=Path, required=True)
    x = command("convergence", "Plot A and F validation trajectories from their selected training runs")
    x.add_argument("--runs", type=Path, required=True)
    x = command(
        "smoke", "Verify training, updating, reloading and evaluation on real data", data=True, device=True
    )
    x.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    x.add_argument("--size", type=int, default=640)
    return p


def dispatch(a):
    if a.cmd == "stats":
        from .stats import from_study

        return from_study(a.data, a.runs, a.out)
    if a.cmd == "plan":
        from .study import plan

        return plan(a.out)
    if a.cmd == "fetch":
        from .data import fetch

        return fetch(a.out, a.which)
    if a.cmd == "prepare":
        from .data import prepare

        return prepare(a.lados, a.port, a.out)
    if a.cmd == "audit":
        from .audit import audit

        return audit(a.data, a.out)
    if a.cmd == "architecture":
        from .architecture import architecture

        return architecture(a.out, a.device)
    if a.cmd in ["inspect", "doctor"]:
        from .checks import doctor, inspect_net

        if a.cmd == "doctor":
            return doctor(a.device)
        return inspect_net(a.model, a.device, a.out)
    if a.cmd == "smoke":
        from .checks import smoke

        return smoke(a.data, a.out, a.device, a.models, a.size)
    if a.cmd in ["train", "run"]:
        common = dict(
            device=a.device,
            epochs=a.epochs,
            size=a.size,
            batch=a.batch,
            workers=a.workers,
            limit=a.limit_steps,
            limit_valid=a.limit_valid,
            resume=a.resume,
        )
        if a.cmd == "train":
            from .training import train

            return train(a.data, a.out, a.model, a.seed, **common)
        from .study import run

        return run(a.data, a.out, a.stage, **common)
    if a.cmd == "eval":
        from .training import evaluate_weights

        return evaluate_weights(a.data, a.weights, a.split, a.out, a.device, a.limit)["oil"]
    if a.cmd == "profile":
        from .profile import profile

        return profile(a.out, a.device, a.warmup, a.repeats, a.models, a.runs, a.data, a.blocks)
    if a.cmd == "report":
        from .common import write
        from .replay import replay_study
        from .study import report

        replay = replay_study(a.data, a.runs)
        summary = report(a.runs, a.out)
        write(a.out / "replay.json", replay)
        return summary
    if a.cmd == "replay":
        from .common import fresh, write
        from .replay import replay_one, replay_study

        if a.runs:
            result = replay_study(a.data, a.runs, a.out)
            return {k: v for k, v in result.items() if k != "records"}
        result = replay_one(a.data, a.evaluation)
        write(fresh(a.out) / "replay.json", result)
        return result
    from . import figures

    if a.cmd == "predict":
        return {"detections": figures.predict_file(a.weights, a.source, a.out, a.device, a.display)}
    if a.cmd == "examples":
        return figures.examples(a.data, a.runs, a.out, a.seed, a.display, a.device)
    if a.cmd == "gradcam":
        return figures.gradcam(a.data, a.runs, a.out, a.device, a.layer)
    if a.cmd == "challenges":
        return figures.challenges(a.lados, a.out)
    if a.cmd == "charts":
        return figures.charts(a.summary, a.out)
    if a.cmd == "convergence":
        return figures.convergence(a.runs, a.out)
    raise ValueError(a.cmd)


def main(args=None):
    a = parser().parse_args(args)
    result = dispatch(a)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
