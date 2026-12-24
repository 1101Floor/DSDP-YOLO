"""Plan, execute and verify the complete DSDP-YOLO study."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from dsdp.common import PROTOCOL, SPEC, code_id, digest, fresh, read, write
from dsdp.study import plan, run


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", required=True, type=Path, help="New run directory, separate from the code and data"
    )
    p.add_argument(
        "--mode",
        choices=("plan", "trial", "epoch", "full"),
        default="plan",
        help="plan = list tasks, trial = 3 batches/job, epoch = all training data once per job, full = 300 epochs/job",
    )
    p.add_argument("--data", type=Path, help="Prepared data directory with both LADOS and port test data")
    p.add_argument("--lados", type=Path, help="Optional LADOS COCO archive to render Fig. 3 polygons")
    p.add_argument("--device", default="auto", help="auto, cpu or 0 for the first CUDA device")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument(
        "--trial-valid",
        type=int,
        default=None,
        help="Validation image cap for trial mode only. Set to 0 for all images.",
    )

    p.add_argument("--display", type=float, default=PROTOCOL["evaluation"]["display_floor"])
    p.add_argument("--layer", type=int, choices=[15, 18, 21], default=PROTOCOL["gradcam"]["layer"])
    p.add_argument("--resume", action="store_true", help="Use the same command and directory to continue")
    a = p.parse_args(argv)
    if a.mode != "plan" and not a.data:
        p.error("Use --data with trial, epoch or full")
    if a.trial_valid is not None and (a.mode != "trial" or a.trial_valid < 0):
        p.error("Use a nonnegative --trial-valid only with --mode trial")
    if a.trial_valid is None:
        a.trial_valid = 10 if a.mode == "trial" else 0
    if not PROTOCOL["evaluation"]["candidate_floor"] <= a.display <= 1 or a.workers < 0:
        p.error("Invalid display threshold or worker count")
    return a


def complete_folder(path, fn):
    """Publish a stage only after it finishes. No previous work is deleted."""
    if path.exists():
        if not (path / "completed.json").exists():
            raise ValueError(f"Incomplete or unrelated destination {path}")
        manifest = read(path / "completed.json")
        files = {
            p.relative_to(path).as_posix(): digest(p)
            for p in path.rglob("*")
            if p.is_file() and p != path / "completed.json"
        }
        if files != manifest:
            raise ValueError(f"Completed files have changed in {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(mkdtemp(prefix="partial-" + path.name + "-", dir=path.parent))
    fn(temporary)
    write(
        temporary / "completed.json",
        {p.relative_to(temporary).as_posix(): digest(p) for p in temporary.rglob("*") if p.is_file()},
    )
    temporary.rename(path)


def main(argv=None):
    a = options(argv)
    root = a.out
    manifest = dict(mode=a.mode, source_sha256=code_id(), protocol=SPEC)
    if a.mode != "plan":
        from dsdp.checks import doctor
        from dsdp.data import SOURCES, fingerprint

        runtime = doctor(a.device)
        if a.mode == "full" and not runtime["device"].startswith("cuda"):
            raise ValueError("The study specifies CUDA AMP. Use trial for a CPU check.")
        if a.lados is not None and (not a.lados.is_file() or digest(a.lados) != SOURCES["lados"][2]):
            raise ValueError("Supply the official LADOS zip or omit --lados")
        manifest.update(
            environment=runtime,
            display=a.display,
            workers=a.workers,
            layer=a.layer,
            trial_valid=a.trial_valid,
            dataset=fingerprint(a.data, ["train", "valid", "test", "port"]),
            fig3=a.lados is not None,
        )
    if a.resume:
        if read(root / "request.json") != manifest:
            raise ValueError("Data, mode, environment or settings changed. Choose a fresh directory.")
    else:
        fresh(root)
        write(root / "request.json", manifest)
    complete_folder(root / "plan", plan)
    if a.mode == "plan":
        print("Planned 44 training jobs and 52 evaluations. No models trained.")
        return
    from dsdp.architecture import architecture
    from dsdp.audit import audit
    from dsdp.cases import validate_cases
    from dsdp.figures import challenges, charts, convergence, examples, gradcam
    from dsdp.profile import profile

    complete_folder(root / "audit", lambda d: audit(a.data, d))
    complete_folder(root / "architecture", lambda d: architecture(d, a.device))
    if a.lados:
        complete_folder(root / "polygons", lambda d: challenges(a.lados, d))
    study = root / "study"
    print("Training mode", a.mode, flush=True)
    run(
        a.data,
        study,
        stage="train",
        device=a.device,
        workers=a.workers,
        epochs=PROTOCOL["train"]["epochs"] if a.mode == "full" else 1,
        size=PROTOCOL["train"]["imgsz"],
        batch=PROTOCOL["train"]["batch"],
        limit=3 if a.mode == "trial" else 0,
        limit_valid=a.trial_valid,
        resume=a.resume,
    )
    complete_folder(study / "benchmark", lambda d: profile(d, a.device, runs=study, data=a.data))
    run(a.data, study, stage="evaluate", device=a.device, resume=a.resume)
    info = run(a.data, study, stage="report", device=a.device, resume=a.resume)
    complete_folder(root / "charts", lambda d: charts(study / "summary", d))
    complete_folder(root / "learning", lambda d: convergence(study, d))
    complete_folder(root / "cases", lambda d: examples(a.data, study, d, 0, a.display, a.device))
    complete_folder(root / "gradcam", lambda d: gradcam(a.data, study, d, a.device, a.layer))
    verified = validate_cases(root / "cases", a.data, study, read(study / "selection.json"))
    replay = read(study / "summary/replay.json")
    result = dict(
        mode=a.mode,
        scope=info["scope"],
        runs=info["runs"],
        evaluations=info["evaluations"],
        replayed_images=replay["image_records"],
        case_check=verified,
        selection_sha256=digest(study / "selection.json"),
        summary_sha256=digest(study / "summary/summary.json"),
        note="All metrics are from this invocation series. Diagnostic jobs test the software only.",
    )
    write(root / "completed.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
