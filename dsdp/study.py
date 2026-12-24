"""Single source of run IDs. Lock selected checkpoints before access to held-out data."""

import gc
import math
from pathlib import Path

from .common import (
    MODELS,
    NAMES,
    PLAN,
    PROTOCOL,
    SPEC,
    code_id,
    csv_in,
    csv_out,
    digest,
    fresh,
    read,
    write,
)
from .data import EXPECTED, fingerprint, rows_for
from .stats import fraction, gain_pp, moments, summarize
from .tables import COMPARISONS, METRICS, render


def jobs():
    a = [(m, s) for s in PLAN["seeds"] for m in PLAN["ablations"]]
    b = [(m, 0) for m in PLAN["test"] if m not in PLAN["ablations"]]
    return a + b


def work(root, model, seed):
    return Path(root) / model / f"seed-{seed}"


def evaluate_jobs():
    return [(m, s, "valid") for m, s in jobs()] + [(m, 0, k) for k in ["test", "port"] for m in PLAN[k]]


def plan(out):
    out = fresh(out)
    a = [
        dict(
            model=m,
            seed=s,
            name=MODELS[m]["name"],
            role="ablation" if m in PLAN["ablations"] else "additional comparator",
        )
        for m, s in jobs()
    ]
    b = [dict(model=m, seed=s, split=k) for m, s, k in evaluate_jobs()]
    csv_out(out / "training.csv", a)
    csv_out(out / "evaluation.csv", b)
    return {"training": len(a), "validation": len(a), "test": len(PLAN["test"]), "port": len(PLAN["port"])}


def release_memory():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def validate_run(folder, m, s):
    from .training import metadata

    path = folder / "best.safetensors"
    return check_selection(folder, m, s, metadata(path), digest(path))


def check_selection(folder, m, s, meta, expected_sha256):
    """Check epoch selection against the actual or archived model identity and training history."""
    from .training import MAX_AMP_BACKOFFS, run_spec

    result = read(folder / "result.json")
    if (meta["model"], meta["seed"], meta["selected_on"]) != (m, s, "valid"):
        raise ValueError(f"Unexpected model, seed or selection source in {folder}")
    if meta["kind"] != "selected" or result["completed"] != meta["epochs"]:
        raise ValueError("Unfinished training")
    spec = run_spec(
        m, s, meta["epochs"], meta["input_size"], meta["batch"], meta["max_steps"], meta["validation_limit"]
    )
    if not meta["amp"]:
        spec["scope"] = "diagnostic"
    if "backend" in meta:
        backend = meta["backend"]
        ordered = meta["device"].startswith("cuda") and (MODELS[m].get("hdsb") or m == "rtdetr")
        if (
            not backend["deterministic_algorithms"]
            or backend["warn_only"]
            or backend["ordered_sampling"] != bool(ordered)
        ):
            raise ValueError("Training backend differs from the fixed-order protocol")
    settings = read(folder / "run.json")
    if any(meta[k] != v for k, v in spec.items()) or any(
        settings.get(k) != v or result.get(k) != v
        for k, v in meta.items()
        if k not in {"kind", "epoch", "fitness", "selected_on"}
    ):
        raise ValueError("Training manifest, checkpoint and result differ")
    best = result["selected"]
    if expected_sha256 != best["sha256"] or (best["epoch"], best["fitness"]) != (
        meta["epoch"],
        meta["fitness"],
    ):
        raise ValueError(f"Checkpoint differs from selected model: {m}/{s}")
    trace = csv_in(folder / "history.csv")
    if len(trace) != meta["epochs"] or max(float(v["fitness"]) for v in trace) != best["fitness"]:
        raise ValueError("Checkpoint selection disagrees with trace")
    expected_steps = math.ceil(EXPECTED["train"][0] / meta["batch"])
    if meta["max_steps"]:
        expected_steps = min(expected_steps, meta["max_steps"])
    if int(max(trace, key=lambda r: float(r["fitness"]))["epoch"]) != best["epoch"]:
        raise ValueError("Selection must use the earliest highest scoring epoch")
    for epoch, row in enumerate(trace, start=1):
        ma, mb = float(row["map50"]), float(row["map5095"])
        a, b = PROTOCOL["evaluation"]["fitness"]
        retries = int(row.get("ciou_fp32_retries", 0))
        uses_ciou = m not in ("v5s", "rtdetr") and not MODELS[m].get("wiou")
        if not 0 <= retries <= expected_steps or (retries and not (meta["amp"] and uses_ciou)):
            raise ValueError(f"Inconsistent CIoU retry count at epoch {epoch} in {folder}")
        if (
            int(row["epoch"]) != epoch
            or int(row["steps"]) < 1
            or int(row["skipped"]) < 0
            or (
                "amp_backoffs" in row
                and (
                    int(row["skipped"]) != 0
                    or not 0 <= int(row["amp_backoffs"]) <= MAX_AMP_BACKOFFS * expected_steps
                    or (not meta["amp"] and int(row["amp_backoffs"]) != 0)
                )
            )
            or int(row["steps"]) + int(row["skipped"]) != expected_steps
            or not math.isfinite(float(row["loss"]))
            or not 0 <= ma <= 1
            or not 0 <= mb <= 1
            or not math.isclose(a * ma + b * mb, float(row["fitness"]), abs_tol=1e-12)
        ):
            raise ValueError(f"Invalid training trace in {folder} at epoch {epoch}")
    if settings.get("config") != PROTOCOL or settings.get("model_spec") != MODELS[m]:
        raise ValueError("Training configuration differs from the declared protocol")
    for key, metric in [
        ("confidence", "threshold"),
        ("oil_precision", "precision"),
        ("oil_recall", "recall"),
    ]:
        if not all(0 <= float(row[key]) <= 1 for row in trace):
            raise ValueError(f"Invalid {metric} on the validation set")
    if result.get("history_sha256") != digest(folder / "history.csv"):
        raise ValueError("Training history has changed")
    return meta, best["sha256"]


def freeze(root):
    root = Path(root)
    allhash = {}
    invariant = None
    for m, s in jobs():
        meta, h = validate_run(work(root, m, s), m, s)
        if meta["protocol"] != SPEC or meta["labels"] != NAMES:
            raise ValueError("Protocol drift")
        common = {
            k: meta[k]
            for k in (
                "dataset",
                "protocol",
                "scope",
                "version",
                "epochs",
                "input_size",
                "batch",
                "max_steps",
                "validation_limit",
                "amp",
                "code_sha256",
                "runtime",
            )
        }
        if "backend" in meta:
            common["backend"] = {k: v for k, v in meta["backend"].items() if k != "ordered_sampling"}
        if invariant and invariant != common:
            raise ValueError("Mixed data, software or training settings")
        invariant = common
        allhash[f"{m}/{s}"] = h
    if len(set(allhash.values())) != len(allhash):
        raise ValueError("Unexpected identical checkpoint reused")
    lock = dict(shared=invariant, selected=allhash)
    path = root / "selection.json"
    if path.exists() and read(path) != lock:
        raise ValueError("Frozen selection has changed")
    if not path.exists():
        write(path, lock)
    return lock


def run(
    data,
    root,
    stage="all",
    device="auto",
    workers=0,
    epochs=300,
    size=640,
    batch=2,
    limit=0,
    limit_valid=0,
    resume=False,
):
    from .training import evaluate_weights, run_spec, train

    data, root = Path(data), Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if stage in ("train", "all"):
        for split in ("train", "valid"):
            rows_for(data, split, True)
        for m, s in jobs():
            target = work(root, m, s)
            if resume and (target / "result.json").exists():
                meta, _ = validate_run(target, m, s)
                spec = run_spec(m, s, epochs, size, batch, limit, limit_valid)
                if not meta["amp"]:
                    spec["scope"] = "diagnostic"
                if (
                    any(meta[k] != v for k, v in spec.items())
                    or meta["dataset"] != fingerprint(data, ["train", "valid"])
                    or meta["code_sha256"] != code_id()
                ):
                    raise ValueError("Cannot mix different training invocations")
                continue
            if (root / "selection.json").exists():
                raise ValueError("Training is already frozen")
            continuing = resume and (target / "run.json").exists()
            train(
                data,
                target,
                m,
                s,
                device,
                epochs,
                size,
                batch,
                workers,
                limit,
                limit_valid,
                continuing,
                False,
            )
            release_memory()
        freeze(root)
    if stage == "all":
        from .profile import profile

        benchmark = root / "benchmark"
        if resume and (benchmark / "provenance.json").is_file():
            get_profiles(root, freeze(root))
        else:
            profile(benchmark, device, runs=root, data=data)
    if stage in ("evaluate", "all"):
        locked = freeze(root)
        if locked["shared"]["code_sha256"] != code_id():
            raise ValueError("Use matching release sources")
        n = locked["shared"]["validation_limit"]
        for split in ("valid", "test", "port"):
            rows_for(data, split, True)
        for m, s, part in evaluate_jobs():
            folder = work(root, m, s)
            target = folder / part
            if resume and (target / "metrics.json").exists():
                previous = validate_metrics(target, m, s, part, locked)
                if previous["provenance"]["split_hash"] != fingerprint(data, [part]):
                    raise ValueError("A previously evaluated split has changed")
                continue
            res = evaluate_weights(
                data,
                folder / "best.safetensors",
                part,
                target,
                device,
                n if part == "valid" else 0,
                False,
                resume,
            )
            print(m, s, part, "AP50:95", res["oil"]["ap5095"], flush=True)
            release_memory()
    if stage in ("report", "all"):
        from .replay import replay_study

        audit = replay_study(data, root, None)
        dest = root / "summary"
        if resume and (dest / "summary.json").is_file():
            if read(dest / "replay.json") != audit:
                raise ValueError("Saved replay record differs from the evaluated detections")
            return validated_summary(dest, root)
        from tempfile import mkdtemp

        if dest.exists():
            raise FileExistsError(f"Existing summary. Use --resume or choose a new output: {dest}")
        staging = Path(mkdtemp(prefix="partial-summary-", dir=root))
        result = report(root, staging)
        write(staging / "replay.json", audit)
        staging.rename(dest)
        return result
    return {"stage": stage, "runs": len(jobs()), "complete": True}


def same_study(meta, lock):
    for name, expected in lock["shared"].items():
        value = meta.get(name)
        if name == "backend" and isinstance(value, dict):
            value = {k: v for k, v in value.items() if k != "ordered_sampling"}
        if value != expected:
            return False
    return True


def validate_metrics(out, m, s, part, lock):
    r = read(out / "metrics.json")
    meta = r["provenance"]
    if (m, s, part) != (r["model"], meta["seed"], r["split"]) or meta["model"] != m:
        raise ValueError("Missing or swapped evaluation")
    if not same_study(meta, lock):
        raise ValueError("Evaluation run differs from the locked study")
    if meta["checkpoint_sha256"] != lock["selected"][f"{m}/{s}"]:
        raise ValueError("Unfrozen checkpoint")
    if meta["protocol"] != SPEC or meta["scope"] != lock["shared"]["scope"]:
        raise ValueError("Mixed protocols or diagnostic/reference runs")
    if meta["evaluation_code_sha256"] != lock["shared"]["code_sha256"]:
        raise ValueError("Code drift")
    limit = lock["shared"]["validation_limit"] if part == "valid" else 0
    if meta["limit"] != limit:
        raise ValueError("Evaluation limit differs from the study")
    expected = EXPECTED[part][0]
    if r["images"] != (min(limit, expected) if limit else expected):
        raise ValueError("Incomplete evaluation")
    if (
        digest(out / "predictions.jsonl") != r["predictions_sha256"]
        or digest(out / "oil_curve.csv") != r["curve_sha256"]
    ):
        raise ValueError("Predictions or P/R curves have changed")
    if r["settings"] != PROTOCOL["evaluation"] or meta["dataset"] != lock["shared"]["dataset"]:
        raise ValueError("Different evaluation configuration or training data")
    if r["oil"] != r["classes"]["Oil"] or r["input_size"] != lock["shared"]["input_size"]:
        raise ValueError("Oil metrics or evaluation size changed")
    verify_point(out, r)
    if part == "valid":
        selected = csv_in(out.parent / "history.csv")[meta["epoch"] - 1]
        for key, value in [
            ("fitness", r["fitness"]),
            ("oil_ap50", r["oil"]["ap50"]),
            ("oil_ap5095", r["oil"]["ap5095"]),
            ("oil_precision", r["oil"]["precision"]),
            ("oil_recall", r["oil"]["recall"]),
            ("confidence", r["threshold"]),
        ]:
            if not math.isclose(float(selected[key]), value, rel_tol=1e-4, abs_tol=1e-6):
                raise ValueError(f"Validation {key} differs after checkpoint reload")
        if not math.isclose(meta["fitness"], r["fitness"], rel_tol=1e-4, abs_tol=1e-6):
            raise ValueError("Reloaded validation fitness differs from checkpoint fitness")
    return r


def verify_point(out, record):
    """Verify the actual PR operating point against its full confidence sweep."""
    import numpy as np
    from ultralytics.utils.metrics import smooth

    curve = csv_in(out / "oil_curve.csv")
    if len(curve) != 1000:
        raise ValueError("Incomplete precision-recall curve")
    avg = np.array([float(row["mean_f1"]) for row in curve])
    if not np.isfinite(avg).all():
        raise ValueError("Nonfinite precision-recall curve")
    i = int(smooth(avg, PROTOCOL["evaluation"]["smoothing"]).argmax())
    if record["operating_index"] != i or record["threshold"] != float(curve[i]["confidence"]):
        raise ValueError("Operating point differs from the mean F1 peak")
    if any(record["oil"][k] != float(curve[i][k]) for k in ("precision", "recall", "f1")):
        raise ValueError("Oil precision, recall or F1 differs from the selected curve point")
    key = "port_operating_point" if record["split"] == "port" else "operating_point"
    if record["protocol"] != PROTOCOL["evaluation"][key]:
        raise ValueError("Different operating-point method")


def report_files(root):
    files = [work(root, m, s) / k / "metrics.json" for m, s, k in evaluate_jobs()]
    files.append(root / "selection.json")
    if (root / "benchmark" / "provenance.json").is_file():
        files.append(root / "benchmark" / "provenance.json")
    return {p.relative_to(root).as_posix(): digest(p) for p in files}


def validated_summary(dest, root=None):
    dest = Path(dest)
    info = read(dest / "summary.json")
    if root is not None and info["inputs"] != report_files(Path(root)):
        raise ValueError("Manifest changed. Write the new report to a fresh directory.")
    outputs = {p.relative_to(dest).as_posix(): digest(p) for p in dest.rglob("*.csv")}
    outputs["statistics/summary.json"] = digest(dest / "statistics/summary.json")
    if info["outputs"] != outputs:
        raise ValueError("Report tables have changed since compilation")
    return info


def get_profiles(root, lock):
    directory = root / "benchmark"
    if not (directory / "profile.csv").is_file():
        return {}
    benchmark = read(directory / "provenance.json")
    if benchmark["protocol"] != SPEC or benchmark["code_sha256"] != lock["shared"]["code_sha256"]:
        raise ValueError("Benchmark and study use different software revisions")
    items = csv_in(directory / "profile.csv")
    if len(items) != len(PLAN["test"]) or {row["model"] for row in items} != set(PLAN["test"]):
        raise ValueError("The comparator timing table requires one measurement per model")
    for filename in ["profile.csv", "timing_batches.csv"] + [item["model"] + ".json" for item in items]:
        if (
            filename not in benchmark["measurements"]
            or digest(directory / filename) != benchmark["measurements"][filename]
        ):
            raise ValueError("Benchmark data have changed")
    if benchmark.get("basis") != "selected" or benchmark.get("selection_sha256") != digest(
        root / "selection.json"
    ):
        raise ValueError("Use a benchmark of the selected study checkpoints")
    from .profile import timing_row, validate_timing

    times = []
    same = None
    for row in items:
        expected = lock["selected"][row["model"] + "/0"]
        trace = read(directory / (row["model"] + ".json"))
        validate_timing(row, trace, expected)
        if (
            any(trace[k] != benchmark[k] for k in ("warmup", "repeats", "blocks", "basis", "image_ids"))
            or trace["scope"] != lock["shared"]["scope"]
            or not trace["forward_only"]
        ):
            raise ValueError("Benchmark procedure changed")
        flags = {
            k: trace[k]
            for k in (
                "device",
                "device_name",
                "platform",
                "cuda",
                "cudnn",
                "timer",
                "cudnn_benchmark",
                "cudnn_deterministic",
                "allow_tf32_cudnn",
                "allow_tf32_matmul",
            )
        }
        if same is not None and same != flags:
            raise ValueError("Mixed hardware, timers or numeric settings")
        same = flags
        times.extend(timing_row(row["model"], row["scope"], t) for t in (trace, trace["batch_two"]))
    if csv_in(directory / "timing_batches.csv") != [{k: str(v) for k, v in r.items()} for r in times]:
        raise ValueError("Benchmark rows differ from the measured intervals")
    return {row["model"]: row for row in items}


def report(root, out):
    root = Path(root)
    return compile_tables(root, out, freeze(root))


def compile_tables(root, out, lock):
    """Compile results after verifying a live selection or validating an archived experiment."""
    dataset = {}
    records = {}
    for m, s, k in evaluate_jobs():
        r = validate_metrics(work(root, m, s) / k, m, s, k, lock)
        h = r["provenance"]["split_hash"]
        if dataset.setdefault(k, h) != h:
            raise ValueError("Mixed dataset split fingerprints")
        records[m, s, k] = r
    profiles = get_profiles(root, lock)
    if profiles and read(root / "benchmark/provenance.json")["valid_split"] != dataset["valid"]:
        raise ValueError("Timing and validation data differ")
    out = fresh(out)
    fields = METRICS
    kind = lock["shared"]["scope"]

    def raw_row(m, s, k):
        oil = records[m, s, k]["oil"]
        return dict(scope=kind, model=m, seed=s, split=k, **{col: oil[col] for col in fields})

    csv_out(out / "measurements.csv", [raw_row(*key) for key in records])

    def row(m, s, k):
        data = raw_row(m, s, k)
        return {**data, **{c: fraction(data[c]) for c in fields}}

    validation = [row(m, s, "valid") for m, s in jobs() if m in PLAN["ablations"]]
    stats = summarize(validation, out / "statistics", "model evaluations / " + kind)
    csv_out(out / "table_04.csv", validation)
    csv_out(out / "table_03.csv", [row(m, 0, "valid") for m in "ABCDEF"])
    csv_out(
        out / "table_05.csv",
        [
            dict(
                scope=kind,
                model=t["model"],
                precision_seed0=row(t["model"], 0, "valid")["precision"],
                recall_seed0=row(t["model"], 0, "valid")["recall"],
                **{k: v for k, v in t.items() if k != "model"},
            )
            for t in csv_in(out / "statistics/mean_sd.csv")
        ],
    )
    csv_out(
        out / "table_06.csv",
        [
            dict(scope=kind, **r)
            for r in csv_in(out / "statistics/contrasts.csv")
            if r["contrast"] in COMPARISONS
        ],
    )
    csv_out(out / "table_01.csv", [row(m, 0, k) for k in ["test", "port"] for m in ("A", "F")])
    csv_out(out / "table_07.csv", [row(m, 0, "test") for m in PLAN["test"]])
    # Computational measurements use their own explicitly timed forward runs.
    csv_out(
        out / "table_02.csv",
        [
            dict(
                row(m, 0, "valid"),
                **{k: profiles.get(m, {}).get(k, "") for k in ("trainable", "gflops", "latency_ms", "fps")},
            )
            for m in ["v5s", "A", "cbam", "v9c", "rtdetr", "F"]
        ],
    )

    def gain(k):
        a = row("A", 0, k)
        f = row("F", 0, k)
        return dict(
            scope=kind, model="F-A (pp)", seed=0, split=k, **{c: gain_pp(f[c], a[c]) for c in fields}
        )

    # The two Table 8 entries use changes in AP, in percentage points.
    csv_out(
        out / "table_08.csv",
        [
            dict(
                scope=kind,
                metric=k,
                gain_pp=gain("test")[k],
                A=row("A", 0, "test")[k],
                F=row("F", 0, "test")[k],
            )
            for k in ("ap50", "ap5095")
        ],
    )
    csv_out(out / "table_09.csv", [row("A", 0, "port"), row("F", 0, "port"), gain("port")])
    # Trace all precision and recall values back to the selected confidence and weight.
    csv_out(
        out / "operating_points.csv",
        [
            dict(
                scope=kind,
                model=m,
                seed=s,
                split=k,
                images=r["images"],
                oil_targets=r["oil"]["targets"],
                confidence=r["threshold"],
                curve_index=r["operating_index"],
                function=r["protocol"],
                smoothing=PROTOCOL["evaluation"]["smoothing"],
                precision=r["oil"]["precision"],
                recall=r["oil"]["recall"],
                f1=r["oil"]["f1"],
                checkpoint_sha256=r["provenance"]["checkpoint_sha256"],
                predictions_sha256=r["predictions_sha256"],
                curve_sha256=r["curve_sha256"],
            )
            for (m, s, k), r in records.items()
        ],
    )
    # Retain the ten individual AP values, including changes in opposite directions.
    points = []
    for (model, seed, split), item in records.items():
        for j, ap in enumerate(item["oil"]["by_iou"]):
            points.append(
                dict(
                    scope=kind, model=model, seed=seed, split=split, iou=f"{0.50 + j * 0.05:.2f}", oil_ap=ap
                )
            )
    csv_out(out / "oil_by_iou.csv", points)

    changes = []
    for label in ("F-A", "E-A", "E-B-C+A", "F-G-H+D"):
        weights = PROTOCOL["statistics"]["comparisons"][label]
        for j in range(10):
            values = [
                100 * math.fsum(w * records[m, s, "valid"]["oil"]["by_iou"][j] for m, w in weights.items())
                for s in PLAN["seeds"]
            ]
            avg, sample_sd = moments(values)
            changes.append(
                dict(
                    scope=kind,
                    split="valid",
                    contrast=label,
                    iou=f"{0.50 + j * 0.05:.2f}",
                    mean_pp=avg,
                    sample_sd_pp=sample_sd,
                )
            )
    csv_out(out / "statistics/iou_deltas.csv", changes)
    render(out, kind)
    info = {
        "inputs": report_files(root),
        "outputs": {
            **{p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*.csv")},
            "statistics/summary.json": digest(out / "statistics/summary.json"),
        },
        "scope": kind,
        "runs": len(jobs()),
        "evaluations": len(records),
        "fingerprints": dataset,
        "primary": stats["primary"],
        "benchmark_included": len(profiles) == 6,
        "warning": "Derived from this run only. A diagnostic run is ineligible for publication as a full experiment.",
    }
    write(out / "summary.json", info)
    return info
