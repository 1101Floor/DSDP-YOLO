"""Collect and verify one new study for a research-data deposit. No upload or API calls."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from dsdp.cases import validate_cases, verify_stage
from dsdp.common import PROTOCOL, ROOT, canonical, code_id, digest, fresh, read, write
from dsdp.data import rows_for
from dsdp.replay import replay_study
from dsdp.study import evaluate_jobs, get_profiles, jobs, report, validated_summary, work


def check_export(archive):
    """Stream and hash every member, without loading checkpoints or extracting the ZIP."""
    with ZipFile(archive) as z:
        names = z.namelist()
        if len({n.casefold() for n in names}) != len(names) or "evidence.json" not in names:
            raise ValueError("Duplicate names or missing evidence manifest")
        if z.getinfo("evidence.json").file_size > 4 * 1024**2:
            raise ValueError("Oversized evidence index")
        record = json.loads(z.read("evidence.json"))
        checks = record["hashes"]
        if not checks or "evidence.json" in checks or set(names) != set(checks) | {"evidence.json"}:
            raise ValueError("Incomplete evidence archive")
        for name, expected in checks.items():
            if name.startswith("/") or "\\" in name or ".." in name.split("/") or ":" in name:
                raise ValueError("Invalid archive path")
            h = hashlib.sha256()
            with z.open(name) as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != expected:
                raise ValueError(f"Different digest for {name}")
        return {
            "scope": record["scope"],
            "files": len(names),
            "checkpoints": record["selected_weights"],
            "evaluations": record["evaluations"],
            "image_cases": record["image_cases"],
            "sha256": digest(archive),
        }


def check_maps(folder, lock, data):
    todo = {(m, k, i) for m in ("A", "F") for k, i in (("test", 27), ("test", 113), ("train", 1872))}
    index = {k: {row["id"]: row["sha256"] for row in rows_for(data, k)} for k in ["train", "test"]}
    for row in read(folder / "targets.json"):
        m, k, i = row["model"], row["split"], row["id"]
        if (m, k, i) not in todo:
            raise ValueError("Unexpected activation map")
        todo.remove((m, k, i))
        if (
            row["scope"] != lock["shared"]["scope"]
            or row["rotation_ccw"] != (90 if k == "train" else 0)
            or not 0 <= row["oil_score"] <= 1
            or row["pre_normalization_max"] < 0
            or row["empty_positive_map"] != (row["pre_normalization_max"] == 0)
            or row["code_sha256"] != lock["shared"]["code_sha256"]
            or row["sha256"] != lock["selected"][m + "/0"]
            or row["activation_sha256"] != digest(folder / f"{m}_{k}_{i}.npy")
            or row["image_sha256"] != index[k][i]
            or row["seed"] != 0
            or row["layer"] not in (15, 18, 21)
            or row["target"] != PROTOCOL["gradcam"]["target"]
            or row["normalization"] != PROTOCOL["gradcam"]["normalization"]
        ):
            raise ValueError("Inconsistent activation record")
    if todo:
        raise ValueError("Incomplete activation maps")


def archive_run(root, data, archive, weights=False, allow_diagnostic=False):
    root = Path(root).resolve()
    archive = Path(archive)
    summary = validated_summary(root / "summary", root)
    if summary["scope"] != "protocol" and not allow_diagnostic:
        raise ValueError(
            "Diagnostic runs require --allow-diagnostic and cannot document publication results"
        )
    lock = read(root / "selection.json")
    if summary["scope"] != lock["shared"]["scope"] or len(lock["selected"]) != len(jobs()):
        raise ValueError("Study scope or number of selected weights differs")
    if lock["shared"]["code_sha256"] != code_id():
        raise ValueError("Use the exact source version for this run")
    get_profiles(root, lock)
    if archive.exists():
        raise FileExistsError(archive)
    replay = replay_study(data, root)
    if read(root / "summary/replay.json") != replay:
        raise ValueError("Summary replay record is missing or out of date")
    with TemporaryDirectory() as tmp:
        if report(root, Path(tmp)) != summary:
            raise ValueError("Results differ from an independent compilation of the evaluated runs")
    sources = {}

    def include(home, name, subdir="study"):
        path = (home / name).resolve()
        if (
            ".." in Path(name).parts
            or Path(name).is_absolute()
            or home not in path.parents
            or not path.is_file()
        ):
            raise ValueError(f"File outside evidence tree, or missing: {name}")
        sources[subdir + "/" + Path(name).as_posix()] = path

    for m, s in jobs():
        rel = work(root, m, s).relative_to(root)
        for fname in ["history.csv", "run.json", "result.json"] + (["best.safetensors"] if weights else []):
            include(root, rel / fname)
    for m, s, k in evaluate_jobs():
        rel = (work(root, m, s) / k).relative_to(root)
        for name in ("metrics.json", "oil_curve.csv", "predictions.jsonl"):
            include(root, rel / name)
    include(root, "selection.json")
    for name in ["summary.json", "replay.json", *summary["outputs"]]:
        include(root, "summary/" + name)
    if summary["benchmark_included"]:
        prov = read(root / "benchmark/provenance.json")
        for fname in ["provenance.json", *prov["measurements"]]:
            include(root, "benchmark/" + fname)
    for fname in ("models.yaml", "protocol.yaml", "public_splits.json"):
        include(ROOT / "configs", fname, "configuration")
    cases = 0
    if root.name == "study" and (root.parent / "request.json").is_file():
        run_info = read(root.parent / "completed.json")
        if run_info["selection_sha256"] != digest(root / "selection.json") or run_info[
            "summary_sha256"
        ] != digest(root / "summary/summary.json"):
            raise ValueError("The selected study differs from the completed run")
        examples = root.parent / "cases"
        maps = root.parent / "gradcam"
        for folder in (examples, maps):
            verify_stage(folder)
        record = validate_cases(examples, data, root, lock)
        if record != run_info["case_check"]:
            raise ValueError("Case verification changed")
        request = read(root.parent / "request.json")
        case_meta = read(examples / "evidence.json")
        if (
            request["source_sha256"] != code_id()
            or request["display"] != case_meta["display"]
            or case_meta["seed"] != 0
            or run_info["scope"] != summary["scope"]
            or (request["mode"] == "full") != (summary["scope"] == "protocol")
            or any(item["layer"] != request["layer"] for item in read(maps / "targets.json"))
        ):
            raise ValueError("Study, image or Grad-CAM settings have changed")
        cases = record["cases"]
        check_maps(maps, lock, data)
        for file in ("case_counts.csv", "fig5e_matches.csv", "fig5f_boxes.csv", "evidence.json"):
            include(examples, file, "cases")
        include(maps, "targets.json", "gradcam")
        for row in read(maps / "targets.json"):
            include(maps, f"{row['model']}_{row['split']}_{row['id']}.npy", "gradcam")
        for file in ("request.json", "completed.json"):
            include(root.parent, file, "run")
    archive.parent.mkdir(parents=True, exist_ok=True)
    part = archive.with_suffix(archive.suffix + ".partial")
    with ZipFile(part, "x", compression=ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
        checks = {}
        for key, path in sorted(sources.items()):
            checks[key] = digest(path)
            z.write(path, key)
        summary_record = dict(
            scope=summary["scope"],
            code_sha256=code_id(),
            evaluations=len(replay["records"]),
            image_cases=cases,
            selected_weights=weights,
            hashes=checks,
            purpose="Selected checkpoints, image-level records and evaluation summaries for one run.",
        )
        z.writestr("evidence.json", canonical(summary_record) + "\n")
    receipt = check_export(part)
    part.rename(archive)
    return receipt


def _check_inference(net, model, records, folder, data, device, size, batch):
    """Read one prediction record per image and compare every retained scalar in order."""
    from dsdp.common import contained
    from dsdp.dataset import bgr
    from dsdp.evaluation import infer

    total = 0
    source = folder / "predictions.jsonl"
    with source.open(encoding="utf8") as f:
        for start in range(0, len(records), batch):
            group = records[start : start + batch]
            images = [bgr(contained(data, r["image"])) for r in group]
            boxes = infer(net, model, images, device, size)
            if len(boxes) != len(group):
                raise ValueError("Incomplete inference batch")
            for rec, pred in zip(group, boxes):
                item = json.loads(f.readline())
                if (
                    item["id"] != rec["id"]
                    or item["image_sha256"] != rec["sha256"]
                    or pred.tolist() != item["detections"]
                ):
                    raise ValueError(
                        f"Predictions differ in {folder.parent.parent.name}/{folder.parent.name}/{folder.name}, image {rec['id']}. "
                        "Check the device, runtime and batch shape before interpreting a difference."
                    )
                total += len(pred)
        if f.readline():
            raise ValueError("Unexpected prediction beyond the evaluated split")
    return total


def _check_illustrations(net, meta, data, dev, index, extra, heatmaps, folder):
    """Repeat only the separate case calls and Grad-CAM operations for a selected model."""
    import cv2
    import numpy as np

    from dsdp.common import contained
    from dsdp.dataset import bgr
    from dsdp.evaluation import infer
    from dsdp.figures import CAM_IMAGES, _cam_inputs, cam_image

    m = meta["model"]
    size = meta["input_size"]
    for case in extra:
        row = index[case["split"], case["image_id"]]
        img = bgr(contained(data, row["image"]))
        found = infer(net, m, [img], dev, size)[0].tolist()
        if found != case["all_candidates_after_nms"]:
            raise ValueError(
                f"Single-image inference differs for {m} on {case['split']} {case['image_id']}"
            )
    if heatmaps:
        images = dict(zip(CAM_IMAGES, _cam_inputs(data)))
        for rec in heatmaps:
            split, i = rec["split"], rec["id"]
            image = images[split, i]
            heat, details = cam_image(net, cv2.resize(image, (size, size)), rec["layer"])
            heat = cv2.resize(heat, image.shape[1::-1])
            stored = np.load(folder / f"{m}_{split}_{i}.npy", allow_pickle=False)
            if any(rec[k] != v for k, v in details.items()) or not np.array_equal(heat, stored):
                raise ValueError(f"Activation differs for {m} on {split} {i}")


def rerun_checkpoints(root, data, lock, take, device, illustrations):
    """Replay model inference with selected safetensors, one checkpoint in memory at a time."""
    import torch

    from dsdp.common import versions
    from dsdp.model import select_device
    from dsdp.study import release_memory, validate_run
    from dsdp.training import load_model

    dev = select_device(device)
    if lock["shared"]["code_sha256"] != code_id():
        raise ValueError(
            "Use the source version that produced the checkpoints for an exact inference check"
        )
    rows = {k: rows_for(data, k, True) for k in ("valid", "test", "port")}
    index = {(k, r["id"]): r for k, values in rows.items() for r in values}
    extra, maps = [], []
    if illustrations:
        cases = read(root.parent / "cases/evidence.json")["cases"]
        extra = [r for r in cases if r["source"] == "case_inference"]
        maps = read(root.parent / "gradcam/targets.json")
    nimages = nboxes = evaluations = repeated = activations = 0
    for m, s in jobs():
        sub = work(root, m, s)
        key = f"{m}/{s}"
        name = (sub / "best.safetensors").relative_to(root.parent).as_posix()
        checkpoint = take(name)
        meta, sha = validate_run(sub, m, s)
        if sha != lock["selected"][key]:
            raise ValueError(f"Checkpoint identity changed for {key}")
        net, _ = load_model(checkpoint, dev)
        for code, seed, split in evaluate_jobs():
            if (code, seed) != (m, s):
                continue
            folder = sub / split
            expected = read(folder / "metrics.json")
            batch = meta["batch"]
            n = expected["images"]
            nboxes += _check_inference(
                net, m, rows[split][:n], folder, data, dev, meta["input_size"], batch
            )
            nimages += n
            evaluations += 1
        if s == 0 and illustrations:
            singles = [r for r in extra if r["model"] == m]
            cams = [r for r in maps if r["model"] == m]
            if singles or cams:
                _check_illustrations(net, meta, data, dev, index, singles, cams, root.parent / "gradcam")
                repeated += len(singles)
                activations += len(cams)
        del net
        release_memory()
        # Only the verified temporary copy is discarded. Keep the input archive intact.
        checkpoint.unlink()
    if evaluations != len(evaluate_jobs()) or repeated != len(extra) or activations != len(maps):
        raise ValueError("Incomplete checkpoint verification")
    return dict(
        device=str(dev),
        gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        runtime=versions(),
        checkpoints=len(jobs()),
        evaluations=evaluations,
        images=nimages,
        detections=nboxes,
        additional_image_calls=repeated,
        activation_maps=activations,
        comparison="Exact postprocessing output, case detections and Grad-CAM arrays",
    )


def replay_archive(archive, data, out=None, reinfer=False, device="auto"):
    """Recalculate from saved detections. Optionally repeat inference with the archived weights."""
    from shutil import copyfile, copyfileobj, copytree

    from dsdp.common import CFG, NAMES, PLAN, SPEC
    from dsdp.replay import verify_predictions
    from dsdp.study import check_selection, compile_tables, same_study

    receipt = check_export(archive)
    if reinfer and not receipt["checkpoints"]:
        raise ValueError("The exact inference check requires an archive exported with --with-weights")
    with TemporaryDirectory(prefix="dsdp-verify-") as folder, ZipFile(archive) as z:
        base = Path(folder)
        root = base / "study"
        manifest = json.loads(z.read("evidence.json"))
        hashes = manifest["hashes"]
        used = set()

        def take(name):
            # Only requests constructed by this verifier can create local files.
            ceiling = 256 if reinfer and name.endswith(".safetensors") else 128
            if name not in hashes or z.getinfo(name).file_size > ceiling * 1024**2:
                raise ValueError(f"Missing or oversized run record {name}")
            path = (base / name).resolve()
            if base.resolve() not in path.parents:
                raise ValueError("Invalid output location")
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, path.open("xb") as dest:
                copyfileobj(src, dest)
            if digest(path) != hashes[name]:
                raise ValueError(f"Record changed during replay: {name}")
            used.add(name)
            return path

        def expect(name, checksum):
            if hashes.get(name) != checksum:
                raise ValueError(f"Archive and recompiled record differ for {name}")
            used.add(name)

        for name in ("models.yaml", "protocol.yaml", "public_splits.json"):
            expect("configuration/" + name, digest(CFG / name))
        lock = read(take("study/selection.json"))
        shared = lock["shared"]
        producer = manifest["code_sha256"]
        identities = {f"{m}/{s}" for m, s in jobs()}
        if (
            shared["protocol"] != SPEC
            or shared["code_sha256"] != producer
            or shared["scope"] != manifest["scope"]
            or set(lock["selected"]) != identities
            or len(set(lock["selected"].values())) != len(identities)
            or manifest["evaluations"] != len(evaluate_jobs())
        ):
            raise ValueError("Invalid study identity or incomplete schedule")
        for m, s in jobs():
            sub = work(root, m, s)
            prefix = sub.relative_to(base).as_posix() + "/"
            for name in ("run.json", "result.json", "history.csv"):
                take(prefix + name)
            if manifest["selected_weights"]:
                expect(prefix + "best.safetensors", lock["selected"][f"{m}/{s}"])
        for m, s, split in evaluate_jobs():
            sub = work(root, m, s)
            prefix = (sub / split).relative_to(base).as_posix() + "/"
            for name in ("predictions.jsonl", "oil_curve.csv", "metrics.json"):
                take(prefix + name)
            if split == "valid":
                meta = read(sub / split / "metrics.json")["provenance"]
                if meta["labels"] != NAMES or not same_study(meta, lock):
                    raise ValueError("Inconsistent archived training run")
                excluded = {
                    "checkpoint_sha256",
                    "split_hash",
                    "evaluation_code_sha256",
                    "limit",
                    "runtime_evaluation",
                }
                check_selection(
                    sub,
                    m,
                    s,
                    {k: v for k, v in meta.items() if k not in excluded},
                    lock["selected"][f"{m}/{s}"],
                )
        saved = read(take("study/summary/summary.json"))
        if saved["benchmark_included"]:
            for filename in ["provenance.json", "profile.csv", "timing_batches.csv"] + [
                m + ".json" for m in PLAN["test"]
            ]:
                take("study/benchmark/" + filename)

        replay = verify_predictions(data, root, lock)
        previous = read(take("study/summary/replay.json"))
        if (
            previous["records"] != replay["records"]
            or previous["replay_code"] != producer
            or any(previous[k] != replay[k] for k in ("scope", "evaluations", "image_records"))
        ):
            raise ValueError("Stored evaluation inventory does not match recalculation")
        derived = compile_tables(root, base / "recalculated", lock)
        if saved != derived:
            raise ValueError("Table generation does not reproduce the archived summary")
        for name, sha in derived["outputs"].items():
            expect("study/summary/" + name, sha)
        if manifest["image_cases"]:
            for name in ("case_counts.csv", "fig5e_matches.csv", "fig5f_boxes.csv", "evidence.json"):
                take("cases/" + name)
            take("gradcam/targets.json")
            for m in ("A", "F"):
                for example in ("test_27", "train_1872", "test_113"):
                    take(f"gradcam/{m}_{example}.npy")
            request = read(take("run/request.json"))
            completed = read(take("run/completed.json"))
            cases = validate_cases(base / "cases", data, root, lock)
            check_maps(base / "gradcam", lock, data)
            info = read(base / "cases/evidence.json")
            if (
                completed["case_check"] != cases
                or cases["cases"] != manifest["image_cases"]
                or request["source_sha256"] != producer
                or request["protocol"] != SPEC
                or completed["selection_sha256"] != digest(root / "selection.json")
                or completed["summary_sha256"] != digest(root / "summary/summary.json")
                or completed["scope"] != shared["scope"]
                or info["display"] != request["display"]
                or info["seed"] != 0
                or (request["mode"] == "full") != (shared["scope"] == "protocol")
                or any(r["layer"] != request["layer"] for r in read(base / "gradcam/targets.json"))
            ):
                raise ValueError("Example evidence does not match this run")
        if used != set(hashes):
            raise ValueError("Unexpected files in the study archive")
        report_card = dict(
            receipt,
            image_records=replay["image_records"],
            tables=9,
            producer_code=producer,
            verification_code=code_id(),
            verification="Metrics and tables recomputed from recorded detections",
            inference_repeated=reinfer,
            training_repeated=False,
        )
        if reinfer:
            checked = rerun_checkpoints(root, data, lock, take, device, bool(manifest["image_cases"]))
            if checked["images"] != replay["image_records"]:
                raise ValueError("Number of images differs after inference")
            report_card["inference"] = checked
        if out is not None:
            from dsdp.figures import charts, render_cases, render_maps

            output = fresh(out)
            summary = output / "summary"
            copytree(base / "recalculated", summary)
            write(summary / "replay.json", replay)
            charts(summary, output / "charts")
            if manifest["image_cases"]:
                dest = fresh(output / "cases")
                render_cases(data, base / "cases", dest, summary)
                for name in ("case_counts.csv", "fig5e_matches.csv", "fig5f_boxes.csv"):
                    copyfile(base / "cases" / name, dest / name)
                render_maps(data, base / "gradcam", fresh(output / "gradcam"))
            write(output / "verification.json", report_card)
        return report_card


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Study folder containing selection.json")
    source.add_argument(
        "--verify", type=Path, help="Check all member digests in an existing result archive"
    )
    source.add_argument(
        "--replay",
        type=Path,
        help="Recompute a result archive against the public data without loading weights",
    )
    p.add_argument("--data", type=Path, help="Prepared public dataset")
    p.add_argument("--out", type=Path, help="New ZIP filename or optional output folder for --replay")
    p.add_argument(
        "--with-weights", action="store_true", help="Include the validation-selected checkpoints"
    )
    p.add_argument(
        "--allow-diagnostic", action="store_true", help="Allow a separately marked software-test archive"
    )
    p.add_argument(
        "--reinfer",
        action="store_true",
        help="Repeat model inference during replay of an archive that includes weights",
    )
    p.add_argument("--device", help="Inference-check device (default: auto). Use only with --reinfer.")
    a = p.parse_args()
    if a.reinfer and not a.replay or a.device and not a.reinfer:
        p.error("Use --replay --reinfer to run checkpoints on an optional --device")
    if a.replay:
        if not a.data or a.with_weights or a.allow_diagnostic:
            p.error("Use --replay results.zip --data data/ready")
        print(canonical(replay_archive(a.replay, a.data, a.out, a.reinfer, a.device or "auto")))
    elif a.verify:
        if a.data or a.out or a.with_weights or a.allow_diagnostic:
            p.error("--verify takes an existing archive only")
        print(canonical(check_export(a.verify)))
    else:
        if not a.data or not a.out:
            p.error("Export requires --data and --out")
        print(canonical(archive_run(a.runs, a.data, a.out, a.with_weights, a.allow_diagnostic)))
