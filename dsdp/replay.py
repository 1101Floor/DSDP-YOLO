"""Recompute the entire metric record from saved, postprocessed detections and public annotations."""

import json
import math
from pathlib import Path

import numpy as np

from .common import NAMES, PROTOCOL, SPEC, code_id, csv_in, digest, fresh, read, write
from .data import fingerprint, rows_for
from .evaluation import Meter


def consistent(expected, actual, where):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"Metric keys differ at {where}")
        for k, v in expected.items():
            consistent(v, actual[k], where + "." + k)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"Array size mismatch at {where}")
        for i, v in enumerate(expected):
            consistent(v, actual[i], where + f"[{i}]")
    elif not math.isclose(float(expected), float(actual), rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError(f"Metric does not replay at {where}: {expected!r} vs {actual!r}")


def checked_boxes(record, row):
    if (record["id"], record["file"], record["image_sha256"]) != (row["id"], row["file"], row["sha256"]):
        raise ValueError("Missing, swapped or changed image")
    det = record["detections"]
    if not isinstance(det, list) or len(det) > PROTOCOL["evaluation"]["max_det"]:
        raise ValueError("Invalid list of detections")
    if det:
        p = np.asarray(det, dtype=float)
        if p.shape != (len(det), 6) or not np.isfinite(p).all():
            raise ValueError("Expected six finite fields per detection")
        if (
            np.any(p[:, :4] < 0)
            or np.any(p[:, [0, 2]] > row["width"])
            or np.any(p[:, [1, 3]] > row["height"])
            or np.any(p[:, 2:4] < p[:, :2])
        ):
            raise ValueError("Invalid pixel coordinates")
        if (
            np.any(p[:, 5] % 1 != 0)
            or np.any(p[:, 5] < 0)
            or np.any(p[:, 5] >= len(NAMES))
            or np.any(p[:, 4] <= PROTOCOL["evaluation"]["candidate_floor"])
            or np.any(p[:, 4] > 1)
            or np.any(np.diff(p[:, 4]) > 0)
        ):
            raise ValueError("Class, score or score order invalid")
    return det


def replay_one(data, folder, rows=None):
    folder = Path(folder)
    res = read(folder / "metrics.json")
    part = res["split"]
    if part not in ("valid", "test", "port"):
        raise ValueError("Only evaluation partitions may be replayed")
    provenance = res["provenance"]
    if (
        provenance["protocol"] != SPEC
        or provenance["labels"] != NAMES
        or res["model"] != provenance["model"]
        or provenance["split_hash"] != fingerprint(data, [part])
        or res["settings"] != PROTOCOL["evaluation"]
    ):
        raise ValueError("Protocol, model, label or split mismatch")
    if rows is None:
        rows = rows_for(data, part, True)
    if provenance["limit"]:
        rows = rows[: provenance["limit"]]
    if len(rows) != res["images"]:
        raise ValueError("Unexpected number of images")
    path = folder / "predictions.jsonl"
    curve = folder / "oil_curve.csv"
    if digest(path) != res["predictions_sha256"] or digest(curve) != res["curve_sha256"]:
        raise ValueError("Saved detections or curve were edited")
    meter = Meter(part)
    with path.open(encoding="utf8") as f:
        for row in rows:
            line = f.readline()
            if not line:
                raise ValueError("Short prediction file")
            meter.add(row["objects"], checked_boxes(json.loads(line), row))
        if f.readline():
            raise ValueError("Extra prediction records")
    calculated, curves = meter.finish()
    consistent(calculated, {k: res[k] for k in calculated}, part)
    consistent(curves, csv_in(curve), part + ".curve")
    return dict(
        model=res["model"],
        seed=provenance["seed"],
        scope=provenance["scope"],
        split=part,
        images=len(rows),
        oil_targets=calculated["oil"]["targets"],
        matched_metrics=True,
        checkpoint=provenance["checkpoint_sha256"],
        prediction_hash=res["predictions_sha256"],
        metrics_hash=digest(folder / "metrics.json"),
        source_code=provenance["evaluation_code_sha256"],
    )


def replay_study(data, root, out=None):
    from .study import freeze

    root = Path(root)
    result = verify_predictions(data, root, freeze(root))
    if out is not None:
        write(fresh(out) / "replay.json", result)
    return result


def verify_predictions(data, root, lock):
    """Join every stored image to the official annotations and recalculate all evaluation metrics."""
    from .study import evaluate_jobs, validate_metrics, work

    rows = {k: rows_for(data, k, True) for k in ("valid", "test", "port")}
    if lock["shared"]["dataset"] != fingerprint(data, ["train", "valid"]):
        raise ValueError("Training data differ")
    results = []
    for m, s, part in evaluate_jobs():
        folder = work(root, m, s) / part
        validate_metrics(folder, m, s, part, lock)
        results.append(replay_one(data, folder, rows[part]))
    result = dict(
        scope=lock["shared"]["scope"],
        replay_code=code_id(),
        evaluations=len(results),
        image_records=sum(x["images"] for x in results),
        records=results,
        checks="Checkpoint identities, split and image IDs, order, candidate fields, Oil AP and all annotated-class metrics, P/R/F1 curves.",
    )
    return result
