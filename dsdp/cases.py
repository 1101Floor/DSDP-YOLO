"""Link the example panels to their postprocessed detections and ground truth."""

import json
from pathlib import Path

from .common import NAMES, OIL, PLAN, PROTOCOL, csv_in, csv_out, digest, read
from .data import fingerprint, rows_for
from .evaluation import describe
from .replay import checked_boxes
from .study import validate_metrics, work

# The ordinal labels in the two figure panels refer to these COCO annotations.
ORDINALS = {("valid", 212): [389, 392, 391, 390], ("valid", 284): [536, 537, 538]}
IMAGES = {"valid": [212, 284, 265], "test": [118, 27, 60, 148, 129, 113]}


def targets(data, verify=True):
    records = {}
    for split, ids in IMAGES.items():
        index = {r["id"]: r for r in rows_for(data, split, verify)}
        for i in ids:
            k = split, i
            records[k] = index[i]
            if k in ORDINALS:
                order = ORDINALS[k]
                oil = [o for o in index[i]["objects"] if o["cls"] == OIL]
                if sorted(o["ann"] for o in oil) != sorted(order):
                    raise ValueError("Unexpected COCO annotation IDs")
                for o in oil:
                    o["ordinal"] = order.index(o["ann"]) + 1
    return records


def design():
    return {
        (m, split, i)
        for m in PLAN["ablations"]
        for split, ids in IMAGES.items()
        for i in ids
        if (split, i) in ORDINALS or (split == "test" and (m in ("A", "F") or i == 118))
    }


def saved_outputs(data, runs, m, seed, records, lock):
    """Use saved predictions where a quantitative evaluation includes the image."""
    outputs = {}
    for part in IMAGES:
        if part == "test" and (m not in PLAN["test"] or seed != 0):
            continue
        folder = work(runs, m, seed) / part
        if not (folder / "metrics.json").is_file():
            if lock and lock["shared"]["scope"] == "protocol":
                raise ValueError("Evaluate the frozen checkpoints before plotting")
            continue
        if not lock:
            raise ValueError("Freeze the study before using saved evaluations")
        metrics = validate_metrics(folder, m, seed, part, lock)
        if metrics["provenance"]["split_hash"] != fingerprint(data, [part]):
            raise ValueError("Example image split has changed")
        wanted = {i for model, split, i in design() if (model, split) == (m, part)}
        with (folder / "predictions.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                record = json.loads(line)
                i = record["id"]
                if i in wanted:
                    k = part, i
                    if k in outputs:
                        raise ValueError("Duplicate example record")
                    pred = checked_boxes(record, records[k])
                    outputs[k] = (pred, metrics["predictions_sha256"])
        if not metrics["provenance"]["limit"] and not all((part, i) in outputs for i in wanted):
            raise ValueError("Missing example in complete evaluation")
    return outputs


def box_rows(cases, seed, display, scope):
    """Return every post-NMS candidate and an extra row for each unmatched Oil reference."""
    rows = []
    for case in cases:
        k = case["split"], case["image_id"]
        if k not in ORDINALS:
            continue
        objects = case["targets"]
        det = case["all_candidates_after_nms"]
        visible = [p for p in det if p[4] >= display]
        stats = describe(objects, visible)
        if visible != case["displayed"] or json.loads(json.dumps(stats)) != json.loads(
            json.dumps(case["matches"])
        ):
            raise ValueError("Displayed detections or Oil counts changed")
        common = dict(
            scope=scope,
            model=case["model"],
            seed=seed,
            split=k[0],
            image_id=k[1],
            display=display,
            match_iou=0.5,
            source=case["source"],
            checkpoint_sha256=case["checkpoint_sha256"],
            predictions_sha256=case["predictions_sha256"],
        )

        def add(coords, cls, status, annotation, rank="", score=""):
            ordinal = next((o.get("ordinal", "") for o in objects if o["ann"] == annotation), "")
            rows.append(
                dict(
                    **common,
                    rank=rank,
                    x1=coords[0],
                    y1=coords[1],
                    x2=coords[2],
                    y2=coords[3],
                    class_id=cls,
                    label=NAMES[cls],
                    score=score,
                    status=status,
                    annotation=annotation,
                    oil_ordinal=ordinal,
                )
            )

        shown = 0
        for ix, p in enumerate(det, 1):
            cls = int(p[5])
            annotation = ""
            status = "below_display"
            if p[4] >= display:
                annotation = stats["hits"].get(shown, "")
                status = ("TP" if shown in stats["hits"] else "FP") if cls == OIL else "other_class"
                shown += 1
            add(p[:4], cls, status, annotation, ix, p[4])
        for o in objects:
            if o["ann"] in stats["missed"]:
                add(o["xyxy"], OIL, "FN", o["ann"])
    return rows


def validate_cases(folder, data, runs, lock):
    """Check the case list, match counts, identities and links to the quantitative evaluations."""
    folder = Path(folder)
    info = read(folder / "evidence.json")
    seed = info["seed"]
    scope = lock["shared"]["scope"]
    floor = info["display"]
    if (
        info["code_sha256"] != lock["shared"]["code_sha256"]
        or info["scope"] != scope
        or info["iou"] != 0.5
        or info["classes"] != NAMES
        or info["evaluation"] != PROTOCOL["evaluation"]
        or seed not in PLAN["seeds"]
        or not PROTOCOL["evaluation"]["candidate_floor"] <= floor <= 1
    ):
        raise ValueError("Invalid example settings")
    records = targets(data, False)
    saved = {m: saved_outputs(data, runs, m, seed, records, lock) for m in PLAN["ablations"]}
    todo = design()
    counts = csv_in(folder / "case_counts.csv")
    if len(counts) != len(todo) or len(info["cases"]) != len(todo):
        raise ValueError("Incomplete case comparison")
    target_rows = []
    for case, row in zip(info["cases"], counts):
        m, k = case["model"], (case["split"], case["image_id"])
        if (m, *k) not in todo:
            raise ValueError("Unexpected or duplicated model and image")
        todo.remove((m, *k))
        rec = records[k]
        if (
            case["checkpoint_sha256"] != lock["selected"][f"{m}/{seed}"]
            or case["image_sha256"] != rec["sha256"]
            or case["targets"] != rec["objects"]
        ):
            raise ValueError("Case belongs to a different checkpoint or image")
        raw = case["all_candidates_after_nms"]
        checked_boxes(dict(id=k[1], file=rec["file"], image_sha256=rec["sha256"], detections=raw), rec)
        if k in saved[m]:
            if (raw, case["predictions_sha256"]) != saved[m][k] or case["source"] != "evaluation":
                raise ValueError("Case differs from the model evaluation")
        elif case["source"] != "case_inference" or case["predictions_sha256"]:
            raise ValueError("Unknown origin of predictions")
        shown = [p for p in raw if p[4] >= floor]
        stats = describe(rec["objects"], shown)
        if shown != case["displayed"] or json.loads(json.dumps(stats)) != case["matches"]:
            raise ValueError("Display threshold or matches differ")
        if (
            row["model"],
            row["split"],
            int(row["image_id"]),
            int(row["seed"]),
            row["scope"],
            float(row["display"]),
        ) != (m, *k, seed, scope, floor) or any(int(row[key]) != stats[key] for key in ("tp", "fp", "fn")):
            raise ValueError("Panel counts differ")
        missed = stats["missed"]
        ordinals = [str(o["ordinal"]) for o in rec["objects"] if "ordinal" in o and o["ann"] in missed]
        if row["missed"] != " ".join(map(str, missed)) or row["missed_ordinals"] != " ".join(ordinals):
            raise ValueError("Missed target IDs differ")
        if k == ("test", 118):
            target_rows.append(
                dict(
                    model=m,
                    seed=seed,
                    annotation=228,
                    matched=stats["tp"],
                    targets=stats["tp"] + stats["fn"],
                    display=floor,
                    scope=scope,
                )
            )
    if csv_in(folder / "fig5e_matches.csv") != [{k: str(v) for k, v in r.items()} for r in target_rows]:
        raise ValueError("Image 118 match table differs")
    table = box_rows(info["cases"], seed, floor, scope)
    if csv_in(folder / "fig5f_boxes.csv") != [{k: str(v) for k, v in r.items()} for r in table]:
        raise ValueError("Per-box export changed")
    return {"cases": len(counts), "from_evaluation": sum(map(len, saved.values())), "box_rows": len(table)}


def save_box_table(dest, cases, seed, floor, scope):
    csv_out(dest / "fig5f_boxes.csv", box_rows(cases, seed, floor, scope))


def verify_stage(folder):
    folder = Path(folder)
    checks = read(folder / "completed.json")
    actual = {f.name: digest(f) for f in folder.iterdir() if f.is_file() and f.name != "completed.json"}
    if checks != actual:
        raise ValueError("Visual outputs have changed")
