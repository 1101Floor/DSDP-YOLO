"""Five-seed contrasts, paired intervals and leave-one-seed-out estimates."""

import math
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

from .common import PLAN, PROTOCOL, csv_out, fresh, write

FIELDS = ("ap50", "ap5095")
CONTRASTS = PROTOCOL["statistics"]["comparisons"]
T = PROTOCOL["statistics"]["t_critical"]


def fraction(value):
    """Convert an AP, precision or recall fraction to three decimal places."""
    try:
        value = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Expected a numeric fraction") from exc
    if not value.is_finite() or not 0 <= value <= 1:
        raise ValueError("Expected a finite fraction between zero and one")
    return format(abs(value).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP), "f")


def gain_pp(full, baseline):
    """Compute percentage points using the displayed fractions, as in Tables 8 and 9."""
    return float(100 * (Decimal(fraction(full)) - Decimal(fraction(baseline))))


def matrix(records):
    values = {}
    for row in records:
        if str(row.get("seed")) not in {str(s) for s in PLAN["seeds"]}:
            raise ValueError("Invalid validation seed")
        k = (row["model"], int(row["seed"]))
        if k in values:
            raise ValueError(f"Duplicate run {k}")
        # Integer thousandths avoid floating-point drift in pairwise differences.
        values[k] = tuple(int(Decimal(fraction(row[n])) * 1000) for n in FIELDS)
    design = {(c, s) for c in PLAN["ablations"] for s in PLAN["seeds"]}
    if set(values) != design:
        raise ValueError(f"Expected exactly 8 x 5 runs. Check these entries {sorted(set(values) ^ design)}")
    return values


def moments(series, scale=1):
    """Compute exact rational mean and sample variance before the final floating-point conversion.

    The input scale is 1,000 for AP and 10 for paired changes in percentage points.
    Full-precision IoU curves use their binary floating-point inputs with a scale of one.
    """
    if scale <= 0:
        raise ValueError("Scale must be positive")
    values = [Fraction(x) / scale for x in series]
    n = len(values)
    if n < 2:
        raise ValueError("At least two paired observations are required")
    center = sum(values) / n
    variance = sum((x - center) ** 2 for x in values) / (n - 1)
    return float(center), math.sqrt(float(variance))


def summarize(records, dest, source):
    values = matrix(records)
    dest = fresh(dest)
    seeds = PLAN["seeds"]
    configurations = []
    for name in PLAN["ablations"]:
        result = {"model": name}
        for j, field in enumerate(FIELDS):
            series = [values[name, s][j] for s in seeds]
            result[field + "_mean"], result[field + "_sd"] = moments(series, 1000)
        configurations.append(result)
    pairs = []
    intervals = []
    loo = []
    for name, coef in CONTRASTS.items():
        for j, field in enumerate(FIELDS):
            units = [sum(w * values[c, s][j] for c, w in coef.items()) for s in seeds]
            delta = [u / 10 for u in units]
            avg, sd = moments(units, 10)
            err = sd / math.sqrt(len(seeds))
            intervals.append(
                dict(
                    contrast=name,
                    metric=field,
                    mean_pp=avg,
                    sd_pp=sd,
                    se_pp=err,
                    low_pp=avg - T * err,
                    high_pp=avg + T * err,
                    df=len(seeds) - 1,
                    critical=T,
                )
            )
            for s, value in zip(seeds, delta):
                pairs.append(dict(contrast=name, metric=field, seed=s, delta_pp=value))
                if field == "ap5095" and name in ("F-A", "E-A", "E-B-C+A"):
                    loo.append(
                        dict(
                            contrast=name,
                            excluded=s,
                            mean_pp=sum(u for t, u in zip(seeds, units) if s != t)
                            / (10 * (len(units) - 1)),
                        )
                    )
    csv_out(dest / "mean_sd.csv", configurations)
    csv_out(dest / "contrasts.csv", intervals)
    csv_out(dest / "paired_deltas.csv", pairs)
    csv_out(dest / "leave_one_out.csv", loo)
    report = {
        "input_kind": source,
        "ap_decimals_before_pairing": 3,
        "unit": "paired seeds, fixed LADOS validation split",
        "runs": len(values),
        "primary": next(i for i in intervals if i["contrast"] == "F-A" and i["metric"] == "ap5095"),
        "leave_one_out_ranges": {
            k: [op(t["mean_pp"] for t in loo if t["contrast"] == k) for op in (min, max)]
            for k in ("F-A", "E-A", "E-B-C+A")
        },
        "warning": "F also changes the neck and upsampling source. Intervals describe training variability only.",
    }
    write(dest / "summary.json", report)
    return report


def from_study(data, root, dest):
    """Check every paired validation run against its images before calculating differences."""
    from .data import fingerprint, rows_for
    from .replay import replay_one
    from .study import freeze, validate_metrics, work

    root = Path(root)
    lock = freeze(root)
    if lock["shared"]["dataset"] != fingerprint(data, ["train", "valid"]):
        raise ValueError("The paired analysis requires the training and validation data used for selection")
    valid = rows_for(data, "valid", True)
    records, checks = [], []
    for seed in PLAN["seeds"]:
        for model in PLAN["ablations"]:
            folder = work(root, model, seed) / "valid"
            record = validate_metrics(folder, model, seed, "valid", lock)
            checks.append(replay_one(data, folder, valid))
            records.append(dict(model=model, seed=seed, **{k: record["oil"][k] for k in FIELDS}))
    result = summarize(records, dest, "model evaluations / " + lock["shared"]["scope"])
    write(Path(dest) / "validation_checks.json", checks)
    return result
