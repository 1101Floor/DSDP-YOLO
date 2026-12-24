"""Produce English, presentation-ready versions of Tables 1 through 9 from run summaries."""

from decimal import ROUND_HALF_UP, Decimal

from .common import MODELS, PLAN, csv_in, csv_out
from .stats import FIELDS, fraction

METRICS = ("precision", "recall", *FIELDS)
HEADERS = ("Precision", "Recall", "AP50", "AP50:95")
SPLITS = {"test": "Official LADOS test set", "port": "Oil Spill Drone port test set"}
COMPARISONS = {
    "F-A": "Full model vs. baseline",
    "F-D": "Full model vs. WIoU v3 alone",
    "F-E": "Full model vs. HDSB + DPMA",
    "E-B-C+A": "HDSB × DPMA without WIoU v3",
    "F-G-H+D": "Four-configuration contrast with WIoU v3",
}


def number(x, places, signed=False):
    rounded = Decimal(str(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    if not rounded:
        rounded = abs(rounded)
    return format(rounded, ("+" if signed else "") + "f")


def label(model):
    if model in ("A", "F") or model not in PLAN["ablations"]:
        return MODELS[model]["name"]
    parts = [
        name
        for key, name in (("hdsb", "HDSB"), ("dpma", "DPMA"), ("wiou", "WIoU v3"))
        if MODELS[model][key]
    ]
    return "A + " + " + ".join(parts)


def metric_cells(row):
    return [fraction(row[k]) for k in METRICS]


def paired_table(rows):
    index = {(r["contrast"], r["metric"]): r for r in rows}

    def cell(name, metric):
        rec = index[name, metric]
        avg, lo, hi = (number(rec[k], 2, True) for k in ("mean_pp", "low_pp", "high_pp"))
        return f"{avg} [{lo}, {hi}]".replace("-", "−")

    return [
        [name.replace("-", " − ").replace("+", " + "), desc, *[cell(name, m) for m in FIELDS]]
        for name, desc in COMPARISONS.items()
    ]


def render(out, scope):
    """Keep compact display cells separate from long-form CSV files used for analysis."""
    dest = out / "tables"

    def rows(idx):
        return csv_in(out / f"table_{idx:02d}.csv")

    def save(idx, columns, data):
        columns = list(columns)
        if scope != "protocol":
            columns[0] += " [diagnostic]"
        if not data or any(len(r) != len(columns) for r in data):
            raise ValueError(f"Unexpected width of Table {idx}")
        csv_out(dest / f"table_{idx:02d}.csv", [dict(zip(columns, r)) for r in data], columns)

    save(
        1,
        ("Test split", "Model", *HEADERS),
        [[SPLITS[r["split"]], label(r["model"]), *metric_cells(r)] for r in rows(1)],
    )
    comparison = []
    for r in rows(2):
        measured = [r[key] for key in ("trainable", "gflops", "fps")]
        if all(measured):
            values = [
                number(Decimal(measured[0]) / 1000000, 1),
                number(measured[1], 1),
                number(measured[2], 0),
            ]
        elif any(measured):
            raise ValueError("Incomplete benchmark record")
        else:
            values = ["", "", ""]
        comparison.append([label(r["model"]), *metric_cells(r), *values])
    save(2, ("Model", *HEADERS, "Parameters (millions)", "Cost (GFLOPs)", "Speed (FPS)"), comparison)
    save(
        3,
        ("ID", "Configuration", *HEADERS),
        [[r["model"], label(r["model"]), *metric_cells(r)] for r in rows(3)],
    )
    grid = {(r["model"], int(r["seed"])): " / ".join(fraction(r[k]) for k in FIELDS) for r in rows(4)}
    save(
        4,
        ["Configuration", *[f"Seed {s}" for s in PLAN["seeds"]]],
        [[m, *[grid[m, s] for s in PLAN["seeds"]]] for m in PLAN["ablations"]],
    )

    distribution = []
    for r in rows(5):
        model = r["model"]
        pr = [fraction(r[f"{k}_seed0"]) for k in METRICS[:2]]
        moments = [number(r[k + "_mean"], 3) + " ± " + number(r[k + "_sd"], 3) for k in FIELDS]
        suffix = " (full model)" if model == "F" else ""
        distribution.append([f"{model}. {label(model)}{suffix}", *pr, *moments])
    save(5, ("Configuration", "Precision (seed 0)", "Recall (seed 0)", *HEADERS[2:]), distribution)
    save(
        6,
        (
            "Contrast",
            "Comparison",
            "ΔAP50 (percentage points, 95% CI)",
            "ΔAP50:95 (percentage points, 95% CI)",
        ),
        paired_table(rows(6)),
    )
    save(7, ("Model", *HEADERS), [[label(r["model"]), *metric_cells(r)] for r in rows(7)])
    names = dict(zip(FIELDS, HEADERS[2:]))
    save(
        8,
        ("Metric", "DSDP-YOLO − YOLOv8m (percentage points)", "Calculation (percentage points)"),
        [
            [names[r["metric"]], number(r["gain_pp"], 1, True), f"100 × ({r['F']} − {r['A']})"]
            for r in rows(8)
        ],
    )
    first, last, gain = rows(9)
    save(
        9,
        ("Model or contrast", *HEADERS),
        [[label(r["model"]), *metric_cells(r)] for r in (first, last)]
        + [["DSDP-YOLO − YOLOv8m", *[number(gain[k], 1, True) + " pp" for k in METRICS]]],
    )
