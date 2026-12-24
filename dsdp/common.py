"""Small, dependency-light utilities shared by all commands."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from . import __version__

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"
PROTOCOL = yaml.safe_load((CFG / "protocol.yaml").read_text(encoding="utf8"))
ARCH = yaml.safe_load((CFG / "models.yaml").read_text(encoding="utf8"))
MODELS = ARCH["models"]
NAMES = PROTOCOL["labels"]
OIL = PROTOCOL["oil"]
PLAN = PROTOCOL["schedules"]
if not (__version__ == PROTOCOL["version"] and NAMES[OIL] == "Oil" and len(NAMES) == 6):
    raise ValueError("Protocol and class mapping do not match the release")
if (
    PROTOCOL["evaluation"]["port_policy"] != "Oil-only"
    or PROTOCOL["evaluation"]["port_operating_point"] != "smoothed_Oil_F1_peak"
    or PROTOCOL["evaluation"]["operating_point"] != "smoothed_mean_annotated_class_F1_peak"
    or PROTOCOL["gradcam"]["target"] != "maximum_pre_nms_oil_score"
    or PROTOCOL["gradcam"]["normalization"] != "per_image_positive_max"
):
    raise ValueError("An unsupported class, operating point or heatmap method was requested")


def validate_protocol():
    ev = PROTOCOL["evaluation"]
    if not 0 <= ev["candidate_floor"] <= ev["display_floor"] <= 1:
        raise ValueError("Invalid detection or display floor")
    if not 0 < ev["nms_iou"] <= 1 or not isinstance(ev["max_det"], int) or ev["max_det"] < 1:
        raise ValueError("Invalid postprocessing parameters")
    if len(ev["fitness"]) != 2 or min(ev["fitness"]) < 0 or sum(ev["fitness"]) != 1:
        raise ValueError("Validation AP weights must be nonnegative and sum to one")
    if PROTOCOL["gradcam"]["layer"] not in (15, 18, 21):
        raise ValueError("Expected a detection feature layer")
    if any(m not in MODELS for m in PLAN["test"] + PLAN["ablations"]) or PLAN["port"] != ["A", "F"]:
        raise ValueError("Check the model selection for each split")
    for name, weights in PROTOCOL["statistics"]["comparisons"].items():
        if not set(weights) <= set(PLAN["ablations"]) or sum(weights.values()) != 0:
            raise ValueError(f"Invalid paired contrast {name}")


validate_protocol()
if not 0 < PROTOCOL["evaluation"]["smoothing"] < 1:
    raise ValueError("Invalid F1 smoothing fraction")
if PLAN["seeds"] != list(range(5)) or PLAN["ablations"] != list("ABCDEFGH"):
    raise ValueError("The paired statistics require eight configurations and five matched seeds")


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def key(obj):
    return hashlib.sha256(canonical(obj).encode("utf8")).hexdigest()


SPEC = key([PROTOCOL, ARCH])


def code_id():
    return key(
        {
            f.name: hashlib.sha256(f.read_text(encoding="utf8").encode("utf8")).hexdigest()
            for f in sorted((ROOT / "dsdp").glob("*.py"))
        }
    )


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8", newline="\n") as f:
        f.write(payload)
    os.replace(f.name, path)


def csv_out(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0])
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def csv_in(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def contained(home, rel):
    base = Path(home).resolve()
    dest = (base / rel).resolve()
    if base not in dest.parents:
        raise ValueError(f"Path escapes dataset: {rel}")
    return dest


def fresh(dest):
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty. Choose a new output directory.")
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def versions():
    import importlib.metadata as md
    import platform

    return dict(
        python=sys.version.split()[0],
        platform=platform.system(),
        packages={
            k: md.version(k)
            for k in (
                "torch",
                "torchvision",
                "ultralytics",
                "numpy",
                "scipy",
                "opencv-python",
                "Pillow",
                "safetensors",
            )
        },
    )
