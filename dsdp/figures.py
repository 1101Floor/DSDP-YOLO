"""Render cases, heatmaps and charts from model checkpoints and recorded detections."""

from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import torch
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from .cases import design, save_box_table, saved_outputs, targets
from .common import (
    MODELS,
    NAMES,
    OIL,
    PLAN,
    PROTOCOL,
    code_id,
    contained,
    csv_in,
    csv_out,
    digest,
    fresh,
    read,
    write,
)
from .data import Archive, fingerprint, rows_for
from .dataset import as_tensor, bgr
from .evaluation import describe, infer
from .model import select_device
from .study import release_memory, validate_run, validated_summary, work
from .tables import label, number
from .training import load_model

DISPLAY = PROTOCOL["evaluation"]["display_floor"]
CAM_LAYER = PROTOCOL["gradcam"]["layer"]

INK = "#143045"
TEAL = "#006357"
ORANGE = "#a73918"
REF = ["#ffad6a", "#ffde42", "#ffffff", "#9ddfff", "#f799ef", "#e3e3e3"]
PRED = ["#ff8d48", "#31ffee", "#ffffff", "#bda3ff", "#ff9feb", "#dedede"]
CREDIT = "Source images and annotations adapted from LADOS v2, Gkountakos et al. (2025), CC BY 4.0"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def save(fig, base):
    base = Path(base)
    base.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12, dpi=600)
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", pad_inches=0.12, dpi=180)
    plt.close(fig)


def panel(ax, img, title):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(title, loc="left", weight="bold", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for edge in ax.spines.values():
        edge.set_visible(False)


def box(ax, xy, col, label, ls="-", row=0):
    x, y, r, b = xy
    ax.add_patch(Rectangle((x, y), r - x, b - y, fill=False, edgecolor=col, linewidth=1.3, linestyle=ls))
    if label:
        # Nudge the text rather than modifying the detector's box.
        mx = max(ax.get_xlim())
        xx = min(max(1, x), 0.95 * mx)
        yy = min(max(2, y + row * max(ax.get_ylim()) * 0.054), max(ax.get_ylim()) * 0.95)
        ax.text(
            xx,
            yy,
            label,
            va="top",
            ha="left" if xx < 0.55 * mx else "right",
            fontsize=8,
            color="#101820",
            bbox={"facecolor": col, "pad": 0.8, "edgecolor": "none", "alpha": 0.94},
            clip_on=True,
        )


def reference_style(cls, style):
    if cls == OIL:
        return REF[OIL], "-"
    if style == "five":
        return (REF[OIL], "-") if NAMES[cls] == "Emulsion" else (REF[4], "--")
    return REF[cls], "-." if NAMES[cls] == "Emulsion" else "--"


def reference(ax, objects, style="test"):
    counts = Counter(t["cls"] for t in objects)
    for i, t in enumerate(objects):
        color, line = reference_style(t["cls"], style)
        text = NAMES[t["cls"]] + (" " + str(t["ordinal"]) if "ordinal" in t else "")
        box(ax, t["xyxy"], color, text, line, i % 2)
    ax.set_xlabel("    ".join(f"{NAMES[k]} × {counts[k]}" for k in sorted(counts)), fontsize=9)


def predicted(ax, objects, det, score=True):
    stats = describe(objects, det)
    if score:
        for r in objects:
            if r["ann"] in stats["missed"]:
                box(ax, r["xyxy"], REF[OIL], "FN " + str(r.get("ordinal", r["ann"])), ":")
    for j, v in enumerate(det):
        k = int(v[5])
        bad = score and k == OIL and j not in stats["hits"]
        color = "#ff865f" if bad else REF[4] if score and k != OIL else PRED[k]
        box(ax, v[:4], color, f"{NAMES[k]} {v[4]:.2f}", "--" if bad or k != OIL else "-", j % 3)
    if score:
        ax.set_xlabel("Oil     TP {tp}     FN {fn}     FP {fp}".format(**stats), weight="bold", fontsize=9)
    elif not det:
        ax.set_xlabel("No boxes at the display threshold", fontsize=9)
    else:
        scores = []
        for cls in sorted({int(p[5]) for p in det}):
            values = sorted((p[4] for p in det if p[5] == cls), reverse=True)
            scores.append(
                NAMES[cls]
                + "  "
                + ", ".join(f"{x:.2f}" for x in values[:5])
                + (f"  (+{len(values) - 5})" if len(values) > 5 else "")
            )
        ax.set_xlabel("\n".join(scores), fontsize=8)
    return stats


def match_tables(fig, grid, matches, summary, scope):
    """Add the image-118 matches and the paired validation contrasts from the same study."""
    by_id = {r["model"]: r for r in matches}
    cells = [
        [m + ("*" if m == "F" else ""), label(m), f"{by_id[m]['tp']}/{by_id[m]['tp'] + by_id[m]['fn']}"]
        for m in "ACBEDHGF"
    ]
    parts = [
        ("Test 118   ·   Oil target 228", ["ID", "Configuration", "Matched"], cells, [0.12, 0.67, 0.21])
    ]
    if (summary / "summary.json").is_file():
        if validated_summary(summary)["scope"] != scope:
            raise ValueError("Case and summary scopes differ")
        lookup = {
            (r["contrast"], r["metric"]): r["mean_pp"] for r in csv_in(summary / "statistics/contrasts.csv")
        }
        rows = []
        for pair in ("C-A", "E-B", "H-D", "F-G"):
            name = pair.replace("F", "F*").replace("-", " − ")
            rows.append([name, *[number(lookup[pair, k], 2, True) for k in ("ap50", "ap5095")]])
        parts.append(
            (
                "Validation   ·   five-seed mean differences (pp)",
                ["Pair", "ΔAP50", "ΔAP50:95"],
                rows,
                [0.32, 0.31, 0.37],
            )
        )
    for i, (title, headers, rows, widths) in enumerate(parts):
        ax = fig.add_subplot(grid[1, 2 * i : 2 * i + 2] if len(parts) > 1 else grid[1, 1:3])
        ax.set_axis_off()
        ax.set_title(title, color=TEAL, loc="left", weight="bold", fontsize=11)
        tab = ax.table(
            cellText=rows, colLabels=headers, colWidths=widths, bbox=[0, 0.01, 1, 0.96], cellLoc="center"
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(10)
        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(TEAL if r == 0 else "#edf4f3" if r % 2 else "white")
            cell.set_text_props(color="white" if r == 0 else INK, weight="bold" if r * c == 0 else "normal")


def predict_file(weights, source, out, device="auto", display=DISPLAY):
    dest = fresh(out)
    dev = select_device(device)
    net, meta = load_model(weights, dev)
    im = bgr(source)
    if not PROTOCOL["evaluation"]["candidate_floor"] <= display <= 1:
        raise ValueError("Display floor must be in [.001, 1]")
    raw = infer(net, meta["model"], [im], dev, meta["input_size"])[0].tolist()
    boxes = [p for p in raw if p[4] >= display]
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    panel(ax, im, f"{meta['model']}   |   {meta['scope']}   |   display ≥ {display:g}")
    predicted(ax, [], boxes, False)
    save(fig, dest / "prediction")
    write(
        dest / "prediction.json",
        dict(
            checkpoint=digest(weights),
            model=meta["model"],
            seed=meta["seed"],
            scope=meta["scope"],
            source_sha256=digest(source),
            all_candidates=raw,
            code_sha256=code_id(),
            classes=NAMES,
            display=display,
            detections=boxes,
        ),
    )
    return len(boxes)


def verified_load(data, runs, model, seed, device):
    folder = work(runs, model, seed)
    info, sha = validate_run(folder, model, seed)
    if info["code_sha256"] != code_id() or info["dataset"] != fingerprint(data, ["train", "valid"]):
        raise ValueError("Wrong source revision or dataset for the example")
    selection = Path(runs) / "selection.json"
    if selection.exists() and read(selection)["selected"][f"{model}/{seed}"] != sha:
        raise ValueError("Example checkpoint has changed since selection")
    net, meta = load_model(folder / "best.safetensors", device)
    common = {
        k: meta[k]
        for k in (
            "scope",
            "dataset",
            "epochs",
            "batch",
            "input_size",
            "max_steps",
            "validation_limit",
            "amp",
            "runtime",
        )
    }
    return net, meta, sha, common


def examples(data, runs, out, seed=0, display=DISPLAY, device="auto"):
    if not PROTOCOL["evaluation"]["candidate_floor"] <= display <= 1:
        raise ValueError("Display floor must be in [.001, 1]")
    dev = select_device(device)
    dest = fresh(out)
    if seed not in PLAN["seeds"]:
        raise ValueError("Choose a seed from the study design")
    records = targets(data)
    lockfile = Path(runs) / "selection.json"
    lock = read(lockfile) if lockfile.exists() else None
    required = design()
    images = {k: bgr(contained(data, r["image"])) for k, r in records.items()}
    evidence = []
    cases = []
    scope = None
    previous = None
    for m in PLAN["ablations"]:
        net, meta, sha, settings = verified_load(data, runs, m, seed, dev)
        if scope is not None and previous != settings:
            raise ValueError("Inconsistent run settings")
        previous = settings
        scope = meta["scope"]
        saved = saved_outputs(data, runs, m, seed, records, lock)
        for k, rec in records.items():
            if (m, *k) not in required:
                continue
            if k in saved:
                raw, file_hash = saved[k]
            else:
                raw = infer(net, m, [images[k]], dev, meta["input_size"])[0].tolist()
                file_hash = ""
            boxes = [p for p in raw if p[4] >= display]
            stats = describe(rec["objects"], boxes)
            cases.append(
                dict(
                    model=m,
                    seed=seed,
                    split=k[0],
                    image_id=k[1],
                    tp=stats["tp"],
                    fn=stats["fn"],
                    fp=stats["fp"],
                    missed=" ".join(map(str, stats["missed"])),
                    missed_ordinals=" ".join(
                        str(o["ordinal"])
                        for o in rec["objects"]
                        if "ordinal" in o and o["ann"] in stats["missed"]
                    ),
                    display=display,
                    scope=scope,
                )
            )
            evidence.append(
                dict(
                    model=m,
                    checkpoint_sha256=sha,
                    split=k[0],
                    image_id=k[1],
                    image_sha256=rec["sha256"],
                    source="evaluation" if file_hash else "case_inference",
                    predictions_sha256=file_hash,
                    displayed=boxes,
                    all_candidates_after_nms=raw,
                    targets=rec["objects"],
                    matches=stats,
                )
            )
        del net
        release_memory()
    csv_out(dest / "case_counts.csv", cases)
    save_box_table(dest, evidence, seed, display, scope)
    matches = [r for r in cases if r["split"] == "test" and r["image_id"] == 118]
    ann = records["test", 118]["objects"]
    if len(ann) != 1 or ann[0]["ann"] != 228 or ann[0]["cls"] != OIL:
        raise ValueError("Unexpected test 118 annotations")
    csv_out(
        dest / "fig5e_matches.csv",
        [
            dict(
                model=r["model"],
                seed=seed,
                annotation=228,
                matched=r["tp"],
                targets=r["tp"] + r["fn"],
                display=display,
                scope=scope,
            )
            for r in matches
        ],
    )
    write(
        dest / "evidence.json",
        dict(
            scope=scope,
            seed=seed,
            display=display,
            iou=0.5,
            classes=NAMES,
            cases=evidence,
            code_sha256=code_id(),
            settings=settings,
            evaluation=PROTOCOL["evaluation"],
        ),
    )
    summary = Path(runs) / "summary"
    if (summary / "summary.json").is_file():
        validated_summary(summary, runs)
    return render_cases(data, dest, dest, summary)


def render_cases(data, folder, dest, summary):
    """Render the same panels from a local study or verified archive, without new inference."""
    info = read(folder / "evidence.json")
    seed, display, scope = info["seed"], info["display"], info["scope"]
    records = targets(data, False)
    images = {k: bgr(contained(data, r["image"])) for k, r in records.items()}
    cases = info["cases"]
    all_preds = {(r["model"], (r["split"], r["image_id"])): r["displayed"] for r in cases}
    matches = [
        dict(model=r["model"], tp=r["matches"]["tp"], fn=r["matches"]["fn"])
        for r in cases
        if r["split"] == "test" and r["image_id"] == 118
    ]
    foot = f"{scope.upper()}    ·    seed {seed}    ·    display ≥ {display:g}    ·    matching IoU ≥ 0.50    ·    {CREDIT}"

    def show(ax, k, m, style="five", score=True):
        title = (
            "GT    Reference"
            if m == "GT"
            else m + "   " + label(m) + ("*" if m == "F" and style == "five" else "")
        )
        panel(ax, images[k], title)
        if m == "GT":
            reference(ax, records[k]["objects"], style)
        else:
            predicted(ax, records[k]["objects"], all_preds[m, k], score)

    for k in [("valid", 212), ("valid", 284), ("test", 118)]:
        fig, axes = plt.subplots(3, 3, figsize=(13.5, 14.3), layout="constrained")
        for ax, m in zip(axes.flat, ["GT"] + PLAN["ablations"]):
            show(ax, k, m)
        fig.suptitle(
            f"{k[0].capitalize()} image {k[1]}    |    Oil detections across eight configurations\n"
            "Cyan solid: hit     Yellow dotted: miss     Orange dashed: false positive     Pink boxes excluded from counts",
            weight="bold",
            color=INK,
            fontsize=12,
        )
        fig.supxlabel(
            "* F also changes the first upsampling input, neck width and depth.\n" + foot, fontsize=9
        )
        group = "fig5f" if k[0] == "valid" else "fig5e"
        save(fig, dest / f"{group}_{k[0]}_{k[1]}")
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), layout="constrained")
    k = ("valid", 265)
    panel(axes[0], images[k], "Validation 265")
    panel(axes[1], images[k], "Oil reference")
    reference(axes[1], [r for r in records[k]["objects"] if r["cls"] == OIL], "five")
    fig.supxlabel(CREDIT, fontsize=8)
    save(fig, dest / "fig5a")
    for name, order, cols in [
        ("fig5d", [27], ["input", "GT", "A", "F"]),
        ("fig5e", [118], ["input", "GT", "A", "F"]),
        ("fig7", [60, 148, 129, 118, 113, 27], ["GT", "A", "F"]),
        ("fig8", [118, 27], ["input", "GT", "F"]),
    ]:
        if name == "fig5e":
            fig = plt.figure(figsize=(16, 8.7), layout="constrained")
            grid = fig.add_gridspec(2, 4, height_ratios=[4.5, 3.1])
            axes = [[fig.add_subplot(grid[0, i]) for i in range(4)]]
            match_tables(fig, grid, matches, summary, scope)
        else:
            fig, axes = plt.subplots(
                len(order),
                len(cols),
                figsize=(4 * len(cols), 4.6 * len(order) + 0.65),
                squeeze=False,
                layout="constrained",
            )
        style = "five" if name.startswith("fig5") else "test"
        for index, (row, i) in enumerate(zip(axes, order)):
            k = ("test", i)
            for ax, m in zip(row, cols):
                if m == "input":
                    panel(ax, images[k], "Input image")
                else:
                    show(ax, k, m, style, False)
            letter = {"fig5d": "d", "fig5e": "e"}.get(name, "abcdef"[index])
            row[0].set_ylabel(f"({letter})    Test {i}", fontsize=11, weight="bold")
        legend = (
            "Yellow solid   Oil or Emulsion      Pink dashed   Sheen      * F includes the neck and upsampling changes."
            if style == "five"
            else "Yellow solid   Oil      Orange dash-dot   Emulsion      Light blue dashed   Sheen"
        )
        fig.supxlabel(legend + "\n" + foot, fontsize=8)
        save(fig, dest / name)
    return {"scope": scope, "comparisons": len(cases), "out": str(dest)}


def cam_image(net, image, layer=CAM_LAYER):
    """Differentiate the largest pre-NMS Oil score with respect to a detection feature layer."""
    dev = next(net.parameters()).device
    batch = as_tensor(image)[None].to(dev).float().div(255.0).requires_grad_(True)
    features = []
    hook = net.model[layer].register_forward_hook(lambda module, inputs, y: features.append(y))
    try:
        with torch.enable_grad():
            pred = net.eval()(batch)[0]
            raw = pred[0, 4 + OIL]
            idx = int(raw.argmax().detach())
            score = raw[idx]
            grad = torch.autograd.grad(score, features[0], allow_unused=False)[0]
            cam = torch.relu((grad.mean((2, 3), keepdim=True) * features[0]).sum(1))[0]
            cam = cam.detach().cpu().numpy()
            top = float(cam.max())
            if not np.isfinite(cam).all():
                raise FloatingPointError("Invalid heatmap")
            if top > 0:
                cam = cam / top
            return cv2.resize(cam, image.shape[1::-1]), dict(
                layer=layer,
                raw_index=idx,
                oil_score=float(score.detach()),
                pre_normalization_max=top,
                empty_positive_map=top == 0,
            )
    finally:
        hook.remove()


CAM_IMAGES = (("test", 27), ("train", 1872), ("test", 113))


def _cam_inputs(data):
    images = []
    for split, index in CAM_IMAGES:
        rec = next(r for r in rows_for(data, split) if r["id"] == index)
        raw = contained(data, rec["image"])
        if digest(raw) != rec["sha256"]:
            raise ValueError("Image hash mismatch")
        im = bgr(raw)
        if split == "train":
            im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
        images.append(im)
    return images


def gradcam(data, runs, out, device="auto", layer=CAM_LAYER):
    if layer not in [15, 18, 21]:
        raise ValueError("Choose one of the three detection input layers")
    dest = fresh(out)
    dev = select_device(device)
    cases = CAM_IMAGES
    images = _cam_inputs(data)
    logs = []
    previous = None
    for col, m in enumerate(("A", "F"), 1):
        net, meta, sha, settings = verified_load(data, runs, m, 0, dev)
        if col > 1 and previous != settings:
            raise ValueError("Inconsistent Grad-CAM checkpoints")
        previous = settings
        for j, im in enumerate(images):
            sized = cv2.resize(im, (meta["input_size"],) * 2)
            heat, details = cam_image(net, sized, layer)
            heat = cv2.resize(heat, im.shape[1::-1])
            array_path = dest / f"{m}_{cases[j][0]}_{cases[j][1]}.npy"
            np.save(array_path, heat, allow_pickle=False)
            logs.append(
                dict(
                    model=m,
                    split=cases[j][0],
                    id=cases[j][1],
                    scope=meta["scope"],
                    seed=0,
                    sha256=sha,
                    rotation_ccw=90 if cases[j][0] == "train" else 0,
                    image_sha256=next(
                        v["sha256"] for v in rows_for(data, cases[j][0]) if v["id"] == cases[j][1]
                    ),
                    activation_sha256=digest(array_path),
                    target=PROTOCOL["gradcam"]["target"],
                    normalization=PROTOCOL["gradcam"]["normalization"],
                    code_sha256=code_id(),
                    **details,
                )
            )
        del net
        release_memory()
    write(dest / "targets.json", logs)
    render_maps(data, dest, dest)
    return {"maps": len(logs), "zero_maps": sum(r["empty_positive_map"] for r in logs)}


def render_maps(data, folder, dest):
    """Overlay previously computed activations after checking the underlying image and map."""
    logs = read(folder / "targets.json")
    layers = {r["layer"] for r in logs}
    by_key = {(r["model"], r["split"], r["id"]): r for r in logs}
    if len(logs) != 6 or len(by_key) != 6 or len(layers) != 1:
        raise ValueError("Incomplete or mixed Grad-CAM records")
    layer = next(iter(layers))
    images = _cam_inputs(data)
    fig, axes = plt.subplots(3, 3, figsize=(12, 12.8), layout="constrained")
    for j, ((split, idx), im) in enumerate(zip(CAM_IMAGES, images)):
        panel(axes[j, 0], im, f"{split} {idx}" + ("    90° CCW" if split == "train" else ""))
        for col, m in enumerate(("A", "F"), 1):
            item = by_key[m, split, idx]
            file = folder / f"{m}_{split}_{idx}.npy"
            if digest(file) != item["activation_sha256"]:
                raise ValueError("Activation digest differs")
            heat = np.load(file, allow_pickle=False, mmap_mode="r")
            if (
                heat.dtype != np.float32
                or heat.shape != im.shape[:2]
                or not np.isfinite(heat).all()
                or heat.min() < 0
                or heat.max() > 1.000001
                or (heat.max() == 0) != item["empty_positive_map"]
            ):
                raise ValueError("Invalid activation shape, scale or zero-map flag")
            title = f"{m}   {MODELS[m]['name']}   {item['scope']}"
            if item["empty_positive_map"]:
                title += "   (zero)"
            panel(axes[j, col], im, title)
            hm = axes[j, col].imshow(heat, cmap="turbo", vmin=0, vmax=1, alpha=0.49)
    fig.colorbar(hm, ax=axes[:, 2], label="Within-map relative activation", shrink=0.6)
    fig.suptitle("Grad-CAM   |   highest pre-NMS Oil score   |   displayed layer " + str(layer), color=INK)
    fig.supxlabel(CREDIT, fontsize=9)
    save(fig, dest / "fig6")


def challenges(lados, out):
    import io
    import json

    from PIL import Image

    dest = fresh(out)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.6), layout="constrained")
    with Archive(lados) as src:
        name = src.find("valid/_annotations.coco.json")
        d = json.loads(src.get(name))
        idx = {r["id"]: r["file_name"] for r in d["images"]}
        for col, i in enumerate([215, 265, 116, 424]):
            raw = src.get(name.rsplit("/", 1)[0] + "/" + idx[i])
            im = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
            for ax in axes[:, col]:
                ax.imshow(im)
                ax.axis("off")
            axes[0, col].set_title(f"Validation {i}")
            for ob in d["annotations"]:
                if ob["image_id"] != i:
                    continue
                cid = ob["category_id"] - 1
                for region in ob["segmentation"]:
                    pts = np.array(region).reshape(-1, 2)
                    axes[1, col].plot(
                        *np.vstack([pts, pts[0]]).T,
                        color=REF[cid],
                        lw=1.25,
                        ls={1: "-", 4: "--", 2: ":"}.get(cid, "-"),
                    )
    fig.supxlabel("Oil (solid)    Ship (dashed)    Oil-platform (dotted)\n" + CREDIT, fontsize=9)
    save(fig, dest / "fig3")


def charts(summary, out):
    """Measured statistics only. Regenerate charts after a completed run."""
    summary = Path(summary)
    dest = fresh(out)
    info = validated_summary(summary)
    scope = info["scope"].upper()
    group = csv_in(summary / "table_02.csv")
    x = np.arange(len(group))
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    for j, (key, lab, color, hatch) in enumerate(
        zip(
            ["precision", "recall", "ap50", "ap5095"],
            ["Precision", "Recall", "AP50", "AP50:95"],
            [INK, "#2c7c94", "#239986", "#bd5c34"],
            ["", "///", "..", "xx"],
        )
    ):
        bars = ax.bar(
            x + (j - 1.5) * 0.21,
            [float(r[key]) for r in group],
            0.206,
            label=lab,
            color=color,
            hatch=hatch,
            edgecolor="white",
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3, rotation=65)
    ax.set_xticks(x, [MODELS[r["model"]]["name"] for r in group])
    ax.set_ylabel("Oil, validation")
    ax.set_ylim(0, 1.30)
    ax.legend(ncol=4, loc="upper center", frameon=False)
    ax.set_title("Seed 0   |   " + scope)
    save(fig, dest / "fig4")
    data = csv_in(summary / "table_04.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, metric in zip(axes, ["ap50", "ap5095"]):
        for j, m in enumerate(PLAN["ablations"]):
            values = [float(r[metric]) for r in data if r["model"] == m]
            ax.scatter(
                j + np.linspace(-0.18, 0.18, len(values)), values, facecolors="none", edgecolors=TEAL
            )
            ax.scatter(j, np.mean(values), marker="D", s=36, c=INK)
        ax.set_xticks(range(8), PLAN["ablations"])
        ax.set_title("AP50" if metric == "ap50" else "AP50:95")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Oil AP across five seeds   |   diamonds show means   |   " + scope)
    save(fig, dest / "fig5c")
    rows = []
    for r in data:
        if int(r["seed"]) != 0:
            continue
        model = r["model"]
        flags = ["+" if MODELS[model][j] else "–" for j in ("hdsb", "dpma", "wiou")]
        rows.append(
            [
                model + ("*" if model == "F" else ""),
                *flags,
                f"{float(r['ap50']):.3f}",
                f"{float(r['ap5095']):.3f}",
            ]
        )
    fig, ax = plt.subplots(figsize=(9.6, 4.2), layout="constrained")
    ax.axis("off")
    tab = ax.table(
        cellText=rows,
        colLabels=["ID", "HDSB", "DPMA", "WIoU v3", "AP50", "AP50:95"],
        cellLoc="center",
        bbox=[0.02, 0.08, 0.96, 0.87],
    )
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(
            TEAL if i == 0 else ("#dbf1ea" if rows[i - 1][0] == "F*" else "#f1f6f6" if i % 2 else "white")
        )
        cell.set_text_props(color="white" if i == 0 else INK, weight="bold" if i * j == 0 else "normal")
    ax.set_title("Oil AP on the validation split    |    seed 0    |    " + scope, weight="bold")
    fig.supxlabel("* F also changes the first upsampling input, neck width and depth.", fontsize=10)
    save(fig, dest / "fig5b")

    contrasts = csv_in(summary / "statistics/contrasts.csv")
    pairs = ["C-A", "E-B", "H-D", "F-G"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained")
    for ax, metric in zip(axes, ["ap50", "ap5095"]):
        groups = {r["contrast"]: r for r in contrasts if r["metric"] == metric}
        values = [float(groups[k]["mean_pp"]) for k in pairs]
        half = [float(groups[k]["high_pp"]) - v for k, v in zip(pairs, values)]
        ax.axvline(0, lw=0.95, c=INK)
        ax.errorbar(values, range(4), xerr=half, fmt="o", color=TEAL, capsize=4)
        ax.set_yticks(range(4), ["C − A", "E − B", "H − D", "F* − G"])
        ax.invert_yaxis()
        ax.set_title("AP50" if metric == "ap50" else "AP50:95")
        ax.grid(axis="x", alpha=0.15)
        ax.set_xlabel("Change in percentage points")
    fig.suptitle("Five paired seeds   |   mean and 95% t interval   |   " + scope, weight="bold")
    fig.supxlabel("* F and G also differ in the first upsampling input and neck structure.", fontsize=9)
    save(fig, dest / "fig5e_contrasts")


def convergence(runs, out):
    """Plot epoch-level validation AP from the training logs."""
    dest = fresh(out)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    prior = None
    data = []
    for m, col in (("A", INK), ("F", TEAL)):
        folder = work(runs, m, 0)
        meta, sha = validate_run(folder, m, 0)
        link = Path(runs) / "selection.json"
        if link.is_file() and read(link)["selected"][m + "/0"] != sha:
            raise ValueError("Selection and trajectory differ")
        flags = [
            meta[k]
            for k in (
                "dataset",
                "code_sha256",
                "epochs",
                "scope",
                "validation_limit",
                "max_steps",
                "input_size",
                "batch",
                "amp",
            )
        ]
        if prior is not None and flags != prior:
            raise ValueError("Curve inputs come from different experiments")
        prior = flags
        trace = csv_in(folder / "history.csv")
        epochs = [int(r["epoch"]) for r in trace]
        for line in trace:
            data.append(dict(model=m, scope=meta["scope"], seed=0, checkpoint_sha256=sha, **line))
        for ax, key, title in zip(axes, ("oil_ap50", "oil_ap5095"), ("AP50", "AP50:95")):
            values = [float(r[key]) for r in trace]
            ax.plot(
                epochs,
                values,
                color=col,
                lw=1.35,
                marker="o" if len(epochs) < 12 else None,
                label=MODELS[m]["name"],
            )
            at = epochs.index(meta["epoch"])
            ax.scatter([epochs[at]], [values[at]], s=52, c=col, marker="D")
            ax.set_title(title)
            ax.set_xlabel("Completed epoch")
            ax.grid(axis="y", alpha=0.15)
            if len(epochs) < 12:
                ax.set_xticks(epochs)
    axes[0].legend(frameon=False)
    fig.suptitle("Validation Oil AP   |   seed 0   |   " + meta["scope"].upper(), color=INK, weight="bold")
    fig.supxlabel("Diamonds mark checkpoints selected by all-class validation fitness.", fontsize=9)
    csv_out(dest / "traces.csv", data)
    save(fig, dest / "convergence")
    return {"scope": meta["scope"], "epochs": len(epochs), "models": 2}
