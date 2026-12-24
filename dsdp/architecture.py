"""Draw the structural comparison directly from observed tensor shapes and module attributes."""

from .checks import inspect_net
from .common import ARCH, MODELS, csv_out, fresh, read
from .figures import INK, ORANGE, TEAL, plt, save
from .model import build
from .modules import DPMA
from .study import release_memory


def architecture(out, device="auto"):
    dest = fresh(out)
    layers = {}
    feeds = []
    for code in ("A", "F"):
        inspect_net(code, device, dest / code)
        graph = read(dest / code / "graph.json")
        net = build(code)
        rows = []
        for layer in graph["layers"]:
            i = layer["layer"]
            shape = layer["output"]
            desc = " → ".join(layer.get("blocks", [layer["operator"]]))
            m = net.model[i]
            if isinstance(m, DPMA):
                raise RuntimeError("DPMA must be placed immediately before a fusion block")
            if "DPMA" in desc:
                feeds.append((i, m[0].m * 2, m[0].m, m[0].d))
                m = m[-1]
            if "C2f" in desc:
                desc += " × " + str(len(m.m))
            if desc == "Conv":
                desc += f" {m.conv.kernel_size[0]}×{m.conv.kernel_size[1]}, s{m.conv.stride[0]}"
            if desc == "Upsample":
                desc = "Upsample × 2"
            if desc == "Detect":
                shape = shape[0]
                desc = "Detect, 6 labels"
            output = " × ".join(str(v) for v in shape[1:])
            src = layer["source"]
            if not isinstance(src, list):
                src = [src]
            shown = ", ".join(str(i + x if x < 0 else x) for x in src) if i else "RGB"
            rows.append(
                dict(
                    model=code,
                    index=i,
                    source=shown,
                    operator=desc,
                    output=output,
                    parameters=layer["parameters"],
                )
            )
        layers[code] = rows
        del net
        release_memory()
    if len(feeds) != 4 or len(layers["A"]) != len(layers["F"]):
        raise RuntimeError("Unexpected graph")
    csv_out(dest / "layers.csv", layers["A"] + layers["F"])
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 12.6), layout="constrained")
    for ax, code in zip(axes, ("A", "F")):
        ax.set_xlim(0, 1)
        ax.set_ylim(-9.5, 25)
        ax.axis("off")
        x = [0.015, 0.105, 0.29, 0.70]
        ax.text(
            0.015,
            24.4,
            ("(a)    " if code == "A" else "(b)    ") + MODELS[code]["name"],
            size=15,
            weight="bold",
            color=TEAL,
        )
        for left, title in zip(x, ["ID", "From", "Block", "Output"]):
            ax.text(left, 23.45, title, weight="bold", color=INK)
        ax.axhline(23.13, color=TEAL, lw=1)
        for item in layers[code]:
            i = item["index"]
            y = 22.5 - i
            other = layers["A"][i]
            changed = code == "F" and any(
                item[k] != other[k] for k in ("operator", "output", "source", "parameters")
            )
            if changed or i % 2 == 0:
                ax.axhspan(
                    y - 0.47, y + 0.47, facecolor="#FFEDDE" if changed else "#F0F6F6", edgecolor="none"
                )
            for left, k in zip(x, ["index", "source", "operator", "output"]):
                ax.text(
                    left,
                    y,
                    str(item[k]),
                    va="center",
                    fontsize=9.25,
                    color=ORANGE if changed else INK,
                    weight="bold" if k == "index" else "normal",
                )
        ax.axhline(-0.16, color=TEAL, lw=1)
        recipe = ARCH["necks"][MODELS[code]["neck"]]
        reg = "WIoU v3" if MODELS[code]["wiou"] else "CIoU"
        ax.text(
            0.015, -0.94, "First upsampling from " + recipe["up"], fontsize=10, weight="bold", color=TEAL
        )
        ax.text(
            0.015,
            -1.84,
            "U5    layer 8, before SPPF        B5    layer 9, after SPPF",
            fontsize=9,
            color=INK,
        )
        ax.annotate(
            "",
            xy=(0.83, -0.66),
            xytext=(0.83, 0.21),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, ls="--", lw=1.4),
        )
        ax.text(
            0.83,
            -1.47,
            reg + " + cls + DFL",
            ha="center",
            va="center",
            fontsize=9.1,
            color=ORANGE,
            weight="bold",
            bbox=dict(boxstyle="round,pad=.33", fc="#fff0e7", ec="#edb388"),
        )
        ax.axhline(-2.46, color=TEAL, lw=1)
        if code == "A":
            heading = "HDSB     /     F backbone, layers 6 and 8"
            fan = ["1 × 1 point", "1 × 9 snake", "9 × 1 snake", "3 × 3 deformable"]
            entry = "Input C     →     four branches of C/4 channels"
            out = "Concat   →   BN   →   SiLU   →   1 × 1 projection   →   BN   →   add input"
        else:
            heading = "DPMA     /     F neck, layers 12, 15, 18 and 21"
            fan = ["Global kernel attention", "Depthwise 3 × 3 + SiLU"]
            entry = "Concatenated input     →     1 × 1 projection     →     two halves"
            out = "Concat   →   1 × 1 projection   →   BN   →   C2f"
        ax.text(0.015, -3.5, heading, color=TEAL, weight="bold", fontsize=11.5)
        ax.text(0.5, -4.68, entry, ha="center", color=INK, fontsize=9.5)
        for j, part in enumerate(fan):
            center = (j + 0.5) / len(fan)
            ax.annotate(
                "",
                xy=(center, -6.17),
                xytext=(0.5, -4.96),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.1),
            )
            ax.text(
                center,
                -6.67,
                part,
                ha="center",
                va="center",
                color=TEAL,
                weight="bold",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=.34", fc="#e7f4f0", ec="#81b5aa"),
            )
            ax.annotate(
                "",
                xy=(0.5, -8.33),
                xytext=(center, -7.18),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.1),
            )
        ax.text(0.5, -9.0, out, ha="center", color=INK, weight="bold", fontsize=9.2)
    fig.suptitle("Detector architectures     /     640 × 640 input", color=INK, weight="bold", fontsize=17)
    fig.supxlabel(
        "Orange rows mark graph changes. Dashed arrows lead to training losses. Shapes omit the batch axis.",
        fontsize=10,
        color=INK,
    )
    save(fig, dest / "fig1")
    fig, ax = plt.subplots(figsize=(12.5, 7.3), layout="constrained")
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)

    def node(x, y, label, side=False):
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
            color=TEAL if side else INK,
            bbox=dict(
                boxstyle="round,pad=.55",
                fc="#e7f4f0" if side else "#f3f6f7",
                ec=TEAL if side else "#9ab3ba",
            ),
        )

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.3, color=TEAL))

    ax.text(0.2, 7.64, "Dual-path multiscale attention", fontsize=17, weight="bold", color=TEAL)
    ax.text(11.8, 7.64, "N = H × W      m = C / 2      d = max(8, ⌊C / 16⌋)", ha="right", color=INK)
    node(6, 6.95, "Concatenated features    →    1 × 1 projection    →    split by channel")
    arrow((5.2, 6.66), (3, 6.10))
    arrow((6.8, 6.66), (9, 6.10))
    node(3, 5.78, "Global path    •    layer normalization", True)
    node(9, 5.78, "Local path    •    m channels", True)
    arrow((3, 5.5), (3, 5.02))
    arrow((9, 5.5), (9, 5.02))
    node(3, 4.7, "Q, K    N × d           V    N × m")
    node(9, 4.7, "3 × 3 depthwise convolution")
    arrow((3, 4.4), (3, 3.96))
    arrow((9, 4.4), (9, 3.96))
    node(3, 3.6, "φ(Q) [φ(K)ᵀ V]      •      φ(x) = ELU(x) + 1")
    node(9, 3.6, "SiLU activation")
    arrow((3, 3.32), (5.2, 2.68))
    arrow((9, 3.32), (6.8, 2.68))
    node(6, 2.36, "Concatenate    →    1 × 1 fusion    →    batch normalization    →    C2f", True)
    for col, (i, c, m, d) in enumerate(feeds):
        x = 1.5 + col * 3
        ax.text(x, 1.32, f"Fusion {col + 1}    /    layer {i}", ha="center", weight="bold", color=INK)
        ax.text(x, 0.85, f"C = {c}     m = {m}     d = {d}", ha="center", color=TEAL)
    ax.text(
        6,
        0.2,
        "Dimensions are read from configuration F. The global kernel uses no per-query denominator.",
        ha="center",
        fontsize=10,
        color=INK,
    )
    save(fig, dest / "fig2")
    return dict(layers_per_model=len(layers["A"]), dpma_inputs=[r[1] for r in feeds])
