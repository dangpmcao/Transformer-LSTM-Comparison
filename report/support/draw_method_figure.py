"""Draw the method overview figure (TA presentation feedback); uses no results.

(a) How each model reaches earlier text: the LSTM passes everything through one
    recurrent state; the Transformer attends directly to every earlier position.
    Dimensions are read from transformer/model/model.py and lstm/model.py.
(b) The same-target context intervention: one fixed target, four history conditions.

Run from the checkout: python3 report/support/draw_method_figure.py
Writes report/figures/method_overview.{pdf,png}.
"""
from __future__ import annotations

import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

PROJECT = Path(__file__).resolve().parents[2]
FIGURES = PROJECT / "report/figures"
TRANSFORMER_BLUE, LSTM_ORANGE = "#0072B2", "#D55E00"
INK, MUTED, LIGHT = "#222222", "#6b6b6b", "#e9e9e9"


def model_sizes(relative: str) -> dict:
    """Read the literal MODEL_SIZES dict from a model file without importing torch."""
    tree = ast.parse((PROJECT / relative).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "MODEL_SIZES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"MODEL_SIZES not found in {relative}")


def box(ax, x, y, w, h, text, face, edge, color=INK, size=7, weight="normal", style="round,pad=0.02,rounding_size=0.05"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=face, edgecolor=edge, linewidth=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight)


def arrow(ax, start, end, color=INK, rad=0.0, width=0.8, style="-|>", alpha=1.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=7, color=color, linewidth=width,
                                 connectionstyle=f"arc3,rad={rad}", alpha=alpha, shrinkA=1, shrinkB=1))


def architecture_panel(ax) -> None:
    t, l = model_sizes("transformer/model/model.py"), model_sizes("lstm/model.py")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("(a) How each model reaches earlier text", fontsize=8.5, loc="left", weight="bold")
    tokens = ["BOS", "$x_1$", "$x_2$", r"$\cdots$", "$x_{t-1}$"]
    xs = [0.55 + 1.25 * i for i in range(len(tokens))]
    head_x = xs[-1] + 1.45

    # LSTM: every earlier token reaches the prediction only through one recurrent state.
    ax.text(0.05, 6.55, "LSTM", fontsize=8, color=LSTM_ORANGE, weight="bold", va="center")
    ax.text(1.05, 6.55, f"2 layers, state width h = {l['s'][2]}/{l['m'][2]}/{l['l'][2]} (S/M/L),\n"
            r"linear h$\rightarrow$d adapter; state restarts in every window",
            fontsize=6, color=MUTED, va="center")
    y_tok, y_cell = 4.05, 5.05
    for x, tok in zip(xs, tokens):
        box(ax, x - 0.42, y_tok, 0.84, 0.5, tok, "white", MUTED, size=6.5)
        if tok == r"$\cdots$":
            ax.text(x, y_cell + 0.3, r"$\cdots$", ha="center", va="center", fontsize=7)
            continue
        box(ax, x - 0.42, y_cell, 0.84, 0.6, "LSTM", "#fbe3d6", LSTM_ORANGE, size=6.5)
        arrow(ax, (x, y_tok + 0.5), (x, y_cell))
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + 0.42, y_cell + 0.3), (b - 0.42, y_cell + 0.3), color=LSTM_ORANGE, width=1.1)
    box(ax, head_x - 0.7, y_cell, 1.4, 0.6, r"predict $x_t$", "white", INK, size=6.5)
    arrow(ax, (xs[-1] + 0.42, y_cell + 0.3), (head_x - 0.7, y_cell + 0.3), color=LSTM_ORANGE, width=1.1)
    ax.text(xs[-1] + 0.86, y_cell + 0.75, "one state", fontsize=6, color=LSTM_ORANGE, ha="center")

    # Transformer: attention reads every earlier position directly.
    blocks = "/".join(str(t[s][0]) for s in "sml")
    widths = "/".join(str(t[s][1]) for s in "sml")
    heads = "/".join(str(t[s][2]) for s in "sml")
    ax.text(0.05, 3.05, "Transformer", fontsize=8, color=TRANSFORMER_BLUE, weight="bold", va="center")
    ax.text(2.45, 3.05, f"{blocks} blocks, d = {widths}, {heads} heads (S/M/L),\n"
            "learned positions restart in every window", fontsize=6, color=MUTED, va="center")
    y_tok, y_q = 0.3, 1.55
    for x, tok in zip(xs, tokens):
        box(ax, x - 0.42, y_tok, 0.84, 0.5, tok, "white", MUTED, size=6.5)
    box(ax, head_x - 0.7, y_q, 1.4, 0.6, r"predict $x_t$", "white", INK, size=6.5)
    for x, tok in zip(xs, tokens):
        if tok != r"$\cdots$":
            arrow(ax, (x, y_tok + 0.5), (head_x - 0.7, y_q + 0.3), color=TRANSFORMER_BLUE, rad=-0.18, width=0.9)
    ax.text(head_x + 0.82, y_q + 0.3, "direct attention\nto every earlier\nposition", fontsize=6,
            color=TRANSFORMER_BLUE, ha="left", va="center")


def intervention_panel(ax) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("(b) Same target, changed history", fontsize=8.5, loc="left", weight="bold")
    left, distant_end, local_end, target_w = 1.55, 5.6, 8.15, 0.95
    rows = [("Full", "keep", 128), ("$k=128$", "remove", 128), ("$k=32$", "remove", 32),
            ("$k=4$", "remove", 4), ("Shuffle", "shuffle", 128)]
    span = local_end - distant_end
    dashed = {"facecolor": "white", "edgecolor": "#c8c8c8", "lw": 0.6, "linestyle": (0, (2, 2))}
    for i, (label, distant, keep) in enumerate(rows):
        y = 5.75 - i * 0.92
        ax.text(left - 0.12, y + 0.25, label, ha="right", va="center", fontsize=7)
        box(ax, left, y, 0.55, 0.5, "BOS", "white", MUTED, size=5.8, style="square,pad=0")
        x0 = left + 0.55
        local_start = local_end - span * keep / 128
        if distant == "keep":
            ax.add_patch(Rectangle((x0, y), distant_end - x0, 0.5, facecolor="#cfe3f2", edgecolor=MUTED, lw=0.6))
            ax.text((x0 + distant_end) / 2, y + 0.25, r"$x_1, \ldots, x_{t-129}$", ha="center", va="center", fontsize=6)
        elif distant == "shuffle":
            ax.add_patch(Rectangle((x0, y), distant_end - x0, 0.5, facecolor="#cfe3f2", edgecolor="#8fb3cf", lw=0.6,
                                   hatch="////"))
            ax.add_patch(Rectangle((x0, y), distant_end - x0, 0.5, facecolor="none", edgecolor=MUTED, lw=0.6))
            ax.text((x0 + distant_end) / 2, y + 0.25, "same tokens, shuffled", ha="center", va="center", fontsize=6,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        else:
            ax.add_patch(Rectangle((x0, y), local_start - x0, 0.5, **dashed))
            ax.text((x0 + distant_end) / 2, y + 0.25, "removed", ha="center", va="center", fontsize=6, color=MUTED)
        ax.add_patch(Rectangle((local_start, y), local_end - local_start, 0.5, facecolor="#7fb3d8", edgecolor=MUTED,
                               lw=0.6))
        if keep == 128:
            ax.text((local_start + local_end) / 2, y + 0.25, "nearest 128", ha="center", va="center", fontsize=6)
        else:
            ax.text(local_start - 0.08, y + 0.25, f"nearest {keep}", ha="right", va="center", fontsize=6)
        box(ax, local_end + 0.12, y, target_w, 0.5, "$x_t$", "#fff1b3", "#b38f00", size=6.5,
            style="square,pad=0")
    ax.text(local_end + 0.12 + target_w / 2, 6.42, "target", ha="center", fontsize=6, color="#8a6d00")
    ax.text(0.1, 0.05,
            "Fixed in every row: the target $x_t$, BOS, and the order of kept tokens.\n"
            "All 69,376 targets at positions 385\u2013512 of complete test windows.\n"
            "Penalty $G_k$ = loss with this history $-$ loss with full history.",
            fontsize=6, color=MUTED, va="bottom", linespacing=1.25)


def main() -> None:
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"wspace": 0.04})
    fig.subplots_adjust(left=0.005, right=0.995, top=0.92, bottom=0.02)
    architecture_panel(left)
    intervention_panel(right)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "method_overview.pdf")
    fig.savefig(FIGURES / "method_overview.png", dpi=220)
    plt.close(fig)
    print("wrote", FIGURES / "method_overview.pdf")


if __name__ == "__main__":
    main()
