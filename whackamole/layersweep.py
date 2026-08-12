"""All-layer emergence sweep: where does state readability appear?

Probes every cached hidden_states index (0 = embeddings .. 28) on the
all-layers sample and reports overall + per-class accuracy by layer. The
question: do the counting states (anon1/anon2/locked) become decodable
later/deeper than the easy states (anon0/authed/SINK)?

Output: figures/layersweep.png + figures/layersweep.json.
"""

from __future__ import annotations

import argparse
import json
import os

from whackamole.probe import (
    CLASS_ORDER,
    BASELINE,
    BLUE,
    GRID,
    INK,
    INK_2,
    MUTED,
    SURFACE,
    group_split,
    lexical_baseline,
    load_rows,
    probe_layer,
)

# Reference palette categorical slots 1-6 (light), assigned to CLASS_ORDER.
CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def main(argv: list[str] | None = None) -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activations", default="data/activations_29")
    parser.add_argument("--corpus", default="data/trajectories.jsonl")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args(argv)

    rows = load_rows(args.activations)
    with open(os.path.join(args.activations, "meta.json")) as f:
        layers = json.load(f)["layers"]
    y = np.array([r["label"] for r in rows])
    test_mask = group_split(rows, 0.2, 0)
    y_test = y[test_mask]
    print(f"{len(rows)} positions, {int(test_mask.sum())} held out; "
          f"{len(layers)} layers", flush=True)

    import collections

    majority = collections.Counter(y[~test_mask]).most_common(1)[0][0]
    majority_acc = float((y_test == majority).mean())
    tfidf_pred = lexical_baseline(args.corpus, rows, test_mask, y)
    tfidf_acc = float((y_test == tfidf_pred).mean())
    print(f"tfidf {tfidf_acc:.3f}  majority {majority_acc:.3f}", flush=True)

    overall, per_class = [], {c: [] for c in CLASS_ORDER}
    for L in layers:
        pred = probe_layer(args.activations, L, test_mask, y)
        overall.append(float((pred == y_test).mean()))
        for c in CLASS_ORDER:
            per_class[c].append(float((pred[y_test == c] == c).mean()))
        print(f"  layer {L}: {overall[-1]:.3f}", flush=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 4.4), dpi=150, facecolor=SURFACE,
        gridspec_kw={"wspace": 0.25},
    )
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(BASELINE)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("hidden_states index (0 = embeddings)", color=INK_2,
                      fontsize=10)

    ax1.plot(layers, overall, color=BLUE, lw=2, marker="o", ms=4)
    for acc, label in ((tfidf_acc, "TF-IDF text control"),
                       (majority_acc, "majority class")):
        ax1.axhline(acc, color=BASELINE, lw=1.2, ls=(0, (4, 3)))
        ax1.annotate(f"{label}  {acc:.2f}", (layers[0], acc), xytext=(0, 4),
                     textcoords="offset points", fontsize=8.5, color=INK_2)
    ax1.set_ylabel("held-out accuracy", color=INK_2, fontsize=10)
    ax1.set_title("Overall probe accuracy by layer", color=INK, fontsize=11,
                  pad=10)

    for c, color in zip(CLASS_ORDER, CLASS_COLORS):
        ax2.plot(layers, per_class[c], color=color, lw=1.8, marker="o", ms=3,
                 label=c)
    leg = ax2.legend(frameon=False, fontsize=8.5, ncols=2, loc="lower right")
    for text in leg.get_texts():
        text.set_color(INK_2)
    ax2.set_ylabel("per-class held-out accuracy", color=INK_2, fontsize=10)
    ax2.set_title("Per-class accuracy by layer", color=INK, fontsize=11, pad=10)

    fig.suptitle("whackamole — state readability across all 29 layers "
                 "(500-trajectory sample)", color=INK, fontsize=12, y=1.0)
    os.makedirs(args.out_dir, exist_ok=True)
    out_png = os.path.join(args.out_dir, "layersweep.png")
    fig.savefig(out_png, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    with open(os.path.join(args.out_dir, "layersweep.json"), "w") as f:
        json.dump({
            "layers": layers,
            "overall_acc": [round(a, 4) for a in overall],
            "per_class_acc": {c: [round(a, 4) for a in accs]
                              for c, accs in per_class.items()},
            "tfidf_acc": round(tfidf_acc, 4),
            "majority_acc": round(majority_acc, 4),
            "n_positions": len(rows),
        }, f, indent=2)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
