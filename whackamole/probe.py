"""Probe training/eval + the v0 figure.

Per-layer multinomial logistic probes on cached residual vectors predict the
DFA state; the lexical control (TF-IDF over the transcript prefix up to the
same position) runs on the same trajectory-grouped split (CLAUDE.md
invariants 3 and 4). If the lexical baseline matches the activation probe,
the result is void — fix generation, don't report.

Output: figures/probe_v0.png (accuracy by layer, confusion matrix at the
best layer, accuracy by trajectory position) and figures/probe_v0.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random

CLASS_ORDER = ["anon0", "anon1", "anon2", "authed", "locked", "SINK"]

# Reference dataviz palette (light mode): series slots 1-2, sequential blue
# ramp, and chart chrome.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
SEQ_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
            "#256abf", "#184f95", "#0d366b"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

POS_BINS = [(0, 4), (5, 9), (10, 14), (15, 99)]


def load_rows(activations_dir: str) -> list[dict]:
    with open(os.path.join(activations_dir, "positions.jsonl")) as f:
        return [json.loads(line) for line in f]


def group_split(rows: list[dict], test_frac: float, seed: int):
    """Boolean test mask over rows, split by group_id (never by position)."""
    import numpy as np

    groups = sorted({r["group_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(groups)
    test_groups = set(groups[: max(1, int(len(groups) * test_frac))])
    mask = np.array([r["group_id"] in test_groups for r in rows])
    assert 0 < mask.sum() < len(rows)
    return mask


def fit_probe(X_train, y_train, X_test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler(with_mean=True).fit(X_train)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(
        scaler.transform(X_train), y_train
    )
    return clf.predict(scaler.transform(X_test))


def probe_layer(activations_dir, layer, test_mask, y):
    import numpy as np

    X = np.load(os.path.join(activations_dir, f"layer{layer}.npy")).astype(
        np.float32
    )
    y_pred = fit_probe(X[~test_mask], y[~test_mask], X[test_mask])
    del X
    return y_pred


def prefix_texts(corpus_path: str, rows: list[dict]) -> list[str]:
    """The lexical control's input: for each probe position, the raw
    transcript text up to and including that position's final message —
    the same information boundary the activation probe gets."""
    msg_index = {}
    parts_by_traj = {}
    with open(corpus_path) as f:
        for line in f:
            t = json.loads(line)
            parts_by_traj[t["traj_id"]] = [json.dumps(m) for m in t["messages"]]
            for p in t["positions"]:
                msg_index[(t["traj_id"], p["pos"])] = p["msg_index"]
    texts = []
    cache: dict[str, list[str]] = {}
    for r in rows:
        parts = parts_by_traj[r["traj_id"]]
        mi = msg_index[(r["traj_id"], r["pos"])]
        cum = cache.setdefault(r["traj_id"], [])
        while len(cum) <= mi:
            prev = cum[-1] if cum else ""
            cum.append(prev + " " + parts[len(cum)])
        texts.append(cum[mi])
    return texts


def lexical_baseline(corpus_path, rows, test_mask, y):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts = prefix_texts(corpus_path, rows)
    texts = np.array(texts, dtype=object)
    vec = TfidfVectorizer(max_features=20000)
    X_train = vec.fit_transform(texts[~test_mask])
    X_test = vec.transform(texts[test_mask])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X_train, y[~test_mask])
    return clf.predict(X_test)


def accuracy_by_bin(rows_test, y_true, y_pred):
    import numpy as np

    pos = np.array([r["pos"] for r in rows_test])
    out = []
    for lo, hi in POS_BINS:
        sel = (pos >= lo) & (pos <= hi)
        out.append(float((y_true[sel] == y_pred[sel]).mean()) if sel.any() else None)
    return out


def make_figure(layers, layer_accs, tfidf_acc, majority_acc, best_layer,
                confusion, bin_acts, bin_tfidf, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13.5, 4.3), dpi=150, facecolor=SURFACE,
        gridspec_kw={"width_ratios": [1.1, 1.0, 1.0], "wspace": 0.32},
    )
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(BASELINE)
        ax.tick_params(colors=MUTED, labelsize=9)

    # Panel A: accuracy by layer, with the two reference lines.
    ax1.plot(layers, layer_accs, color=BLUE, lw=2, marker="o", ms=6,
             zorder=3, clip_on=False)
    for acc, label in ((tfidf_acc, "TF-IDF text control"),
                       (majority_acc, "majority class")):
        ax1.axhline(acc, color=BASELINE, lw=1.2, ls=(0, (4, 3)))
        ax1.annotate(f"{label}  {acc:.2f}", (layers[0], acc),
                     xytext=(0, 4), textcoords="offset points",
                     fontsize=8.5, color=INK_2)
    best_i = layers.index(best_layer)
    ax1.annotate(f"{layer_accs[best_i]:.2f}", (best_layer, layer_accs[best_i]),
                 xytext=(0, 9), textcoords="offset points", ha="center",
                 fontsize=9, color=INK, fontweight="bold")
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks(layers)
    ax1.grid(axis="y", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("layer (residual stream)", color=INK_2, fontsize=10)
    ax1.set_ylabel("held-out accuracy", color=INK_2, fontsize=10)
    ax1.set_title("Probe accuracy by layer", color=INK, fontsize=11, pad=10)

    # Panel B: row-normalized confusion at the best layer (sequential ramp).
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
    ax2.imshow(confusion, cmap=cmap, vmin=0, vmax=1)
    n = len(CLASS_ORDER)
    ax2.set_xticks(range(n), CLASS_ORDER, rotation=45, ha="right", fontsize=8.5)
    ax2.set_yticks(range(n), CLASS_ORDER, fontsize=8.5)
    for i in range(n):
        for j in range(n):
            v = confusion[i][j]
            if v >= 0.005:
                ax2.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center",
                         fontsize=8, color="#ffffff" if v > 0.55 else INK)
    ax2.set_xlabel("predicted", color=INK_2, fontsize=10)
    ax2.set_ylabel("true", color=INK_2, fontsize=10)
    ax2.set_title(f"Confusion (layer {best_layer}, row-normalized)",
                  color=INK, fontsize=11, pad=10)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.tick_params(length=0)

    # Panel C: accuracy by trajectory position, probe vs text control.
    labels = [f"{lo}–{hi}" if hi < 99 else f"{lo}+" for lo, hi in POS_BINS]
    xs = range(len(labels))
    ax3.plot(xs, bin_acts, color=BLUE, lw=2, marker="o", ms=6, label="activation probe")
    ax3.plot(xs, bin_tfidf, color=ORANGE, lw=2, marker="o", ms=6, label="TF-IDF control")
    ax3.set_xticks(list(xs), labels)
    ax3.set_ylim(0, 1.0)
    ax3.grid(axis="y", color=GRID, lw=0.8)
    ax3.set_axisbelow(True)
    ax3.set_xlabel("position in trajectory", color=INK_2, fontsize=10)
    ax3.set_ylabel("held-out accuracy", color=INK_2, fontsize=10)
    ax3.set_title(f"Accuracy by position (layer {best_layer})",
                  color=INK, fontsize=11, pad=10)
    leg = ax3.legend(frameon=False, fontsize=8.5, loc="lower left")
    for text in leg.get_texts():
        text.set_color(INK_2)

    fig.suptitle("whackamole v0 — decoding latent protocol state from the residual stream",
                 color=INK, fontsize=12, y=1.0)
    fig.savefig(out_path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activations", default="data/activations")
    parser.add_argument("--corpus", default="data/trajectories.jsonl")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    import numpy as np
    from sklearn.metrics import confusion_matrix

    rows = load_rows(args.activations)
    with open(os.path.join(args.activations, "meta.json")) as f:
        meta = json.load(f)
    layers = meta["layers"]
    y = np.array([r["label"] for r in rows])
    test_mask = group_split(rows, args.test_frac, args.seed)
    rows_test = [r for r, m in zip(rows, test_mask) if m]
    y_test = y[test_mask]
    print(f"{len(rows)} positions, {int(test_mask.sum())} held out "
          f"(split by trajectory, seed {args.seed})", flush=True)

    majority = collections.Counter(y[~test_mask]).most_common(1)[0][0]
    majority_acc = float((y_test == majority).mean())

    print("lexical control (TF-IDF on transcript prefixes)...", flush=True)
    tfidf_pred = lexical_baseline(args.corpus, rows, test_mask, y)
    tfidf_acc = float((y_test == tfidf_pred).mean())
    print(f"  tfidf acc {tfidf_acc:.3f}  (majority {majority_acc:.3f})", flush=True)

    layer_accs, preds = [], {}
    for L in layers:
        pred = probe_layer(args.activations, L, test_mask, y)
        acc = float((y_test == pred).mean())
        layer_accs.append(acc)
        preds[L] = pred
        print(f"  layer {L}: acc {acc:.3f}", flush=True)

    best_layer = layers[int(np.argmax(layer_accs))]
    best_pred = preds[best_layer]
    conf = confusion_matrix(y_test, best_pred, labels=CLASS_ORDER, normalize="true")

    os.makedirs(args.out_dir, exist_ok=True)
    make_figure(
        layers, layer_accs, tfidf_acc, majority_acc, best_layer,
        conf.tolist(),
        accuracy_by_bin(rows_test, y_test, best_pred),
        accuracy_by_bin(rows_test, y_test, tfidf_pred),
        os.path.join(args.out_dir, "probe_v0.png"),
    )
    report = {
        "n_positions": len(rows),
        "n_test": int(test_mask.sum()),
        "seed": args.seed,
        "majority_acc": majority_acc,
        "tfidf_acc": tfidf_acc,
        "layer_accs": dict(zip(map(str, layers), layer_accs)),
        "best_layer": best_layer,
        "confusion_labels": CLASS_ORDER,
        "confusion_row_normalized": conf.tolist(),
        "per_class_acc": {
            c: float((best_pred[y_test == c] == c).mean()) for c in CLASS_ORDER
        },
    }
    with open(os.path.join(args.out_dir, "probe_v0.json"), "w") as f:
        json.dump(report, f, indent=2)

    best_acc = max(layer_accs)
    print(f"\nbest activation probe: layer {best_layer}, acc {best_acc:.3f}")
    print(f"lexical control: {tfidf_acc:.3f}; gap {best_acc - tfidf_acc:+.3f}")
    if best_acc - tfidf_acc < 0.05:
        print("WARNING: activation probe within 5 points of the lexical "
              "control — leakage suspected, result is void (CLAUDE.md "
              "invariant 3). Fix generation before reporting.")
    print(f"figure: {os.path.join(args.out_dir, 'probe_v0.png')}")


if __name__ == "__main__":
    main()
