"""Hewitt-Liang control task: probe selectivity per layer.

Control labels are a fixed, seeded map from each position's surface
rendering (tool name + result string of its final message) to a state label
drawn with the true label marginals. The map carries zero history
information, so control accuracy measures how much arbitrary
surface-memorization the probe + representation can do at the probed token.
Selectivity = real accuracy - control accuracy (Hewitt & Liang 2019,
arXiv:1909.03368). Low selectivity at a layer means its "state" accuracy is
partly probe memorization of paraphrase templates, not state.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random

from whackamole.probe import group_split, load_rows, probe_layer


def surface_key(corpus_path: str) -> dict[tuple[str, int], str]:
    """(traj_id, pos) -> the surface identity of the position's final
    message (tool name + rendered result content)."""
    keys = {}
    with open(corpus_path) as f:
        for line in f:
            t = json.loads(line)
            for p in t["positions"]:
                m = t["messages"][p["msg_index"]]
                keys[(t["traj_id"], p["pos"])] = m["name"] + "\x00" + m["content"]
    return keys


def control_labels(rows, keys, seed: int):
    """Fixed random surface-type -> label map with the true marginals."""
    import numpy as np

    y = [r["label"] for r in rows]
    marginals = collections.Counter(y)
    classes = sorted(marginals)
    weights = [marginals[c] / len(y) for c in classes]
    rng = random.Random(seed)
    surface_types = sorted({keys[(r["traj_id"], r["pos"])] for r in rows})
    type_label = {t: rng.choices(classes, weights=weights)[0] for t in surface_types}
    return (
        np.array([type_label[keys[(r["traj_id"], r["pos"])]] for r in rows]),
        len(surface_types),
    )


def main(argv: list[str] | None = None) -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activations", default="data/activations")
    parser.add_argument("--corpus", default="data/trajectories.jsonl")
    parser.add_argument("--probe-json", default="figures/probe_v0.json")
    parser.add_argument("--out", default="figures/control_task.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rows = load_rows(args.activations)
    with open(os.path.join(args.activations, "meta.json")) as f:
        layers = json.load(f)["layers"]
    with open(args.probe_json) as f:
        real_accs = {int(k): v for k, v in json.load(f)["layer_accs"].items()}

    keys = surface_key(args.corpus)
    control_y, n_types = control_labels(rows, keys, args.seed)
    test_mask = group_split(rows, 0.2, 0)  # identical split to probe_v0
    y_test = control_y[test_mask]
    print(f"{n_types} distinct surface types; control marginals match true "
          f"labels; split seed 0 (same as probe_v0)", flush=True)

    report = {"n_surface_types": n_types, "layers": {}}
    for L in layers:
        pred = probe_layer(args.activations, L, test_mask, control_y)
        control_acc = float((pred == y_test).mean())
        selectivity = real_accs[L] - control_acc
        report["layers"][str(L)] = {
            "real_acc": round(real_accs[L], 4),
            "control_acc": round(control_acc, 4),
            "selectivity": round(selectivity, 4),
        }
        print(f"  layer {L}: real {real_accs[L]:.3f}  control {control_acc:.3f}"
              f"  selectivity {selectivity:+.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
