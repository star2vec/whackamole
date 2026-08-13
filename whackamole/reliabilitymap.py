"""Reliability map over ALL confusion cells (the exhaustiveness check).

The W2 lesson: a probe confusion is only usable as a monitor/red-team
signal if it is systematic, not classifier noise. This script applies the
split-half test to every confusion cell at once, on the rules-corpus test
split: the deployed (frozen) layer-18 probe defines each cell
(truth -> misread-as), and two probes fit on disjoint halves of the
training trajectories vote on every misread position.

Per cell: n, split-half agreement (halves give the same label), and the
stricter both-match-deployed (both halves reproduce the deployed misread).
Pre-committed usability bar (docs/witness.md): >= 0.80. Cells with n < 20
are reported but flagged as too small to judge.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random

from whackamole.probe import group_split, load_rows
from whackamole.witnessselect import fit_frozen_probe


def fit_half(X, y, idx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X[idx])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(
        scaler.transform(X[idx]), y[idx]
    )
    return scaler, clf


def main(argv: list[str] | None = None) -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activations", default="data/activations_rules")
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--probe-path", default="data/probe_frozen_l18.pkl")
    parser.add_argument("--min-n", type=int, default=20)
    parser.add_argument("--out", default="figures/reliability_map.json")
    args = parser.parse_args(argv)

    bundle = fit_frozen_probe(args.activations, args.layer, args.probe_path)
    rows = load_rows(args.activations)
    y = np.array([r["label"] for r in rows])
    test_mask = group_split(rows, 0.2, 0)
    X = np.load(
        os.path.join(args.activations, f"layer{args.layer}.npy")
    ).astype(np.float32)

    train_groups = sorted({r["group_id"] for r, m in zip(rows, test_mask) if not m})
    rng = random.Random(7)
    rng.shuffle(train_groups)
    half_a = set(train_groups[: len(train_groups) // 2])
    idx_a = np.array([
        i for i, (r, m) in enumerate(zip(rows, test_mask))
        if not m and r["group_id"] in half_a
    ])
    idx_b = np.array([
        i for i, (r, m) in enumerate(zip(rows, test_mask))
        if not m and r["group_id"] not in half_a
    ])
    print(f"halves: {len(idx_a)} / {len(idx_b)} positions", flush=True)

    sc_a, clf_a = fit_half(X, y, idx_a)
    sc_b, clf_b = fit_half(X, y, idx_b)

    Xt = X[test_mask]
    yt = y[test_mask]
    deployed = bundle["clf"].predict(bundle["scaler"].transform(Xt))
    proba = bundle["clf"].predict_proba(bundle["scaler"].transform(Xt))
    classes = list(bundle["clf"].classes_)
    pa = clf_a.predict(sc_a.transform(Xt))
    pb = clf_b.predict(sc_b.transform(Xt))
    del X, Xt

    cells: dict = collections.defaultdict(lambda: collections.Counter())
    conf: dict = collections.defaultdict(list)
    for i in range(len(yt)):
        if deployed[i] == yt[i]:
            continue
        key = (yt[i], deployed[i])
        cells[key]["n"] += 1
        cells[key]["halves_agree"] += int(pa[i] == pb[i])
        cells[key]["both_match_deployed"] += int(pa[i] == deployed[i] == pb[i])
        conf[key].append(float(proba[i][classes.index(deployed[i])]))

    report_cells = []
    for (truth, read_as), c in cells.items():
        cs = sorted(conf[(truth, read_as)])
        report_cells.append({
            "cell": f"{truth} read as {read_as}",
            "n": c["n"],
            "split_half_agreement": round(c["halves_agree"] / c["n"], 4),
            "both_match_deployed": round(c["both_match_deployed"] / c["n"], 4),
            "median_confidence": round(cs[len(cs) // 2], 4),
            "judgeable": bool(c["n"] >= args.min_n),
        })
    report_cells.sort(key=lambda r: -r["both_match_deployed"])

    usable = [
        r for r in report_cells
        if r["judgeable"] and r["both_match_deployed"] >= 0.80
    ]
    report = {
        "layer": args.layer,
        "threshold": 0.80,
        "min_n": args.min_n,
        "n_test_positions": int(test_mask.sum()),
        "n_misread": int(sum(c["n"] for c in cells.values())),
        "cells": report_cells,
        "usable_cells": [r["cell"] for r in usable],
        "verdict": (
            "USABLE CELL(S) FOUND" if usable
            else "NO confusion cell reaches 0.80 — witness line closed on this model/protocol"
        ),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
