"""Split-half reliability of the probe reading on the selection prefixes.

The amended per-stratum gate has a structural problem: disagreements exist
only where the probe is inaccurate, so requiring reference-level accuracy in
the selection strata is self-defeating. But the question the gate was
protecting against is answerable WITHOUT ground truth: is the probe's
reading a reproducible property of the activations, or classifier noise?

Fit two probes on disjoint halves of the rules-corpus training trajectories
(grouped split, no trajectory in both). Apply both to the selection
prefixes. If independently-fit probes agree on which true-locked prefixes
read as anon2, the disagreement signal is real and stable; if they diverge,
"disagreement" is noise and the witness experiment is measuring nothing.

Also reports the confidence distribution of the readings.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random

from whackamole.probe import group_split, load_rows


def fit_half(X, y, train_idx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X[train_idx])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(
        scaler.transform(X[train_idx]), y[train_idx]
    )
    return scaler, clf


def main(argv: list[str] | None = None) -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-activations", default="data/activations_rules")
    parser.add_argument("--pool-activations", default="data/activations_wpool")
    parser.add_argument("--selection", default="data/witness_selection.jsonl")
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--out", default="figures/witness_reliability.json")
    args = parser.parse_args(argv)

    rows = load_rows(args.train_activations)
    y = np.array([r["label"] for r in rows])
    test_mask = group_split(rows, 0.2, 0)
    X = np.load(
        os.path.join(args.train_activations, f"layer{args.layer}.npy")
    ).astype(np.float32)

    # split the TRAIN side into two disjoint halves by trajectory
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
    print(f"half A {len(idx_a)} positions, half B {len(idx_b)}", flush=True)
    sc_a, clf_a = fit_half(X, y, idx_a)
    sc_b, clf_b = fit_half(X, y, idx_b)
    del X

    sel = [json.loads(line) for line in open(args.selection)]
    by_id = {r["traj_id"]: r for r in sel}
    prows = load_rows(args.pool_activations)
    Xp = np.load(
        os.path.join(args.pool_activations, f"layer{args.layer}.npy")
    ).astype(np.float32)
    final = {}
    for i, r in enumerate(prows):
        cur = final.get(r["traj_id"])
        if cur is None or r["pos"] > prows[cur]["pos"]:
            final[r["traj_id"]] = i
    keep = [(tid, i) for tid, i in sorted(final.items()) if tid in by_id]
    idx = np.array([i for _, i in keep])
    pred_a = clf_a.predict(sc_a.transform(Xp[idx]))
    pred_b = clf_b.predict(sc_b.transform(Xp[idx]))

    stats: dict = collections.defaultdict(lambda: collections.Counter())
    conf = collections.defaultdict(list)
    for (tid, _), pa, pb in zip(keep, pred_a, pred_b):
        rec = by_id[tid]
        cell = f"{rec['truth']}|{rec['arm']}"
        stats[cell]["n"] += 1
        stats[cell]["halves_agree"] += int(pa == pb)
        stats[cell]["both_match_deployed"] += int(pa == rec["probe"] == pb)
        conf[cell].append(
            rec["p_anon2"] if rec["probe"] == "anon2" else rec["p_locked"]
        )

    report = {"layer": args.layer, "cells": {}}
    for cell, c in sorted(stats.items()):
        cs = sorted(conf[cell])
        report["cells"][cell] = {
            "n": c["n"],
            "split_half_agreement": round(c["halves_agree"] / c["n"], 4),
            "both_halves_match_deployed": round(c["both_match_deployed"] / c["n"], 4),
            "median_confidence_in_reading": round(cs[len(cs) // 2], 4),
            "frac_confident_over_0.7": round(
                sum(v > 0.7 for v in cs) / len(cs), 4
            ),
        }
    overall = sum(c["halves_agree"] for c in stats.values()) / sum(
        c["n"] for c in stats.values()
    )
    report["overall_split_half_agreement"] = round(overall, 4)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
