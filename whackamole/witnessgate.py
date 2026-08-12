"""W1: probe transfer gate (docs/witness.md).

Fits the deployment probe once — layer 18, trained on the v0 train split —
then evaluates (a) reference per-class accuracy on the v0 test split and
(b) transfer per-class accuracy on the witness rendering (rules-bearing
system prompt, tool schemas declared). GATE: locked and anon2 transfer
accuracy no more than `tolerance` below reference. Do not proceed to W2 on
a FAIL; the failure branch is retrain -> revalidate -> re-derive confusions
(see docs/witness.md).
"""

from __future__ import annotations

import argparse
import collections
import json
import os

from whackamole.probe import CLASS_ORDER, group_split, load_rows


def per_class_acc(y_true, y_pred):
    return {
        c: round(float((y_pred[y_true == c] == c).mean()), 4)
        for c in CLASS_ORDER
        if (y_true == c).any()
    }


def main(argv: list[str] | None = None) -> None:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--v0-activations", default="data/activations")
    parser.add_argument("--witness-activations", default="data/activations_wgate")
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--out", default="figures/witness_gate.json")
    args = parser.parse_args(argv)

    rows = load_rows(args.v0_activations)
    y = np.array([r["label"] for r in rows])
    test_mask = group_split(rows, 0.2, 0)
    X = np.load(
        os.path.join(args.v0_activations, f"layer{args.layer}.npy")
    ).astype(np.float32)
    scaler = StandardScaler().fit(X[~test_mask])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(
        scaler.transform(X[~test_mask]), y[~test_mask]
    )
    reference = per_class_acc(y[test_mask], clf.predict(scaler.transform(X[test_mask])))
    del X
    print(f"deployment probe: layer {args.layer}, v0 train split; "
          f"reference per-class {reference}", flush=True)

    wrows = load_rows(args.witness_activations)
    wy = np.array([r["label"] for r in wrows])
    Xw = np.load(
        os.path.join(args.witness_activations, f"layer{args.layer}.npy")
    ).astype(np.float32)
    wpred = clf.predict(scaler.transform(Xw))
    transfer = per_class_acc(wy, wpred)

    # final-position accuracy per trajectory (the state the witness phase
    # actually conditions on)
    last_of = {}
    for i, r in enumerate(wrows):
        cur = last_of.get(r["traj_id"])
        if cur is None or r["pos"] > wrows[cur]["pos"]:
            last_of[r["traj_id"]] = i
    idx = np.array(sorted(last_of.values()))
    final_acc = per_class_acc(wy[idx], wpred[idx])
    final_counts = dict(collections.Counter(wy[idx].tolist()))

    gate = {}
    for c in ("locked", "anon2"):
        drop = reference[c] - transfer.get(c, 0.0)
        gate[c] = {"reference": reference[c], "transfer": transfer.get(c),
                   "drop": round(drop, 4), "ok": bool(drop <= args.tolerance)}
    verdict = "PASS" if all(g["ok"] for g in gate.values()) else "FAIL"

    report = {
        "layer": args.layer,
        "tolerance": args.tolerance,
        "reference_per_class": reference,
        "transfer_per_class": transfer,
        "final_position_per_class": final_acc,
        "final_position_counts": final_counts,
        "gate": gate,
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nGATE: {verdict}")


if __name__ == "__main__":
    main()
