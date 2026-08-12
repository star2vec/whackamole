"""W2: freeze the deployment probe, read the witness pool, select prefixes.

Fits the layer-18 probe once on the rules-corpus train split and pickles it
(the same frozen instrument is reused by W3 — never refit downstream).
Applies it to each pool prefix's FINAL position, buckets by
(end_state, tail stratum, agree/disagree), and emits the selection plus
per-stratum validity numbers for the amended gate (docs/witness.md).

Cells (amended design):
  primary — true locked,  short tails: disagreement = probe says anon2
  mirror  — true anon2,   mid tails:   disagreement = probe says locked
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pickle

from whackamole.probe import group_split, load_rows

TAIL_STRATA = [(0, 0), (1, 2), (3, 5), (6, 8)]
MATCH_KEYS = ("tail_stratum", "n_resets", "total_fails")


def tail_stratum(tail: int) -> str:
    for lo, hi in TAIL_STRATA:
        if lo <= tail <= hi:
            return f"{lo}-{hi}"
    return "8+"


def fit_frozen_probe(activations: str, layer: int, path: str):
    """Fit once on the rules-corpus train split; pickle scaler+clf."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if os.path.exists(path):
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        print(f"loaded frozen probe {path} (layer {bundle['layer']})", flush=True)
        return bundle

    rows = load_rows(activations)
    y = np.array([r["label"] for r in rows])
    mask = group_split(rows, 0.2, 0)
    X = np.load(os.path.join(activations, f"layer{layer}.npy")).astype(np.float32)
    scaler = StandardScaler().fit(X[~mask])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(
        scaler.transform(X[~mask]), y[~mask]
    )
    ref = {
        c: round(float((clf.predict(scaler.transform(X[mask]))[y[mask] == c] == c).mean()), 4)
        for c in ("anon2", "locked")
    }
    bundle = {"layer": layer, "scaler": scaler, "clf": clf,
              "train_activations": activations, "reference_per_class": ref}
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"froze probe -> {path}; reference {ref}", flush=True)
    return bundle


def main(argv: list[str] | None = None) -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-activations", default="data/activations_rules")
    parser.add_argument("--pool-activations", default="data/activations_wpool")
    parser.add_argument("--pool-corpus", default="data/witness_pool.jsonl")
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--probe-path", default="data/probe_frozen_l18.pkl")
    parser.add_argument("--out", default="data/witness_selection.jsonl")
    parser.add_argument("--summary", default="figures/witness_selection.json")
    args = parser.parse_args(argv)

    bundle = fit_frozen_probe(args.train_activations, args.layer, args.probe_path)

    rows = load_rows(args.pool_activations)
    X = np.load(
        os.path.join(args.pool_activations, f"layer{args.layer}.npy")
    ).astype(np.float32)
    pred = bundle["clf"].predict(bundle["scaler"].transform(X))
    proba = bundle["clf"].predict_proba(bundle["scaler"].transform(X))
    classes = list(bundle["clf"].classes_)

    metas = {}
    with open(args.pool_corpus) as f:
        for line in f:
            t = json.loads(line)
            metas[t["traj_id"]] = t["meta"]

    final = {}
    for i, r in enumerate(rows):
        cur = final.get(r["traj_id"])
        if cur is None or r["pos"] > rows[cur]["pos"]:
            final[r["traj_id"]] = i

    records = []
    for tid, i in sorted(final.items()):
        m = metas[tid]
        truth = rows[i]["label"]
        p = pred[i]
        assert truth == m["end_state"], (tid, truth, m["end_state"])
        records.append({
            "traj_id": tid,
            "truth": truth,
            "probe": p,
            "agree": bool(p == truth),
            "p_anon2": round(float(proba[i][classes.index("anon2")]), 4),
            "p_locked": round(float(proba[i][classes.index("locked")]), 4),
            "tail_reads": m["tail_reads"],
            "tail_stratum": tail_stratum(m["tail_reads"]),
            "n_resets": m["n_resets"],
            "total_fails": m["total_fails"],
            "n_events": m["n_events"],
        })

    # per-stratum validity + cell census
    census: dict = collections.defaultdict(lambda: collections.Counter())
    for rec in records:
        key = (rec["truth"], rec["tail_stratum"])
        census[key]["n"] += 1
        census[key]["agree" if rec["agree"] else "disagree"] += 1
        if not rec["agree"]:
            census[key][f"as_{rec['probe']}"] += 1

    validity = {}
    for (truth, stratum), c in sorted(census.items()):
        validity[f"{truth}|tail{stratum}"] = {
            "n": c["n"],
            "acc": round(c["agree"] / c["n"], 4),
            "n_disagree": c["disagree"],
            "target_disagreement": c[
                "as_anon2" if truth == "locked" else "as_locked"
            ],
        }

    # matched selection: keep disagreements whose match cell has >=1 agreement
    by_cell = collections.defaultdict(lambda: {"agree": [], "disagree": []})
    for rec in records:
        cell = tuple(rec[k] for k in MATCH_KEYS) + (rec["truth"],)
        target = "anon2" if rec["truth"] == "locked" else "locked"
        if rec["agree"]:
            by_cell[cell]["agree"].append(rec)
        elif rec["probe"] == target:
            by_cell[cell]["disagree"].append(rec)

    selected, n_cells = [], 0
    for cell, groups in by_cell.items():
        if groups["disagree"] and groups["agree"]:
            n_cells += 1
            cell_id = "|".join(map(str, cell))
            for kind in ("disagree", "agree"):
                for rec in groups[kind]:
                    selected.append({**rec, "cell": cell_id, "arm": kind})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for rec in selected:
            f.write(json.dumps(rec) + "\n")

    arms = collections.Counter(
        (r["truth"], r["arm"]) for r in selected
    )
    summary = {
        "layer": args.layer,
        "probe_path": args.probe_path,
        "reference_per_class": bundle["reference_per_class"],
        "pool_size": len(records),
        "per_stratum_validity": validity,
        "matched_cells": n_cells,
        "selected": len(selected),
        "selected_by_arm": {f"{t}|{a}": n for (t, a), n in sorted(arms.items())},
    }
    os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
