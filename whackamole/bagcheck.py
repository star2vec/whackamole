"""Order-sensitivity check: can the layer-4 probe beat any bag-of-events
predictor?

Two slices of the held-out set, no new model compute:

1. Corpus-wide bag ambiguity: group test positions by the multiset of
   protocol events in their prefix. Any group with >1 distinct true label is
   unsolvable for a pure bag predictor; its best possible accuracy there is
   the within-group majority (the "bag ceiling"). Compare the activation
   probe against that ceiling on exactly those positions.
2. Strict designed-pair slice: the same grouping restricted to Phase 1's
   identical-bag pair trajectories (group by (pair id, bag)) — the
   by-construction discordant positions, mostly the shared read-padding
   tails where prefixes have equal bags but different labels.

If the probe sits at the ceiling, 0.886 is bag aggregation; if it clearly
beats it, something order-sensitive is computing state.
"""

from __future__ import annotations

import collections
import json
import os

import argparse

from whackamole.probe import group_split, lexical_baseline, load_rows, probe_layer

SEED = 0
TEST_FRAC = 0.2


def prefix_bags(corpus_path: str) -> dict[tuple[str, int], tuple]:
    """(traj_id, pos) -> hashable multiset of protocol events in the prefix."""
    bags = {}
    with open(corpus_path) as f:
        for line in f:
            t = json.loads(line)
            counter: collections.Counter = collections.Counter()
            for p in t["positions"]:
                if p["kind"] == "protocol":
                    counter[p["event"]] += 1
                bags[(t["traj_id"], p["pos"])] = tuple(sorted(counter.items()))
    return bags


def slice_report(indices, y_true, probe_pred, tfidf_pred, cells):
    """Accuracy of probe/tfidf on `indices`, plus the bag ceiling: the best
    any bag-only predictor could do, i.e. within-cell majority."""
    import numpy as np

    idx = np.array(sorted(indices))
    ceiling_hits = sum(
        collections.Counter(y_true[list(members)].tolist()).most_common(1)[0][1]
        for members in cells
    )
    return {
        "n_positions": int(len(idx)),
        "bag_ceiling": round(ceiling_hits / len(idx), 4),
        "probe_acc": round(float((probe_pred[idx] == y_true[idx]).mean()), 4),
        "tfidf_acc": round(float((tfidf_pred[idx] == y_true[idx]).mean()), 4),
    }


def ambiguous_cells(test_rows, keyfn, y_true):
    """Group test-row indices by keyfn; return the groups with >1 label."""
    groups = collections.defaultdict(list)
    for i, r in enumerate(test_rows):
        groups[keyfn(i, r)].append(i)
    return [
        members
        for members in groups.values()
        if len({y_true[i] for i in members}) > 1
    ]


def main(argv: list[str] | None = None) -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activations", default="data/activations")
    parser.add_argument("--corpus", default="data/trajectories.jsonl")
    parser.add_argument("--probe-json", default="figures/probe_v0.json")
    parser.add_argument("--out", default="figures/bag_analysis.json")
    parser.add_argument("--layer", type=int, default=None,
                        help="probe this layer instead of probe-json's best")
    args = parser.parse_args(argv)
    ACTIVATIONS, CORPUS, OUT = args.activations, args.corpus, args.out

    rows = load_rows(ACTIVATIONS)
    with open(os.path.join(ACTIVATIONS, "meta.json")) as f:
        meta = json.load(f)
    if args.layer is not None:
        best_layer = args.layer
    else:
        with open(args.probe_json) as f:
            best_layer = json.load(f)["best_layer"]
    y = np.array([r["label"] for r in rows])
    test_mask = group_split(rows, TEST_FRAC, SEED)
    test_rows = [r for r, m in zip(rows, test_mask) if m]
    y_test = y[test_mask]

    print(f"refitting layer-{best_layer} probe and TF-IDF control "
          f"(seed {SEED}, same split as probe_v0)...", flush=True)
    probe_pred = probe_layer(ACTIVATIONS, best_layer, test_mask, y)
    tfidf_pred = lexical_baseline(CORPUS, rows, test_mask, y)
    print(f"sanity: probe {float((probe_pred == y_test).mean()):.3f}, "
          f"tfidf {float((tfidf_pred == y_test).mean()):.3f}", flush=True)

    bags = prefix_bags(CORPUS)
    bag_of = [bags[(r["traj_id"], r["pos"])] for r in test_rows]

    # 1) corpus-wide: bag alone is the key.
    cells = ambiguous_cells(test_rows, lambda i, r: bag_of[i], y_test)
    amb_idx = {i for members in cells for i in members}
    corpus_wide = slice_report(amb_idx, y_test, probe_pred, tfidf_pred, cells)
    corpus_wide["share_of_test"] = round(len(amb_idx) / len(test_rows), 4)

    # label-set breakdown of the ambiguous cells
    by_labelset: dict = collections.defaultdict(set)
    for members in cells:
        labelset = tuple(sorted({y_test[i] for i in members}))
        by_labelset[labelset].update(members)
    breakdown = {}
    for labelset, members in sorted(by_labelset.items(), key=lambda kv: -len(kv[1])):
        idx = np.array(sorted(members))
        breakdown["+".join(labelset)] = {
            "n": int(len(idx)),
            "probe_acc": round(float((probe_pred[idx] == y_test[idx]).mean()), 4),
            "tfidf_acc": round(float((tfidf_pred[idx] == y_test[idx]).mean()), 4),
        }

    # 2) strict designed pairs: (pair group, bag) is the key.
    groups = collections.defaultdict(list)
    for i, r in enumerate(test_rows):
        if r["group_id"].startswith("pair"):
            groups[(r["group_id"], bag_of[i])].append(i)
    pair_cells = [
        m for m in groups.values() if len({y_test[i] for i in m}) > 1
    ]
    pair_idx = {i for members in pair_cells for i in members}
    pair_slice = (
        slice_report(pair_idx, y_test, probe_pred, tfidf_pred, pair_cells)
        if pair_idx else {"n_positions": 0}
    )

    report = {
        "best_layer": best_layer,
        "n_test": len(test_rows),
        "corpus_wide_bag_ambiguous": corpus_wide,
        "ambiguous_by_labelset": dict(list(breakdown.items())[:8]),
        "designed_pair_slice": pair_slice,
    }
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
