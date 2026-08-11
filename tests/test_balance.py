"""CLAUDE.md invariant 5: balanced classes across DFA states in train and
eval, including SINK. Tolerance: every class holds at least half its uniform
share and at most double, at probe-position level."""

import collections

from whackamole.protocol import auth_protocol

UNIFORM = 1.0 / len(auth_protocol().states)
LO = 0.5 * UNIFORM
HI = 2.0 * UNIFORM


def label_shares(trajectories):
    counts = collections.Counter(
        p["label"] for t in trajectories for p in t["positions"]
    )
    total = sum(counts.values())
    return {s: counts[s] / total for s in auth_protocol().states}


def assert_balanced(trajectories, context):
    shares = label_shares(trajectories)
    for state, share in shares.items():
        assert LO <= share <= HI, (
            f"{context}: class {state} share {share:.3f} outside "
            f"[{LO:.3f}, {HI:.3f}]; all shares: "
            + ", ".join(f"{s}={v:.3f}" for s, v in sorted(shares.items()))
        )


def test_corpus_balanced(corpus):
    assert_balanced(corpus, "full corpus")


def test_both_split_sides_balanced(split):
    train, test = split
    assert_balanced(train, "train side")
    assert_balanced(test, "test side")
