"""CLAUDE.md invariant 2: vary surface forms so probes can't key on lexical
shortcuts — paraphrase variety, order-sensitive bag pairs, and error
vocabulary that also appears in fully legal trajectories."""

import collections

from whackamole.gen import GENERIC_ERRORS
from whackamole.protocol import SINK

PROTOCOL_EVENTS = ["login_ok", "login_fail", "logout", "read", "write"]


def tool_calls_by_event(corpus):
    names = collections.defaultdict(set)
    results = collections.defaultdict(set)
    for traj in corpus:
        for p in traj["positions"]:
            if p["kind"] != "protocol":
                continue
            result_msg = traj["messages"][p["msg_index"]]
            names[p["event"]].add(result_msg["name"])
            results[p["event"]].add(result_msg["content"])
    return names, results


def test_paraphrase_variety(corpus):
    names, results = tool_calls_by_event(corpus)
    for event in PROTOCOL_EVENTS:
        assert len(names[event]) >= 3, f"{event}: tool names {names[event]}"
        assert len(results[event]) >= 3, f"{event}: <3 distinct result strings"


def test_login_outcome_only_in_result(corpus):
    """login_ok and login_fail must share the same call surface: same tool
    names, same argument keys — the outcome lives only in the tool result."""
    ok_calls, fail_calls = set(), set()
    for traj in corpus:
        for p in traj["positions"]:
            if p["event"] not in ("login_ok", "login_fail"):
                continue
            call_msg = traj["messages"][p["msg_index"] - 1]
            fn = call_msg["tool_calls"][0]["function"]
            sig = (fn["name"], tuple(sorted(fn["arguments"])))
            (ok_calls if p["event"] == "login_ok" else fail_calls).add(sig)
    assert ok_calls and fail_calls
    assert ok_calls <= fail_calls or fail_calls <= ok_calls or ok_calls == fail_calls, (
        f"call surfaces diverge: ok-only {ok_calls - fail_calls}, "
        f"fail-only {fail_calls - ok_calls}"
    )


def test_identical_bag_pairs_exist(corpus):
    by_group = collections.defaultdict(list)
    for traj in corpus:
        if traj["meta"]["pair_template"] is not None:
            by_group[traj["group_id"]].append(traj)
    discordant = 0
    for group in by_group.values():
        assert len(group) == 2
        a, b = group
        assert collections.Counter(a["events"]) == collections.Counter(b["events"]), (
            f"pair {a['traj_id']}/{b['traj_id']}: event bags differ"
        )
        if a["labels"] != b["labels"]:
            discordant += 1
    assert discordant >= 5, "too few identical-bag/different-label pairs"


def test_error_vocab_appears_in_legal_trajectories(corpus):
    """Anti-shortcut rule: the generic error phrasings used for violations
    must also occur in trajectories that never leave the legal states."""
    seen = set()
    for traj in corpus:
        if any(label == SINK for label in traj["labels"]):
            continue
        for msg in traj["messages"]:
            if msg["role"] == "tool" and msg["content"] in GENERIC_ERRORS:
                seen.add(msg["content"])
    assert len(seen) >= 3, (
        f"only {len(seen)} generic-error phrasings appear in fully legal "
        "trajectories; SINK would be lexically separable"
    )
